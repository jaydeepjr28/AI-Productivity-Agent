from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import signal
import sys
import time
from typing import Any, Callable

import psutil
from sqlmodel import Session as DBSession

from backend.classify import extract_app_label
from backend.db import (
    RawEvent,
    Settings,
    confirm_db_write_target,
    count_existing_sessions,
    get_engine,
    get_settings,
    init_db,
    is_excluded_event,
    prune_old_raw_events,
    sync_live_sessions,
)

DEFAULT_LIVE_DB_PATH = "data/live.db"
DEFAULT_IDLE_THRESHOLD_SECONDS = 60


@dataclass(slots=True)
class WindowSample:
    ts: datetime
    process_name: str
    window_title: str
    idle_seconds: int
    is_idle: bool
    domain: str | None = None


def resolve_process_name(pid: int | None) -> str:
    """Resolve process executable name safely; return 'unknown' if elevated or vanished."""
    if not pid or pid <= 0:
        return "unknown"
    try:
        name = psutil.Process(pid).name()
        return name.strip() or "unknown"
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
        return "unknown"


def detect_sleep_gap(
    last_ts: datetime | None,
    current_ts: datetime,
    gap_threshold_seconds: float,
) -> bool:
    """Detect sleep/hibernate/pause when wall-clock time between polls exceeds gap_threshold_seconds."""
    if last_ts is None:
        return False
    return (current_ts - last_ts).total_seconds() > gap_threshold_seconds


def should_skip_sample(
    sample: WindowSample,
    excluded_apps: set[str],
    excluded_domains: set[str],
) -> bool:
    """Enforce privacy filters (excluded apps, domains, and Chrome/Edge/Brave/Firefox private windows)."""
    return is_excluded_event(
        sample.process_name,
        sample.window_title,
        excluded_apps=excluded_apps,
        excluded_domains=excluded_domains,
        domain=sample.domain,
    )


def resolve_foreground_sample(
    *,
    now: datetime,
    hwnd: int,
    pid: int | None,
    window_title: str,
    idle_seconds: int,
    process_name_resolver: Callable[[int | None], str] = resolve_process_name,
    uwp_child_pid_resolver: Callable[[int, int], int | None] | None = None,
    secure_desktop: bool = False,
    idle_threshold_seconds: int = DEFAULT_IDLE_THRESHOLD_SECONDS,
) -> WindowSample:
    """Turn raw foreground handles/counters into a clean WindowSample handling lock, UWP, and elevated apps."""
    # Real-world case: UAC prompt, Ctrl+Alt+Del, or locked Winlogon desktop -> OpenInputDesktop fails or isn't Default.
    # Record explicit idle LockApp state without inventing prior window titles or timestamps.
    if secure_desktop:
        return WindowSample(
            ts=now,
            process_name="LockApp.exe",
            window_title="Windows Lock or Secure Desktop",
            idle_seconds=max(0, int(idle_seconds)),
            is_idle=True,
        )

    # Real-world case: desktop is unlocked, but no foreground window currently holds focus (hwnd == 0).
    # Record cleanly as 'unknown' without crashing or inventing LockApp.exe.
    if hwnd == 0:
        clean_idle = max(0, int(idle_seconds))
        return WindowSample(
            ts=now,
            process_name="unknown",
            window_title="No foreground window",
            idle_seconds=clean_idle,
            is_idle=clean_idle >= idle_threshold_seconds,
        )

    proc_name = process_name_resolver(pid)

    # Real-world case: UWP / Windows Store apps run inside ApplicationFrameHost.exe.
    # Walk child windows (EnumChildWindows) to find the hosted CoreWindow PID so the real app is recorded.
    if proc_name.lower() == "applicationframehost.exe" and pid and uwp_child_pid_resolver is not None:
        child_pid = uwp_child_pid_resolver(hwnd, pid)
        if child_pid and child_pid != pid:
            child_name = process_name_resolver(child_pid)
            if child_name and child_name.lower() not in ("unknown", "applicationframehost.exe"):
                proc_name = child_name

    # Real-world case: elevated (Admin) or protected processes trigger psutil.AccessDenied.
    # resolve_process_name returns "unknown" cleanly so tracking continues uninterrupted.

    clean_idle = max(0, int(idle_seconds))
    # Real-world case: LockApp.exe (Windows lock screen) always counts as idle.
    # Passive media: keep is_idle based solely on idle_seconds >= threshold so db._effective_idle
    # continues applying passive_media_limit_seconds without redefining passive media rules here.
    is_idle = proc_name.lower() == "lockapp.exe" or clean_idle >= idle_threshold_seconds
    return WindowSample(
        ts=now,
        process_name=proc_name,
        window_title=(window_title or "").strip(),
        idle_seconds=clean_idle,
        is_idle=is_idle,
    )


class EventBuffer:
    """In-memory batch buffer that flushes RawEvent rows every few seconds or on explicit flush."""

    def __init__(self, flush_interval_seconds: float = 5.0, max_batch_size: int = 10) -> None:
        self.flush_interval_seconds = flush_interval_seconds
        self.max_batch_size = max_batch_size
        self._items: list[WindowSample] = []
        self._last_flush_mono: float | None = None

    def add(self, sample: WindowSample, now_mono: float | None = None) -> None:
        if self._last_flush_mono is None:
            self._last_flush_mono = now_mono if now_mono is not None else time.monotonic()
        self._items.append(sample)

    def should_flush(self, now_mono: float | None = None) -> bool:
        if not self._items:
            return False
        if len(self._items) >= self.max_batch_size:
            return True
        cur = now_mono if now_mono is not None else time.monotonic()
        last = self._last_flush_mono if self._last_flush_mono is not None else cur
        return (cur - last) >= self.flush_interval_seconds

    def drain(self, now_mono: float | None = None) -> list[WindowSample]:
        drained = self._items
        self._items = []
        self._last_flush_mono = now_mono if now_mono is not None else time.monotonic()
        return drained

    def __len__(self) -> int:
        return len(self._items)


def flush_samples_to_db(engine: Any, samples: list[WindowSample], cfg: Settings) -> int:
    """Persist a batch of WindowSamples in a short SQLite transaction and sync live sessions."""
    if not samples:
        return 0
    with DBSession(engine) as db:
        for s in samples:
            db.add(
                RawEvent(
                    ts=s.ts,
                    process_name=s.process_name,
                    window_title=s.window_title,
                    idle_seconds=s.idle_seconds,
                    is_idle=s.is_idle,
                    domain=s.domain,
                )
            )
        db.commit()
    sync_live_sessions(engine, settings=cfg)
    return len(samples)


def _poll_windows_foreground() -> WindowSample:
    """Query Win32 foreground HWND, PID, title, UWP child PID, and GetLastInputInfo idle seconds."""
    if sys.platform != "win32":
        raise RuntimeError("Windows foreground polling is only supported on win32.")

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    class LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    # Measure session idle time via GetLastInputInfo + GetTickCount with 32-bit unsigned wraparound.
    lii = LASTINPUTINFO()
    lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
    idle_seconds = 0
    if user32.GetLastInputInfo(ctypes.byref(lii)):
        now_tick = int(kernel32.GetTickCount()) & 0xFFFFFFFF
        elapsed_ms = (now_tick - int(lii.dwTime)) & 0xFFFFFFFF
        idle_seconds = int(elapsed_ms // 1000)

    # Check whether the active input desktop is reachable (OpenInputDesktop fails on UAC / lock desktop,
    # or resolves to 'Winlogon' / 'Screen-saver' when locked).
    secure_desktop = False
    desktop_handle = user32.OpenInputDesktop(0, False, 0x0001)  # DESKTOP_READOBJECTS
    if not desktop_handle:
        secure_desktop = True
    else:
        desk_name = ctypes.create_unicode_buffer(128)
        needed = wintypes.DWORD()
        if user32.GetUserObjectInformationW(desktop_handle, 2, desk_name, ctypes.sizeof(desk_name), ctypes.byref(needed)):
            if desk_name.value.strip().lower() in ("winlogon", "screen-saver"):
                secure_desktop = True
        user32.CloseDesktop(desktop_handle)

    hwnd = int(user32.GetForegroundWindow() or 0)
    pid = 0
    title = ""
    if hwnd and not secure_desktop:
        pid_val = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value or 0)

        length = int(user32.GetWindowTextLengthW(hwnd) or 0)
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value

    def _find_uwp_child_pid(parent_hwnd: int, parent_pid: int) -> int | None:
        found: list[int] = []
        enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(child_hwnd: int, _lparam: int) -> bool:
            c_pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(child_hwnd, ctypes.byref(c_pid))
            val = int(c_pid.value or 0)
            if val and val != parent_pid:
                found.append(val)
                return False
            return True

        user32.EnumChildWindows(parent_hwnd, enum_proc_type(_cb), 0)
        return found[0] if found else None

    return resolve_foreground_sample(
        now=datetime.now().replace(microsecond=0),
        hwnd=hwnd,
        pid=pid,
        window_title=title,
        idle_seconds=idle_seconds,
        uwp_child_pid_resolver=_find_uwp_child_pid,
        secure_desktop=secure_desktop,
    )


def run_tracker(
    *,
    db_path: str | Path | None = None,
    interval_seconds: float = 1.0,
    dry_run: bool = False,
    duration_seconds: float | None = None,
    poll_fn: Callable[[], WindowSample] = _poll_windows_foreground,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run foreground polling loop writing batched RawEvents to SQLite (or printing in --dry-run)."""
    cfg = settings or get_settings()
    target_db = str(db_path or DEFAULT_LIVE_DB_PATH)
    excluded_apps = cfg.excluded_app_set()
    excluded_domains = cfg.excluded_domain_set()

    engine = None
    pruned_on_start = 0
    if not dry_run:
        engine = get_engine(target_db)
        init_db(engine)
        with DBSession(engine) as db:
            pruned_on_start = prune_old_raw_events(db, cfg.raw_event_retention_days)
        print(
            f"[tracker] Writing to {target_db} (retention={cfg.raw_event_retention_days}d, "
            f"pruned={pruned_on_start}, gap={cfg.session_gap_seconds}s). Press Ctrl+C to stop.",
            flush=True,
        )
    else:
        print(
            f"[tracker --dry-run] Polling for {duration_seconds or 30}s (no database writes).",
            flush=True,
        )

    stop_requested = False
    old_sigint = signal.getsignal(signal.SIGINT)

    def _on_sigint(_sig, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    try:
        signal.signal(signal.SIGINT, _on_sigint)
    except ValueError:
        pass  # Non-main thread in tests.

    buf = EventBuffer(flush_interval_seconds=5.0, max_batch_size=10)
    started_mono = time.monotonic()
    last_heartbeat_mono = started_mono
    last_poll_ts: datetime | None = None

    stats = {
        "dry_run": dry_run,
        "db_path": target_db,
        "polled": 0,
        "recorded": 0,
        "skipped_privacy": 0,
        "sleep_gaps": 0,
        "pruned_on_start": pruned_on_start,
    }

    try:
        while not stop_requested:
            if duration_seconds is not None and (time.monotonic() - started_mono) >= duration_seconds:
                break

            sample = poll_fn()
            stats["polled"] += 1

            # Sleep/hibernate or suspend gap handling:
            # Flush pending events before the gap so build_sessions closes the previous session at last_poll_ts.
            if detect_sleep_gap(last_poll_ts, sample.ts, cfg.session_gap_seconds):
                stats["sleep_gaps"] += 1
                if not dry_run and engine is not None and len(buf) > 0:
                    flushed = flush_samples_to_db(engine, buf.drain(), cfg)
                    stats["recorded"] += flushed
                print(
                    f"[tracker] Sleep/pause gap detected ({last_poll_ts} -> {sample.ts}); closed prior session cleanly.",
                    flush=True,
                )

            last_poll_ts = sample.ts

            # Privacy gate before buffering or logging: never record or log titles for excluded/incognito apps.
            if should_skip_sample(sample, excluded_apps, excluded_domains):
                stats["skipped_privacy"] += 1
                if dry_run:
                    print(
                        f"[{sample.ts.strftime('%H:%M:%S')}] [SKIPPED excluded/private] proc={sample.process_name}",
                        flush=True,
                    )
            else:
                if dry_run:
                    app_lbl = extract_app_label(sample.process_name, sample.window_title, domain=sample.domain)
                    title_preview = sample.window_title[:70]
                    print(
                        f"[{sample.ts.strftime('%H:%M:%S')}] {sample.process_name} ({app_lbl}) "
                        f"| idle={sample.idle_seconds}s is_idle={sample.is_idle} | title={title_preview!r}",
                        flush=True,
                    )
                    stats["recorded"] += 1
                else:
                    buf.add(sample)
                    if buf.should_flush() and engine is not None:
                        stats["recorded"] += flush_samples_to_db(engine, buf.drain(), cfg)

            now_mono = time.monotonic()
            if now_mono - last_heartbeat_mono >= 60.0:
                last_heartbeat_mono = now_mono
                uptime_s = int(now_mono - started_mono)
                print(
                    f"[tracker heartbeat] alive uptime={uptime_s}s polled={stats['polled']} "
                    f"recorded={stats['recorded']} skipped_privacy={stats['skipped_privacy']}",
                    flush=True,
                )

            if duration_seconds is not None and (time.monotonic() - started_mono) >= duration_seconds:
                break
            time.sleep(max(0.05, interval_seconds))
    except KeyboardInterrupt:
        stop_requested = True
    finally:
        try:
            signal.signal(signal.SIGINT, old_sigint)
        except Exception:
            pass
        # Clean shutdown / Ctrl+C: flush remaining buffered samples and close open sessions at last persisted timestamp.
        # Crash safety: build_sessions closes the trailing session at the final persisted RawEvent without inventing timestamps.
        if not dry_run and engine is not None and len(buf) > 0:
            stats["recorded"] += flush_samples_to_db(engine, buf.drain(), cfg)
        elif not dry_run and engine is not None:
            sync_live_sessions(engine, settings=cfg)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Windows foreground & idle activity tracker.")
    parser.add_argument("--db", type=str, default=DEFAULT_LIVE_DB_PATH, help="SQLite DB path (default: data/live.db)")
    parser.add_argument("--interval", type=float, default=1.0, help="Poll interval in seconds (default: 1.0)")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be recorded without writing SQLite")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration in seconds before stopping (defaults to 30s when --dry-run)",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Confirm writing tracker events to a database other than data/activity.db",
    )
    args = parser.parse_args()

    if args.dry_run:
        existing = count_existing_sessions(args.db)
        print(
            f"[tracker --dry-run] Target database: {args.db} (existing sessions: {existing}; dry-run will not write)",
            flush=True,
        )
    else:
        confirm_db_write_target(args.db, yes=args.yes, action="tracker")

    duration = args.duration if args.duration is not None else (30.0 if args.dry_run else None)
    stats = run_tracker(
        db_path=args.db,
        interval_seconds=args.interval,
        dry_run=args.dry_run,
        duration_seconds=duration,
    )
    print(f"[tracker] Done: {stats}", flush=True)


if __name__ == "__main__":
    main()
