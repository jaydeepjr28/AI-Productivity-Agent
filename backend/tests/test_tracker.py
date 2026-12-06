from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from pathlib import Path
import sys

import chromadb
import httpx
import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import text
from sqlmodel import Session as DBSession
from sqlmodel import select

import backend.classify as classify_mod
import backend.tracker as tracker_mod

from backend.api import create_app
from backend.classify import classify_sessions_in_db, extract_app_label
from backend.db import (
    RawEvent,
    Session,
    Settings,
    TabEvent,
    build_sessions,
    get_engine,
    init_db,
)
from backend.tracker import (
    EventBuffer,
    WindowSample,
    _poll_windows_foreground,
    detect_sleep_gap,
    resolve_foreground_sample,
    run_tracker,
    should_skip_sample,
)


def test_settings_live_defaults_domain_migration_and_app_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ACTIVITY_DB_PATH", raising=False)
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.delenv("REFLECTION_DAY_MODE", raising=False)
    monkeypatch.delenv("CHROMA_PATH", raising=False)

    seed_cfg = Settings(_env_file=None)
    assert seed_cfg.db_path == "data/activity.db"
    assert seed_cfg.activity_db_path == "data/activity.db"
    assert seed_cfg.raw_event_retention_days == 14
    assert seed_cfg.effective_reflection_day_mode() == "latest_data"

    monkeypatch.setenv("ACTIVITY_DB_PATH", str(tmp_path / "live.db"))
    live_cfg = Settings(_env_file=None)
    assert live_cfg.db_path.endswith("live.db")
    assert live_cfg.activity_db_path.endswith("live.db")
    assert live_cfg.effective_reflection_day_mode() == "yesterday"
    assert Path(live_cfg.effective_chroma_path()).name == "chroma_live"
    assert Path(live_cfg.effective_checkpoint_db_path()).name == "checkpoints_live.db"

    # ALTER TABLE migration adds nullable domain to legacy raw_events without touching existing rows.
    db_file = tmp_path / "legacy_raw.db"
    engine = get_engine(db_file)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE raw_events ("
                "id INTEGER PRIMARY KEY, "
                "ts DATETIME NOT NULL, "
                "process_name VARCHAR NOT NULL, "
                "window_title VARCHAR NOT NULL, "
                "idle_seconds INTEGER NOT NULL DEFAULT 0, "
                "is_idle BOOLEAN NOT NULL DEFAULT 0)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO raw_events (ts, process_name, window_title, idle_seconds, is_idle) "
                "VALUES ('2026-12-05 10:00:00', 'brave.exe', 'Issue #1 - GitHub - Brave', 0, 0)"
            )
        )
    init_db(engine)
    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(raw_events)"))}
    assert "domain" in cols

    # extract_app_label prefers reported domain when present and falls back to title for seed rows.
    assert extract_app_label("brave.exe", "Opaque Page Title - Brave", domain="docs.python.org") == "Brave (docs.python.org)"
    assert extract_app_label("brave.exe", "New Tab - Brave", domain="") == "Brave"
    assert extract_app_label("brave.exe", "github.com/fastapi/fastapi - Brave", domain=None) == "Brave (github.com)"


def test_tracker_pure_logic_uwp_privacy_gap_batching_and_retention(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    now = datetime(2026, 12, 6, 10, 0, 0)

    # 1. UWP ApplicationFrameHost resolves hosted CoreWindow child PID.
    uwp = resolve_foreground_sample(
        now=now,
        hwnd=101,
        pid=200,
        window_title="Calculator",
        idle_seconds=0,
        process_name_resolver=lambda pid: {200: "ApplicationFrameHost.exe", 201: "CalculatorApp.exe"}.get(pid or 0, "unknown"),
        uwp_child_pid_resolver=lambda _h, _p: 201,
    )
    assert uwp.process_name == "CalculatorApp.exe"
    assert uwp.is_idle is False

    # 2. Elevated / access-denied PID records 'unknown' cleanly without crashing.
    elevated = resolve_foreground_sample(
        now=now,
        hwnd=102,
        pid=999,
        window_title="Task Manager",
        idle_seconds=0,
        process_name_resolver=lambda _pid: "unknown",
    )
    assert elevated.process_name == "unknown"

    # 3. Lock/secure desktop -> LockApp.exe + idle=True; hwnd=0 unlocked -> 'unknown'.
    locked = resolve_foreground_sample(now=now, hwnd=0, pid=0, window_title="", idle_seconds=0, secure_desktop=True)
    assert locked.process_name == "LockApp.exe" and locked.is_idle is True
    unlocked_empty = resolve_foreground_sample(now=now, hwnd=0, pid=0, window_title="", idle_seconds=5, secure_desktop=False)
    assert unlocked_empty.process_name == "unknown" and unlocked_empty.is_idle is False

    # 4. Passive media stays compatible with db._effective_idle rules when is_idle=True after idle threshold.
    media = resolve_foreground_sample(
        now=now,
        hwnd=103,
        pid=300,
        window_title="LangGraph Tutorial - YouTube - Brave",
        idle_seconds=120,
        process_name_resolver=lambda _p: "brave.exe",
    )
    assert media.is_idle is True
    media_sessions = build_sessions(
        [
            RawEvent(ts=now, process_name=media.process_name, window_title=media.window_title, idle_seconds=120, is_idle=True),
            RawEvent(ts=now + timedelta(seconds=15), process_name=media.process_name, window_title=media.window_title, idle_seconds=135, is_idle=True),
        ]
    )
    assert len(media_sessions) == 1 and media_sessions[0].category != "idle"

    # 5. Privacy filters skip excluded apps, domains, and Chrome/Edge/Brave/Firefox private windows.
    cfg = Settings(db_path=str(tmp_path / "t.db"))
    ex_apps = cfg.excluded_app_set()
    ex_doms = cfg.excluded_domain_set()
    private_samples = [
        WindowSample(now, "keepassxc.exe", "MyPasswords.kdbx", 0, False),
        WindowSample(now, "brave.exe", "Bank Login", 0, False, domain="chase.com"),
        WindowSample(now, "chrome.exe", "New Incognito Tab - Google Chrome", 0, False),
        WindowSample(now, "msedge.exe", "InPrivate - Microsoft Edge", 0, False),
        WindowSample(now, "brave.exe", "Dashboard - Brave (Private)", 0, False),
        WindowSample(now, "firefox.exe", "Docs — Mozilla Firefox Private Browsing", 0, False),
    ]
    for s in private_samples:
        assert should_skip_sample(s, ex_apps, ex_doms) is True

    # 6. Gap/sleep detection & EventBuffer batching.
    assert detect_sleep_gap(now, now + timedelta(seconds=10), 45) is False
    assert detect_sleep_gap(now, now + timedelta(seconds=90), 45) is True

    buf = EventBuffer(flush_interval_seconds=5.0, max_batch_size=3)
    buf.add(uwp, now_mono=10.0)
    assert buf.should_flush(now_mono=12.0) is False
    assert buf.should_flush(now_mono=15.0) is True
    buf.add(uwp, now_mono=12.0)
    buf.add(uwp, now_mono=13.0)
    assert buf.should_flush(now_mono=13.0) is True
    assert len(buf.drain(now_mono=13.0)) == 3 and len(buf) == 0

    # 7. run_tracker prunes old raw_events on startup, skips private samples without logging titles, and builds sessions.
    live_db = tmp_path / "live.db"
    eng = get_engine(live_db)
    init_db(eng)
    with DBSession(eng) as db:
        db.add(RawEvent(ts=datetime.now() - timedelta(days=20), process_name="Code.exe", window_title="old.py", idle_seconds=0, is_idle=False))
        db.add(RawEvent(ts=datetime.now() - timedelta(days=2), process_name="Code.exe", window_title="recent.py", idle_seconds=0, is_idle=False))
        db.commit()

    base = datetime.now().replace(microsecond=0)
    seq = iter(
        [
            WindowSample(base, "keepass.exe", "TOP_SECRET_VAULT", 0, False),
            WindowSample(base + timedelta(seconds=1), "Code.exe", "tracker.py - VS Code", 0, False),
            WindowSample(base + timedelta(seconds=2), "Code.exe", "tracker.py - VS Code", 0, False),
        ]
    )
    stats = run_tracker(
        db_path=live_db,
        interval_seconds=0.05,
        duration_seconds=0.25,
        poll_fn=lambda: next(seq, WindowSample(base + timedelta(seconds=3), "Code.exe", "tracker.py - VS Code", 0, False)),
        settings=Settings(db_path=str(live_db), raw_event_retention_days=14),
    )
    out = capsys.readouterr().out
    assert "TOP_SECRET_VAULT" not in out
    assert stats["pruned_on_start"] == 1
    assert stats["skipped_privacy"] >= 1
    with DBSession(eng) as db:
        raw_titles = [r.window_title for r in db.exec(select(RawEvent)).all()]
        assert "old.py" not in raw_titles
        assert "TOP_SECRET_VAULT" not in raw_titles
        assert any("tracker.py" in t for t in raw_titles)
        assert len(db.exec(select(Session)).all()) >= 1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only foreground polling smoke check")
def test_windows_foreground_poll_smoke() -> None:
    sample = _poll_windows_foreground()
    assert isinstance(sample.process_name, str) and len(sample.process_name) > 0
    assert sample.idle_seconds >= 0
    assert isinstance(sample.is_idle, bool)


def test_ingest_tab_auth_validation_exclusions_and_timestamp_matching(tmp_path: Path) -> None:
    db_file = tmp_path / "ingest_live.db"
    eng = get_engine(db_file)
    init_db(eng)

    t0 = datetime(2026, 12, 6, 14, 0, 0)
    with DBSession(eng) as db:
        db.add_all(
            [
                RawEvent(ts=t0, process_name="brave.exe", window_title="Home - Brave", idle_seconds=0, is_idle=False),
                RawEvent(ts=t0 + timedelta(seconds=10), process_name="brave.exe", window_title="Repo - Brave", idle_seconds=0, is_idle=False),
                RawEvent(ts=t0 + timedelta(seconds=20), process_name="Code.exe", window_title="api.py - VS Code", idle_seconds=0, is_idle=False),
                RawEvent(ts=t0 + timedelta(seconds=30), process_name="brave.exe", window_title="Account - Brave", idle_seconds=0, is_idle=False),
                RawEvent(ts=t0 + timedelta(seconds=45), process_name="brave.exe", window_title="Settings - Brave", idle_seconds=0, is_idle=False),
            ]
        )
        db.commit()

    secret = "test-shared-secret-token"
    app = create_app(db_path=db_file, chroma_path=tmp_path / "chroma_live", enable_scheduler=False, ingest_token=secret)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Missing or wrong token rejected (401).
            assert (await client.post("/ingest/tab", json={"hostname": "github.com"})).status_code == 401
            assert (
                await client.post("/ingest/tab", json={"hostname": "github.com"}, headers={"X-Ingest-Token": "wrong"})
            ).status_code == 401

            # 2. Full URLs, paths, or query strings rejected (422).
            bad = await client.post(
                "/ingest/tab",
                json={"hostname": "https://github.com/user/repo?tab=1"},
                headers={"X-Ingest-Token": secret},
            )
            assert bad.status_code == 422

            # 3. Valid hostname applies from t0 until next report.
            ok1 = await client.post(
                "/ingest/tab",
                json={"hostname": "github.com", "ts": t0.isoformat()},
                headers={"X-Ingest-Token": secret},
            )
            assert ok1.status_code == 200 and ok1.json()["stored"] is True
            assert ok1.json()["matched_events"] >= 2

            # 4. Excluded domain dropped before storing (never saved to tab_events or raw_events), stopping github.com span.
            ex = await client.post(
                "/ingest/tab",
                json={"hostname": "chase.com", "ts": (t0 + timedelta(seconds=25)).isoformat()},
                headers={"X-Ingest-Token": secret},
            )
            assert ex.status_code == 200 and ex.json()["stored"] is False and ex.json()["status"] == "ignored_excluded"

            # 5. Internal page reports null domain cleanly.
            clr = await client.post(
                "/ingest/tab",
                json={"hostname": None, "ts": (t0 + timedelta(seconds=40)).isoformat()},
                headers={"X-Ingest-Token": secret},
            )
            assert clr.status_code == 200 and clr.json()["status"] == "cleared"

    asyncio.run(_run())

    with DBSession(eng) as db:
        tab_domains = [t.domain for t in db.exec(select(TabEvent)).all()]
        assert "chase.com" not in tab_domains
        assert "github.com" in tab_domains
        evs = db.exec(select(RawEvent).order_by(RawEvent.ts.asc())).all()
        assert evs[0].domain == "github.com"
        assert evs[1].domain == "github.com"
        assert evs[2].domain is None  # Non-browser Code.exe untouched
        assert evs[3].domain != "chase.com" and evs[3].domain == ""
        assert evs[4].domain == ""
        sessions = db.exec(select(Session).order_by(Session.start.asc())).all()
        assert any(s.app_label == "Brave (github.com)" for s in sessions)


def test_rules_first_routing_and_empty_or_partial_live_db_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "live_empty_and_partial.db"
    eng = get_engine(db_file)
    init_db(eng)
    chroma_dir = tmp_path / "chroma_live"
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))

    class _CountingModel:
        def __init__(self) -> None:
            self.calls = 0

        def with_structured_output(self, _schema):
            parent = self

            class _Run:
                def invoke(self, _messages):
                    parent.calls += 1
                    return {
                        "category": "tutorial",
                        "confidence": 0.92,
                        "reason": "educational stream",
                        "topic_label": "Programming tutorial",
                    }

            return _Run()

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return AIMessage(content="No tracked activity has been recorded in this database yet.")

    empty_app = create_app(
        db_path=db_file,
        chroma_client=chroma_client,
        chroma_path=chroma_dir,
        agent_model=_CountingModel(),
        enable_scheduler=False,
        ingest_token="live-token",
    )

    async def _check_empty() -> None:
        transport = httpx.ASGITransport(app=empty_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for ep in ("/health", "/usage", "/sessions", "/goals/progress", "/review/queue", "/review/stats", "/plans", "/memory"):
                res = await client.get(ep)
                assert res.status_code == 200, f"{ep} failed on empty DB: {res.text}"
            assert (await client.get("/health")).json()["session_count"] == 0
            chat = await client.post("/chat", json={"message": "How did today go?", "thread_id": "empty-live"})
            assert chat.status_code == 200 and "event: done" in chat.text

    asyncio.run(_check_empty())

    # Now add 1 unambiguous (Outlook) and 1 ambiguous (Brave youtube.com) session and verify rules_first skips LLM on Outlook.
    t0 = datetime(2026, 12, 6, 9, 0, 0)
    with DBSession(eng) as db:
        db.add_all(
            [
                RawEvent(ts=t0, process_name="outlook.exe", window_title="Inbox - Outlook", idle_seconds=0, is_idle=False),
                RawEvent(ts=t0 + timedelta(seconds=30), process_name="outlook.exe", window_title="Inbox - Outlook", idle_seconds=0, is_idle=False),
                RawEvent(ts=t0 + timedelta(seconds=60), process_name="brave.exe", window_title="PyTorch Tutorial - YouTube - Brave", idle_seconds=0, is_idle=False, domain="youtube.com"),
                RawEvent(ts=t0 + timedelta(seconds=90), process_name="brave.exe", window_title="PyTorch Tutorial - YouTube - Brave", idle_seconds=0, is_idle=False, domain="youtube.com"),
            ]
        )
        db.commit()

    clf_model = _CountingModel()
    stats = classify_sessions_in_db(
        eng,
        model=clf_model,
        model_name="ollama:qwen3:4b",
        rules_first=True,
        chroma_client=chroma_client,
        chroma_path=chroma_dir,
        cache={},
    )
    assert clf_model.calls == 1
    assert stats["routed_rules"] == 1
    assert stats["routed_llm"] == 1
    assert stats["skipped_model_share"] == 0.5

    async def _check_partial() -> None:
        transport = httpx.ASGITransport(app=empty_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            today_str = "2026-12-06"
            s_res = await client.get(f"/sessions?day={today_str}")
            u_res = await client.get(f"/usage?start={today_str}&end={today_str}&group_by=category")
            r_res = await client.get("/review/queue")
            assert s_res.status_code == 200 and len(s_res.json()["sessions"]) == 2
            assert u_res.status_code == 200 and u_res.json()["active_minutes"] > 0
            assert r_res.status_code == 200 and r_res.json()["total"] == 1
            assert r_res.json()["items"][0]["app_label"] == "Brave (youtube.com)"

    asyncio.run(_check_partial())


def test_cli_write_commands_print_target_and_require_yes_for_non_seed_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    live_db = tmp_path / "live.db"
    eng = get_engine(live_db)
    init_db(eng)
    t0 = datetime(2026, 12, 6, 10, 0, 0)
    with DBSession(eng) as db:
        db.add(
            Session(
                start=t0,
                end=t0 + timedelta(minutes=15),
                process_name="Code.exe",
                app_label="VS Code",
                topic_label="Writing tests",
                title="test.py - VS Code",
                category="deep_work",
                category_source="rules",
                confidence=0.65,
                needs_review=True,
                day="2026-12-06",
                duration_minutes=15.0,
            )
        )
        db.commit()

    # 1. classify --classify-db and --reclassify against non-seed DB print target & count and exit without --yes.
    for flags in (["--classify-db", "--db", str(live_db)], ["--reclassify", "--db", str(live_db)]):
        monkeypatch.setattr(sys, "argv", ["backend.classify", *flags])
        with pytest.raises(SystemExit):
            classify_mod.main()
        out = capsys.readouterr().out
        assert str(live_db) in out and "existing sessions: 1" in out

    # 2. tracker non-dry-run against non-seed DB prints target & count, exits without --yes, and creates nothing if absent.
    fresh_live = tmp_path / "new_live.db"
    monkeypatch.setattr(sys, "argv", ["backend.tracker", "--db", str(fresh_live)])
    with pytest.raises(SystemExit):
        tracker_mod.main()
    out = capsys.readouterr().out
    assert str(fresh_live) in out and "existing sessions: 0" in out
    assert not fresh_live.exists()

    # 3. tracker --dry-run does not require --yes and does not create DB.
    monkeypatch.setattr(
        tracker_mod,
        "_poll_windows_foreground",
        lambda: WindowSample(t0, "Code.exe", "dry.py - VS Code", 0, False),
    )
    monkeypatch.setattr(sys, "argv", ["backend.tracker", "--dry-run", "--db", str(fresh_live), "--interval", "0.05", "--duration", "0.06"])
    tracker_mod.main()
    dry_out = capsys.readouterr().out
    assert str(fresh_live) in dry_out and "existing sessions: 0" in dry_out
    assert not fresh_live.exists()

    # 4. tracker with --yes runs and prints target & count.
    monkeypatch.setattr(sys, "argv", ["backend.tracker", "--db", str(live_db), "--yes", "--interval", "0.05", "--duration", "0.06"])
    tracker_mod.main()
    yes_out = capsys.readouterr().out
    assert str(live_db) in yes_out and "existing sessions: 1" in yes_out

    # 5. classify targeting data/activity.db runs without --yes inside an isolated cwd.
    monkeypatch.chdir(tmp_path)
    seed_db = tmp_path / "data" / "activity.db"
    init_db(get_engine(seed_db))
    monkeypatch.setattr(classify_mod, "is_model_available", lambda *_a, **_kw: (True, "mock"))
    called: list[bool] = []
    monkeypatch.setattr(
        classify_mod,
        "classify_sessions_in_db",
        lambda *_a, **_kw: (called.append(True) or {"classified": 0, "routed_rules": 0, "routed_llm": 0, "skipped_model_share": 0.0, "changed_category": 0, "remaining_needs_review": 0, "low_confidence": 0, "skipped_user": 0, "skipped_classified": 0, "cache_hits": 0, "indexed_sessions": 0, "elapsed_seconds": 0.0}),
    )
    monkeypatch.setattr(sys, "argv", ["backend.classify", "--classify-db", "--db", "data/activity.db"])
    classify_mod.main()
    seed_out = capsys.readouterr().out
    assert "data/activity.db" in seed_out and "existing sessions: 0" in seed_out and called == [True]
