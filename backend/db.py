from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any

from pydantic import NaiveDatetime
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import JSON, Column, delete, event, insert, text
from sqlalchemy.engine import Engine
from sqlmodel import Field, SQLModel, select
from sqlmodel import Session as DBSession

from backend.classify import (
    BROWSER_PROCESSES,
    classify_by_rules,
    extract_app_label,
    extract_domain,
)
from backend.seed import DEFAULT_SEED_PATH, generate_synthetic_dataset

MEDIA_PROCESSES = {"vlc.exe", "mpv.exe", "wmplayer.exe", "netflix.exe"}
PASSIVE_TITLE_MARKERS = (
    "youtube",
    "netflix",
    "twitch",
    "coursera",
    "udemy",
    "lecture",
    "vimeo",
)
INCOGNITO_MARKERS = (
    "[inprivate]",
    "(inprivate)",
    "new incognito",
    "(incognito)",
    "- inprivate",
    "- incognito",
    "private browsing",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    db_path: str = "data/activity.db"
    seed_path: str = str(DEFAULT_SEED_PATH)
    raw_event_retention_days: int = 30
    excluded_apps: str = "keepass.exe,keepassxc.exe,1password.exe,bitwarden.exe"
    excluded_domains: str = "chase.com,bankofamerica.com,1password.com,bitwarden.com"
    classifier_model: str = "ollama:qwen3:8b"
    agent_model: str = "google_genai:gemini-3.5-flash-lite"
    llm_model: str = "google_genai:gemini-3.5-flash-lite"
    embedding_model: str = "local"
    chroma_path: str = "data/chroma"
    google_api_key: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    allow_cloud_titles: bool = False
    run_live_agent_evals: bool = False
    low_confidence_threshold: float = 0.7
    session_gap_seconds: int = 45
    passive_media_limit_seconds: int = 2700
    micro_switch_max_seconds: int = 20

    def excluded_app_set(self) -> set[str]:
        return {item.strip().lower() for item in self.excluded_apps.split(",") if item.strip()}

    def excluded_domain_set(self) -> set[str]:
        return {item.strip().lower() for item in self.excluded_domains.split(",") if item.strip()}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    cfg = Settings()
    if cfg.google_api_key and not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = cfg.google_api_key
    if cfg.gemini_api_key and not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = cfg.gemini_api_key
    return cfg


class RawEvent(SQLModel, table=True):
    __tablename__ = "raw_events"

    id: int | None = Field(default=None, primary_key=True)
    ts: NaiveDatetime = Field(index=True)
    process_name: str = Field(index=True)
    window_title: str
    idle_seconds: int = 0
    is_idle: bool = False


class Session(SQLModel, table=True):
    __tablename__ = "sessions"

    id: int | None = Field(default=None, primary_key=True)
    start: NaiveDatetime = Field(index=True)
    end: NaiveDatetime = Field(index=True)
    process_name: str = Field(index=True)
    app_label: str = Field(default="", index=True)
    topic_label: str = Field(default="")
    title: str
    category: str = Field(index=True)
    confidence: float = 0.5
    needs_review: bool = Field(default=False, index=True)
    classification_reason: str = Field(default="")
    day: str = Field(index=True)
    duration_minutes: float = 0.0


class Goal(SQLModel, table=True):
    __tablename__ = "goals"

    id: str = Field(primary_key=True)
    name: str
    categories: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    operator: str = ">="
    target_minutes: int
    description: str = ""


class CategoryOverride(SQLModel, table=True):
    __tablename__ = "category_overrides"

    process_name: str = Field(primary_key=True)
    category: str
    confidence: float = 0.95


class MemoryNote(SQLModel, table=True):
    __tablename__ = "memory_notes"

    id: int | None = Field(default=None, primary_key=True)
    note: str
    created_at: NaiveDatetime = Field(default_factory=datetime.now, index=True)


class Proposal(SQLModel, table=True):
    __tablename__ = "proposals"

    id: int | None = Field(default=None, primary_key=True)
    kind: str = Field(index=True)  # "focus_plan" | "app_limit"
    details: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    status: str = Field(default="pending", index=True)  # "pending" | "approved" | "rejected"
    created_at: NaiveDatetime = Field(default_factory=datetime.now, index=True)
    decided_at: NaiveDatetime | None = Field(default=None)


class ApprovedFocusPlan(SQLModel, table=True):
    __tablename__ = "approved_focus_plans"

    id: int | None = Field(default=None, primary_key=True)
    proposal_id: int = Field(index=True)
    day: str = Field(index=True)
    blocks: list[dict] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    note: str = ""
    created_at: NaiveDatetime = Field(default_factory=datetime.now)


class ApprovedAppLimit(SQLModel, table=True):
    __tablename__ = "approved_app_limits"

    id: int | None = Field(default=None, primary_key=True)
    proposal_id: int = Field(index=True)
    target: str = Field(index=True)
    max_minutes_per_day: int
    days: Any = Field(default="all", sa_column=Column(JSON, nullable=False))
    created_at: NaiveDatetime = Field(default_factory=datetime.now)


def app_limit_applies_on_day(days: Any, target_day: date | str) -> bool:
    """Return True if an approved app_limit applies on the given calendar day."""
    day_obj = date.fromisoformat(target_day) if isinstance(target_day, str) else target_day
    if isinstance(days, str):
        scope = days.strip().lower()
        if scope in ("all", ""):
            return True
        if scope == "weekdays":
            return day_obj.weekday() < 5
        if scope == "weekends":
            return day_obj.weekday() >= 5
        return day_obj.strftime("%A").lower() == scope
    if isinstance(days, list):
        wanted = {str(d).strip().lower() for d in days}
        return day_obj.strftime("%A").lower() in wanted
    return True


def get_engine(db_path: str | Path | None = None) -> Engine:
    path_str = str(db_path or get_settings().db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{path_str}"
    else:
        url = "sqlite://"

    from sqlmodel import create_engine

    engine = create_engine(url, connect_args={"check_same_thread": False})
    if path_str != ":memory:":
        @event.listens_for(engine, "connect")
        def _set_wal_mode(dbapi_conn, _record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()
    return engine


def init_db(engine: Engine) -> None:
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(sessions)"))}
        if cols and "app_label" not in cols:
            conn.execute(text("ALTER TABLE sessions ADD COLUMN app_label VARCHAR DEFAULT ''"))
        if cols and "needs_review" not in cols:
            conn.execute(text("ALTER TABLE sessions ADD COLUMN needs_review BOOLEAN DEFAULT 0"))
        if cols and "classification_reason" not in cols:
            conn.execute(text("ALTER TABLE sessions ADD COLUMN classification_reason VARCHAR DEFAULT ''"))
        if cols and "topic_label" not in cols:
            conn.execute(text("ALTER TABLE sessions ADD COLUMN topic_label VARCHAR DEFAULT ''"))
        limit_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(approved_app_limits)"))}
        if limit_cols and "days" not in limit_cols:
            conn.execute(text("ALTER TABLE approved_app_limits ADD COLUMN days JSON DEFAULT '\"all\"'"))


def is_incognito_window(process_name: str, window_title: str) -> bool:
    title_low = window_title.lower()
    if "[inprivate]" in title_low or "new incognito tab" in title_low:
        return True
    if process_name.strip().lower() in BROWSER_PROCESSES:
        return any(marker in title_low for marker in INCOGNITO_MARKERS)
    return False


def is_excluded_event(
    process_name: str,
    window_title: str,
    excluded_apps: set[str] | None = None,
    excluded_domains: set[str] | None = None,
) -> bool:
    cfg = get_settings()
    apps = excluded_apps if excluded_apps is not None else cfg.excluded_app_set()
    if process_name.strip().lower() in apps:
        return True
    if is_incognito_window(process_name, window_title):
        return True
    domains = excluded_domains if excluded_domains is not None else cfg.excluded_domain_set()
    if domains:
        title_low = window_title.lower()
        detected = extract_domain(window_title=window_title)
        if detected and any(detected == d or detected.endswith(f".{d}") for d in domains):
            return True
        if any(d in title_low for d in domains):
            return True
    return False


def is_passive_media(process_name: str, window_title: str) -> bool:
    proc = process_name.strip().lower()
    if proc in MEDIA_PROCESSES:
        return True
    if proc in BROWSER_PROCESSES:
        title_low = window_title.lower()
        return any(marker in title_low for marker in PASSIVE_TITLE_MARKERS)
    return False


def _effective_idle(ev: RawEvent, passive_limit_seconds: int) -> bool:
    proc = ev.process_name.strip().lower()
    if proc == "lockapp.exe":
        return True
    if not ev.is_idle:
        return False
    if is_passive_media(ev.process_name, ev.window_title):
        return ev.idle_seconds > passive_limit_seconds
    return True


def _infer_gap_threshold(events: list[RawEvent], configured_gap: int) -> int:
    if configured_gap > 0:
        return configured_gap
    deltas = [
        (events[i].ts - events[i - 1].ts).total_seconds()
        for i in range(1, len(events))
        if 0 < (events[i].ts - events[i - 1].ts).total_seconds() <= 120
    ]
    if not deltas:
        return 45
    return max(5, int(median(deltas) * 3))


@dataclass(slots=True)
class _Span:
    start: datetime
    end: datetime
    process_name: str
    app_label: str
    title: str
    is_idle: bool
    gap_after: bool


def build_sessions(
    events: list[RawEvent],
    overrides: dict[str, str] | None = None,
    gap_threshold_seconds: int | None = None,
    passive_media_limit_seconds: int | None = None,
    micro_switch_max_seconds: int | None = None,
    excluded_apps: set[str] | None = None,
    excluded_domains: set[str] | None = None,
) -> list[Session]:
    """Collapse chronological raw poll events into cleaned, midnight-split Session rows."""
    cfg = get_settings()
    gap_limit = gap_threshold_seconds if gap_threshold_seconds is not None else cfg.session_gap_seconds
    passive_limit = (
        passive_media_limit_seconds if passive_media_limit_seconds is not None else cfg.passive_media_limit_seconds
    )
    micro_limit = micro_switch_max_seconds if micro_switch_max_seconds is not None else cfg.micro_switch_max_seconds
    excluded = excluded_apps if excluded_apps is not None else cfg.excluded_app_set()
    ex_domains = excluded_domains if excluded_domains is not None else cfg.excluded_domain_set()

    filtered = [e for e in events if not is_excluded_event(e.process_name, e.window_title, excluded, ex_domains)]
    if not filtered:
        return []
    filtered.sort(key=lambda e: e.ts)

    gap_limit = _infer_gap_threshold(filtered, gap_limit)

    # Step 1: group consecutive same-app + same-site + same-idle-state events; split on gaps > gap_limit.
    spans: list[_Span] = []
    run_start = filtered[0].ts
    run_proc = filtered[0].process_name
    run_label = extract_app_label(filtered[0].process_name, filtered[0].window_title)
    run_idle = _effective_idle(filtered[0], passive_limit)
    title_weights: dict[str, float] = {filtered[0].window_title: 0.0}

    for idx in range(len(filtered)):
        cur = filtered[idx]
        nxt = filtered[idx + 1] if idx + 1 < len(filtered) else None

        if nxt is None:
            best_title = max(title_weights.items(), key=lambda kv: kv[1])[0]
            spans.append(_Span(run_start, cur.ts, run_proc, run_label, best_title, run_idle, gap_after=True))
            break

        delta = (nxt.ts - cur.ts).total_seconds()
        nxt_idle = _effective_idle(nxt, passive_limit)
        nxt_label = extract_app_label(nxt.process_name, nxt.window_title)
        has_gap = delta > gap_limit
        same_app = cur.process_name.strip().lower() == nxt.process_name.strip().lower()
        same_context = same_app and (run_label == nxt_label)

        if not has_gap and same_context and run_idle == nxt_idle:
            title_weights[cur.window_title] = title_weights.get(cur.window_title, 0.0) + max(delta, 1.0)
            title_weights.setdefault(nxt.window_title, 0.0)
            continue

        # Close current span: at nxt.ts when switching continuously, or cur.ts on lock/sleep/crash gap.
        span_end = cur.ts if has_gap else nxt.ts
        if not has_gap:
            title_weights[cur.window_title] = title_weights.get(cur.window_title, 0.0) + max(delta, 1.0)
        best_title = max(title_weights.items(), key=lambda kv: kv[1])[0]
        spans.append(_Span(run_start, span_end, run_proc, run_label, best_title, run_idle, gap_after=has_gap))

        run_start = nxt.ts
        run_proc = nxt.process_name
        run_label = nxt_label
        run_idle = nxt_idle
        title_weights = {nxt.window_title: 0.0}

    # Step 2: absorb short micro-switches surrounded by the same active app/site without gaps.
    if micro_limit > 0 and len(spans) >= 3:
        merged: list[_Span] = []
        i = 0
        while i < len(spans):
            if (
                i + 2 < len(spans)
                and not spans[i].gap_after
                and not spans[i + 1].gap_after
                and not spans[i].is_idle
                and not spans[i + 1].is_idle
                and not spans[i + 2].is_idle
                and spans[i].process_name.lower() == spans[i + 2].process_name.lower()
                and spans[i].app_label == spans[i + 2].app_label
                and (spans[i + 1].end - spans[i + 1].start).total_seconds() <= micro_limit
            ):
                # Merge middle micro-switch and any trailing chain of same-app surrounding spans.
                dur_left = (spans[i].end - spans[i].start).total_seconds()
                dur_right = (spans[i + 2].end - spans[i + 2].start).total_seconds()
                combined = _Span(
                    start=spans[i].start,
                    end=spans[i + 2].end,
                    process_name=spans[i].process_name,
                    app_label=spans[i].app_label,
                    title=spans[i].title if dur_left >= dur_right else spans[i + 2].title,
                    is_idle=False,
                    gap_after=spans[i + 2].gap_after,
                )
                spans[i + 2] = combined
                i += 2
                continue
            merged.append(spans[i])
            i += 1
        spans = merged

    # Step 3: classify each span and split across midnight boundaries.
    sessions: list[Session] = []
    for sp in spans:
        if sp.end < sp.start:
            continue
        category, confidence = classify_by_rules(
            sp.process_name,
            is_idle=sp.is_idle,
            overrides=overrides,
            app_label=sp.app_label,
            window_title=sp.title,
        )
        cur_dt = sp.start
        while True:
            next_midnight = datetime.combine(cur_dt.date() + timedelta(days=1), time.min)
            seg_end = min(sp.end, next_midnight)
            dur_min = round((seg_end - cur_dt).total_seconds() / 60.0, 4)
            if dur_min > 0 or sp.start == sp.end:
                sessions.append(
                    Session(
                        start=cur_dt,
                        end=seg_end,
                        process_name=sp.process_name,
                        app_label=sp.app_label,
                        title=sp.title,
                        category=category,
                        confidence=confidence,
                        needs_review=confidence < cfg.low_confidence_threshold and category != "idle",
                        classification_reason="rules baseline",
                        day=cur_dt.date().isoformat(),
                        duration_minutes=dur_min,
                    )
                )
            if seg_end >= sp.end:
                break
            cur_dt = next_midnight

    return sessions


def get_overrides_map(db: DBSession) -> dict[str, str]:
    rows = db.exec(select(CategoryOverride)).all()
    return {row.process_name.lower(): row.category for row in rows}


def prune_old_raw_events(
    db: DBSession,
    retention_days: int | None = None,
    now: datetime | None = None,
) -> int:
    days = retention_days if retention_days is not None else get_settings().raw_event_retention_days
    cutoff = (now or datetime.now()) - timedelta(days=days)
    result = db.exec(delete(RawEvent).where(RawEvent.ts < cutoff))
    db.commit()
    return int(result.rowcount or 0)


def load_seed(
    engine: Engine | None = None,
    seed_path: str | Path | None = None,
    replace: bool = True,
) -> dict[str, int]:
    """Import synthetic_seed.json (or generate if absent) into SQLite and build sessions."""
    cfg = get_settings()
    eng = engine or get_engine()
    init_db(eng)

    path = Path(seed_path or cfg.seed_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = generate_synthetic_dataset()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    excluded = cfg.excluded_app_set()
    excluded_domains = cfg.excluded_domain_set()
    raw_dicts: list[dict] = []
    raw_objs: list[RawEvent] = []
    dropped = 0
    for ev in data.get("raw_events", []):
        if is_excluded_event(ev["process_name"], ev["window_title"], excluded, excluded_domains):
            dropped += 1
            continue
        ts_dt = datetime.fromisoformat(ev["ts"])
        raw_dicts.append(
            {
                "ts": ts_dt,
                "process_name": ev["process_name"],
                "window_title": ev["window_title"],
                "idle_seconds": ev["idle_seconds"],
                "is_idle": ev["is_idle"],
            }
        )
        raw_objs.append(
            RawEvent(
                ts=ts_dt,
                process_name=ev["process_name"],
                window_title=ev["window_title"],
                idle_seconds=ev["idle_seconds"],
                is_idle=ev["is_idle"],
            )
        )

    poll_step = int(data.get("metadata", {}).get("poll_step_seconds", 15))
    gap_threshold = max(cfg.session_gap_seconds, poll_step * 3)

    with DBSession(eng) as db:
        if replace:
            db.exec(delete(RawEvent))
            db.exec(delete(Session))
            db.exec(delete(Goal))
            db.commit()

        overrides = get_overrides_map(db)
        sessions = build_sessions(
            raw_objs,
            overrides=overrides,
            gap_threshold_seconds=gap_threshold,
            passive_media_limit_seconds=cfg.passive_media_limit_seconds,
            micro_switch_max_seconds=max(cfg.micro_switch_max_seconds, poll_step + 2),
            excluded_apps=excluded,
            excluded_domains=excluded_domains,
        )

        if raw_dicts:
            db.execute(insert(RawEvent), raw_dicts)
        if sessions:
            db.execute(
                insert(Session),
                [
                    {
                        "start": s.start,
                        "end": s.end,
                        "process_name": s.process_name,
                        "app_label": s.app_label,
                        "topic_label": s.topic_label,
                        "title": s.title,
                        "category": s.category,
                        "confidence": s.confidence,
                        "needs_review": s.needs_review,
                        "classification_reason": s.classification_reason,
                        "day": s.day,
                        "duration_minutes": s.duration_minutes,
                    }
                    for s in sessions
                ],
            )
        for g in data.get("goals", []):
            db.merge(
                Goal(
                    id=g["id"],
                    name=g["name"],
                    categories=g["categories"],
                    operator=g["operator"],
                    target_minutes=g["target_minutes"],
                    description=g.get("description", ""),
                )
            )
        db.commit()

    return {
        "raw_events": len(raw_dicts),
        "dropped_private": dropped,
        "sessions": len(sessions),
        "goals": len(data.get("goals", [])),
    }
