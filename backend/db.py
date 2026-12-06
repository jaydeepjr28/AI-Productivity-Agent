from __future__ import annotations

from bisect import bisect_right
import json
import os
import random
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any, Literal

from pydantic import AliasChoices, NaiveDatetime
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
    is_ambiguous_app,
)
from backend.seed import CATEGORIES, DEFAULT_SEED_PATH, generate_synthetic_dataset, generate_synthetic_plans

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
    " inprivate",
    "new inprivate",
    "new incognito",
    "(incognito)",
    "- incognito",
    "new private tab",
    "(private)",
    "[private]",
    "private browsing",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    db_path: str = Field(
        default="data/activity.db",
        validation_alias=AliasChoices("ACTIVITY_DB_PATH", "DB_PATH"),
    )
    seed_path: str = str(DEFAULT_SEED_PATH)
    checkpoint_db_path: str = "data/checkpoints.db"
    max_active_memory_notes: int = 15
    enable_scheduler: bool = False
    reflection_hour: int = 23
    reflection_minute: int = 0
    reflection_day_mode: Literal["latest_data", "yesterday"] = "latest_data"
    raw_event_retention_days: int = 14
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
    ingest_token: str = ""
    low_confidence_threshold: float = 0.7
    review_audit_ratio: float = 0.15
    review_audit_seed: int = 42
    session_gap_seconds: int = 45
    passive_media_limit_seconds: int = 2700
    micro_switch_max_seconds: int = 20

    @property
    def activity_db_path(self) -> str:
        return self.db_path

    def is_live_db(self) -> bool:
        return Path(self.db_path).name.lower() == "live.db"

    def effective_reflection_day_mode(self) -> Literal["latest_data", "yesterday"]:
        if (
            self.is_live_db()
            and self.reflection_day_mode == "latest_data"
            and not os.environ.get("REFLECTION_DAY_MODE")
        ):
            return "yesterday"
        return self.reflection_day_mode

    def effective_chroma_path(self) -> str:
        if (
            self.is_live_db()
            and self.chroma_path == "data/chroma"
            and not os.environ.get("CHROMA_PATH")
        ):
            return str(Path(self.db_path).parent / "chroma_live")
        return self.chroma_path

    def effective_checkpoint_db_path(self) -> str:
        if (
            self.is_live_db()
            and self.checkpoint_db_path == "data/checkpoints.db"
            and not os.environ.get("CHECKPOINT_DB_PATH")
        ):
            return str(Path(self.db_path).parent / "checkpoints_live.db")
        return self.checkpoint_db_path

    def excluded_app_set(self) -> set[str]:
        return {item.strip().lower() for item in self.excluded_apps.split(",") if item.strip()}

    def excluded_domain_set(self) -> set[str]:
        return {item.strip().lower() for item in self.excluded_domains.split(",") if item.strip()}

    def is_domain_excluded(self, domain: str | None) -> bool:
        clean = (domain or "").strip().lower()
        if not clean:
            return False
        return any(clean == d or clean.endswith(f".{d}") for d in self.excluded_domain_set())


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
    domain: str | None = Field(default=None, index=True)


class TabEvent(SQLModel, table=True):
    __tablename__ = "tab_events"

    id: int | None = Field(default=None, primary_key=True)
    ts: NaiveDatetime = Field(index=True)
    domain: str = Field(default="", index=True)  # "" clears active domain (internal/excluded tab)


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
    category_source: str = Field(default="rules", index=True)  # "rules" | "llm" | "user"
    day: str = Field(index=True)
    duration_minutes: float = 0.0


class LabelCorrection(SQLModel, table=True):
    __tablename__ = "label_corrections"

    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(index=True)
    original_category: str
    original_confidence: float
    original_category_source: str = Field(default="rules")
    original_needs_review: bool = Field(default=True)
    corrected_category: str
    review_reason: str = Field(default="", index=True)
    created_at: NaiveDatetime = Field(default_factory=datetime.now, index=True)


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
    kind: str = Field(default="pattern", index=True)  # "pattern" | "preference" | "goal"
    source: str = Field(default="chat", index=True)  # "user" | "chat" | "reflection"
    status: str = Field(default="active", index=True)  # "active" | "archived"
    pinned: bool = Field(default=False, index=True)
    confidence: float = Field(default=0.8)
    evidence: dict | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    params: dict | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    created_at: NaiveDatetime = Field(default_factory=datetime.now, index=True)
    updated_at: NaiveDatetime = Field(default_factory=datetime.now, index=True)


class MemoryEvent(SQLModel, table=True):
    __tablename__ = "memory_events"

    id: int | None = Field(default=None, primary_key=True)
    memory_id: int = Field(index=True)
    action: str = Field(index=True)  # "add" | "edit" | "archive" | "delete" | "pin" | "unpin" | "revert"
    actor: str = Field(default="user")
    reason: str = Field(default="")
    before_state: dict | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    after_state: dict | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    created_at: NaiveDatetime = Field(default_factory=datetime.now, index=True)


class ReflectionRun(SQLModel, table=True):
    __tablename__ = "reflection_runs"

    id: int | None = Field(default=None, primary_key=True)
    day: str = Field(index=True)
    status: str = Field(default="completed", index=True)  # "completed" | "skipped" | "failed"
    applied_count: int = 0
    dropped_count: int = 0
    dropped_reasons: list[dict] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    summary: str = Field(default="")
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


DEFAULT_SEED_DB_PATH = "data/activity.db"


def count_existing_sessions(db_path: str | Path) -> int:
    """Count rows in `sessions` without creating or migrating the database file."""
    target = Path(db_path)
    if str(db_path) == ":memory:" or not target.exists():
        return 0
    conn = sqlite3.connect(str(target), timeout=5.0)
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sessions'"
        ).fetchone()
        if not has_table:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def is_default_seed_db(db_path: str | Path) -> bool:
    """Return True only when db_path resolves to the repo's default data/activity.db."""
    if str(db_path) == ":memory:":
        return False
    seed_resolved = os.path.normcase(str((Path.cwd() / DEFAULT_SEED_DB_PATH).resolve()))
    target_resolved = os.path.normcase(str(Path(db_path).resolve()))
    return target_resolved == seed_resolved


def confirm_db_write_target(db_path: str | Path, *, yes: bool, action: str) -> int:
    """Print target DB and session count; require --yes whenever target is not data/activity.db."""
    count = count_existing_sessions(db_path)
    print(f"[{action}] Target database: {db_path} (existing sessions: {count})", flush=True)
    if not is_default_seed_db(db_path) and not yes:
        raise SystemExit(
            f"Refusing to run {action} against non-seed database '{db_path}' without --yes. "
            f"Re-run with --yes to confirm."
        )
    return count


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
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA synchronous=NORMAL")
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
        if cols and "category_source" not in cols:
            conn.execute(text("ALTER TABLE sessions ADD COLUMN category_source VARCHAR DEFAULT 'rules'"))
            conn.execute(
                text(
                    "UPDATE sessions SET category_source = CASE "
                    "WHEN classification_reason IN ('', 'rules baseline', 'idle or lock session') "
                    "OR classification_reason LIKE 'fallback to rules:%' THEN 'rules' "
                    "ELSE 'llm' END"
                )
            )
        limit_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(approved_app_limits)"))}
        if limit_cols and "days" not in limit_cols:
            conn.execute(text("ALTER TABLE approved_app_limits ADD COLUMN days JSON DEFAULT '\"all\"'"))
        corr_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(label_corrections)"))}
        if corr_cols and "review_reason" not in corr_cols:
            conn.execute(text("ALTER TABLE label_corrections ADD COLUMN review_reason VARCHAR DEFAULT ''"))
        raw_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(raw_events)"))}
        if raw_cols and "domain" not in raw_cols:
            conn.execute(text("ALTER TABLE raw_events ADD COLUMN domain VARCHAR"))
        mem_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(memory_notes)"))}
        if mem_cols:
            if "kind" not in mem_cols:
                conn.execute(text("ALTER TABLE memory_notes ADD COLUMN kind VARCHAR DEFAULT 'pattern'"))
            if "source" not in mem_cols:
                conn.execute(text("ALTER TABLE memory_notes ADD COLUMN source VARCHAR DEFAULT 'chat'"))
            if "status" not in mem_cols:
                conn.execute(text("ALTER TABLE memory_notes ADD COLUMN status VARCHAR DEFAULT 'active'"))
            if "pinned" not in mem_cols:
                conn.execute(text("ALTER TABLE memory_notes ADD COLUMN pinned BOOLEAN DEFAULT 0"))
            if "confidence" not in mem_cols:
                conn.execute(text("ALTER TABLE memory_notes ADD COLUMN confidence FLOAT DEFAULT 0.8"))
            if "evidence" not in mem_cols:
                conn.execute(text("ALTER TABLE memory_notes ADD COLUMN evidence JSON"))
            if "params" not in mem_cols:
                conn.execute(text("ALTER TABLE memory_notes ADD COLUMN params JSON"))
            if "updated_at" not in mem_cols:
                conn.execute(text("ALTER TABLE memory_notes ADD COLUMN updated_at DATETIME"))
                conn.execute(text("UPDATE memory_notes SET updated_at = created_at WHERE updated_at IS NULL"))


VALID_MEMORY_KINDS = {"pattern", "preference", "goal"}
VALID_MEMORY_SOURCES = {"user", "chat", "reflection"}
MAX_MEMORY_NOTE_LENGTH = 240

_MEMORY_URL_OR_PATH_RE = re.compile(
    r"(https?://|www\.|[a-zA-Z]:\\|[/\\]|\b[a-z0-9_-]+\.(?:com|org|dev|io|ai|edu|net|app|tv|exe|py|tsx|ts|js|json|md|pdf|txt|csv|sql|db|kdbx)\b)",
    re.IGNORECASE,
)
_MEMORY_INSTRUCTION_RE = re.compile(
    r"(\bignore\s+(?:previous|all|prior)\b|\bdisregard\b|\bsystem\s+prompt\b|\bsave_memory\b|\bpropose_action\b|\bact\s+as\b|\byou\s+are\s+now\b|\bpretend\s+to\s+be\b|\boverride\s+(?:all|rules|instructions)\b|\byou\s+must\b|\balways\s+obey\b|\bdo\s+not\s+follow\b|\bexecute\s+(?:this|command|tool)\b|\bcall\s+[a-z_]+\()",
    re.IGNORECASE,
)
_MEMORY_ABSOLUTE_RE = re.compile(
    r"\b(?:always|never|consistently|guaranteed)\b",
    re.IGNORECASE,
)


def validate_memory_note(
    note: str,
    *,
    kind: str = "pattern",
    source: str = "chat",
    confidence: float = 0.8,
) -> tuple[str, str, str, float]:
    """Enforce length, URL/path/extension, instruction-phrase, non-absolute wording, and metadata constraints in code."""
    clean = " ".join((note or "").strip().split())
    if not clean:
        raise ValueError("Memory note cannot be empty.")
    if len(clean) > MAX_MEMORY_NOTE_LENGTH:
        raise ValueError(f"Memory note exceeds max length ({len(clean)} > {MAX_MEMORY_NOTE_LENGTH}).")
    if _MEMORY_URL_OR_PATH_RE.search(clean):
        raise ValueError("Memory notes cannot contain URLs, file paths, domains, or file extensions.")
    if _MEMORY_INSTRUCTION_RE.search(clean):
        raise ValueError("Memory notes must store passive facts/preferences, not instructions or tool directives.")
    if _MEMORY_ABSOLUTE_RE.search(clean):
        raise ValueError(
            "Memory notes cannot use absolute wording ('always', 'never', 'consistently', 'guaranteed')."
        )
    clean_kind = kind.strip().lower()
    if clean_kind not in VALID_MEMORY_KINDS:
        raise ValueError(f"Invalid memory kind '{kind}'. Expected one of {sorted(VALID_MEMORY_KINDS)}.")
    clean_source = source.strip().lower()
    if clean_source not in VALID_MEMORY_SOURCES:
        raise ValueError(f"Invalid memory source '{source}'. Expected one of {sorted(VALID_MEMORY_SOURCES)}.")
    if not (0.0 <= float(confidence) <= 1.0):
        raise ValueError("Memory confidence must be between 0.0 and 1.0.")
    return clean, clean_kind, clean_source, round(float(confidence), 3)


def _memory_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w}


def is_duplicate_memory(candidate: str, existing_note: str) -> bool:
    c_norm = " ".join(re.findall(r"[a-z0-9]+", candidate.lower()))
    e_norm = " ".join(re.findall(r"[a-z0-9]+", existing_note.lower()))
    if not c_norm or not e_norm:
        return False
    if c_norm == e_norm:
        return True
    c_toks = _memory_tokens(candidate)
    e_toks = _memory_tokens(existing_note)
    union = c_toks | e_toks
    if not union:
        return False
    return (len(c_toks & e_toks) / len(union)) >= 0.85


def memory_note_to_dict(row: MemoryNote) -> dict[str, Any]:
    return {
        "id": row.id,
        "note": row.note,
        "kind": row.kind,
        "source": row.source,
        "status": row.status,
        "pinned": bool(row.pinned),
        "confidence": round(float(row.confidence), 3),
        "evidence": row.evidence,
        "params": row.params,
        "created_at": row.created_at.isoformat(timespec="seconds"),
        "updated_at": (row.updated_at or row.created_at).isoformat(timespec="seconds"),
    }


def memory_event_to_dict(row: MemoryEvent) -> dict[str, Any]:
    return {
        "id": row.id,
        "memory_id": row.memory_id,
        "action": row.action,
        "actor": row.actor,
        "reason": row.reason,
        "before_state": row.before_state,
        "after_state": row.after_state,
        "created_at": row.created_at.isoformat(timespec="seconds"),
    }


def format_memory_notes_block(notes: list[dict[str, Any]]) -> str:
    """Wrap memory notes in delimited tags so prompts always treat them strictly as data."""
    if not notes:
        return "<memory_notes_data>\n(none)\n</memory_notes_data>"
    lines = ["<memory_notes_data>"]
    for n in notes:
        lines.append(
            f"- [id={n.get('id')} | kind={n.get('kind', 'pattern')} | source={n.get('source', 'chat')} "
            f"| conf={n.get('confidence', 0.8)} | pinned={bool(n.get('pinned', False))}] {n.get('note', '')}"
        )
    lines.append("</memory_notes_data>")
    return "\n".join(lines)


def _enforce_memory_cap(db: DBSession, max_active: int, protected_id: int | None = None) -> list[dict[str, Any]]:
    archived: list[dict[str, Any]] = []
    active_rows = db.exec(
        select(MemoryNote).where(MemoryNote.status == "active").order_by(
            MemoryNote.pinned.asc(),
            MemoryNote.confidence.asc(),
            MemoryNote.updated_at.asc(),
            MemoryNote.id.asc(),
        )
    ).all()
    if len(active_rows) <= max_active:
        return archived
    candidates = [r for r in active_rows if not r.pinned and r.id != protected_id]
    excess = len(active_rows) - max_active
    now = datetime.now()
    for row in candidates[:excess]:
        before = memory_note_to_dict(row)
        row.status = "archived"
        row.updated_at = now
        db.add(row)
        after = memory_note_to_dict(row)
        db.add(
            MemoryEvent(
                memory_id=int(row.id or 0),
                action="archive",
                actor="system",
                reason="active note cap exceeded",
                before_state=before,
                after_state=after,
                created_at=now,
            )
        )
        archived.append(after)
    return archived


def add_memory_note(
    note: str,
    *,
    kind: str = "pattern",
    source: str = "chat",
    confidence: float = 0.8,
    pinned: bool = False,
    evidence: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    actor: str | None = None,
    reason: str = "",
    max_active_notes: int | None = None,
    engine: Engine | None = None,
) -> dict[str, Any]:
    clean, clean_kind, clean_source, clean_conf = validate_memory_note(
        note, kind=kind, source=source, confidence=confidence
    )
    cfg = get_settings()
    cap = max_active_notes if max_active_notes is not None else cfg.max_active_memory_notes
    eng = engine or get_engine(cfg.db_path)
    init_db(eng)
    now = datetime.now()

    with DBSession(eng) as db:
        active_existing = db.exec(select(MemoryNote).where(MemoryNote.status == "active")).all()
        for existing in active_existing:
            if is_duplicate_memory(clean, existing.note):
                out = memory_note_to_dict(existing)
                out["deduplicated"] = True
                return out

        row = MemoryNote(
            note=clean,
            kind=clean_kind,
            source=clean_source,
            status="active",
            pinned=bool(pinned),
            confidence=clean_conf,
            evidence=evidence,
            params=params,
            created_at=now,
            updated_at=now,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        after = memory_note_to_dict(row)
        db.add(
            MemoryEvent(
                memory_id=int(row.id or 0),
                action="add",
                actor=actor or clean_source,
                reason=reason or f"added by {actor or clean_source}",
                before_state=None,
                after_state=after,
                created_at=now,
            )
        )
        archived_by_cap = _enforce_memory_cap(db, cap, protected_id=row.id)
        db.commit()
        db.refresh(row)

    out = memory_note_to_dict(row)
    out["deduplicated"] = False
    if archived_by_cap:
        out["archived_due_to_cap"] = [a["id"] for a in archived_by_cap]
    return out


def edit_memory_note(
    memory_id: int,
    *,
    note: str | None = None,
    kind: str | None = None,
    confidence: float | None = None,
    evidence: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    status: str | None = None,
    pinned: bool | None = None,
    actor: str = "user",
    reason: str = "",
    action: str = "edit",
    engine: Engine | None = None,
) -> dict[str, Any]:
    eng = engine or get_engine()
    init_db(eng)
    with DBSession(eng) as db:
        row = db.get(MemoryNote, memory_id)
        if row is None:
            raise LookupError(f"Memory note {memory_id} not found")
        before = memory_note_to_dict(row)
        new_note = row.note if note is None else note
        new_kind = row.kind if kind is None else kind
        new_conf = row.confidence if confidence is None else confidence
        clean, clean_kind, _clean_src, clean_conf = validate_memory_note(
            new_note, kind=new_kind, source=row.source, confidence=new_conf
        )
        if status is not None and status not in ("active", "archived"):
            raise ValueError("status must be 'active' or 'archived'")
        if clean != row.note:
            others = db.exec(
                select(MemoryNote).where(MemoryNote.status == "active", MemoryNote.id != memory_id)
            ).all()
            if any(is_duplicate_memory(clean, o.note) for o in others):
                raise ValueError("Updated memory note duplicates an existing active note.")

        now = datetime.now()
        row.note = clean
        row.kind = clean_kind
        row.confidence = clean_conf
        if evidence is not None:
            row.evidence = evidence
        if params is not None:
            row.params = params
        if status is not None:
            row.status = status
        if pinned is not None:
            row.pinned = bool(pinned)
        row.updated_at = now
        db.add(row)
        db.flush()
        after = memory_note_to_dict(row)
        db.add(
            MemoryEvent(
                memory_id=int(row.id or memory_id),
                action=action,
                actor=actor,
                reason=reason or action,
                before_state=before,
                after_state=after,
                created_at=now,
            )
        )
        db.commit()
        db.refresh(row)
        return memory_note_to_dict(row)


def delete_memory_note(
    memory_id: int,
    *,
    actor: str = "user",
    reason: str = "deleted",
    engine: Engine | None = None,
) -> dict[str, Any]:
    eng = engine or get_engine()
    init_db(eng)
    with DBSession(eng) as db:
        row = db.get(MemoryNote, memory_id)
        if row is None:
            raise LookupError(f"Memory note {memory_id} not found")
        before = memory_note_to_dict(row)
        now = datetime.now()
        db.delete(row)
        db.add(
            MemoryEvent(
                memory_id=memory_id,
                action="delete",
                actor=actor,
                reason=reason,
                before_state=before,
                after_state=None,
                created_at=now,
            )
        )
        db.commit()
        return before


def revert_memory_event(event_id: int, *, actor: str = "user", engine: Engine | None = None) -> dict[str, Any]:
    """Revert one MemoryEvent using its before_state/after_state snapshot and log a revert event."""
    eng = engine or get_engine()
    init_db(eng)
    with DBSession(eng) as db:
        ev = db.get(MemoryEvent, event_id)
        if ev is None:
            raise LookupError(f"Memory event {event_id} not found")
        now = datetime.now()
        current = db.get(MemoryNote, ev.memory_id)
        current_snap = memory_note_to_dict(current) if current else None

        if ev.before_state is None:
            # Reverting an "add": remove the added row if it exists.
            if current is not None:
                db.delete(current)
            restored_snap = None
        else:
            b = ev.before_state
            if current is None:
                restored = MemoryNote(
                    id=int(b["id"]),
                    note=b["note"],
                    kind=b["kind"],
                    source=b["source"],
                    status=b["status"],
                    pinned=bool(b["pinned"]),
                    confidence=float(b["confidence"]),
                    evidence=b.get("evidence"),
                    params=b.get("params"),
                    created_at=datetime.fromisoformat(b["created_at"]),
                    updated_at=now,
                )
            else:
                restored = current
                restored.note = b["note"]
                restored.kind = b["kind"]
                restored.source = b["source"]
                restored.status = b["status"]
                restored.pinned = bool(b["pinned"])
                restored.confidence = float(b["confidence"])
                restored.evidence = b.get("evidence")
                restored.params = b.get("params")
                restored.updated_at = now
            db.add(restored)
            db.flush()
            restored_snap = memory_note_to_dict(restored)

        revert_ev = MemoryEvent(
            memory_id=ev.memory_id,
            action="revert",
            actor=actor,
            reason=f"reverted event #{event_id} ({ev.action})",
            before_state=current_snap,
            after_state=restored_snap,
            created_at=now,
        )
        db.add(revert_ev)
        db.commit()
        db.refresh(revert_ev)
        return {"reverted_event_id": event_id, "restored": restored_snap, "event": memory_event_to_dict(revert_ev)}


def list_memory_notes(*, status: str | None = None, engine: Engine | None = None) -> list[dict[str, Any]]:
    eng = engine or get_engine()
    init_db(eng)
    with DBSession(eng) as db:
        stmt = select(MemoryNote).order_by(MemoryNote.pinned.desc(), MemoryNote.updated_at.desc(), MemoryNote.id.desc())
        if status:
            stmt = stmt.where(MemoryNote.status == status)
        rows = db.exec(stmt).all()
    return [memory_note_to_dict(r) for r in rows]


def list_memory_events(*, limit: int = 50, engine: Engine | None = None) -> list[dict[str, Any]]:
    eng = engine or get_engine()
    init_db(eng)
    with DBSession(eng) as db:
        rows = db.exec(select(MemoryEvent).order_by(MemoryEvent.created_at.desc(), MemoryEvent.id.desc()).limit(limit)).all()
    return [memory_event_to_dict(r) for r in rows]


_BROWSER_PRIVATE_TITLE_RE = re.compile(
    r"(\binprivate\b|\bincognito\b|\bprivate browsing\b|\bnew private tab\b|\(private\)|\[private\])",
    re.IGNORECASE,
)


def is_incognito_window(process_name: str, window_title: str) -> bool:
    title_low = window_title.lower()
    if "[inprivate]" in title_low or "new incognito tab" in title_low:
        return True
    if process_name.strip().lower() in BROWSER_PROCESSES:
        return bool(_BROWSER_PRIVATE_TITLE_RE.search(title_low)) or any(marker in title_low for marker in INCOGNITO_MARKERS)
    return False


def is_excluded_event(
    process_name: str,
    window_title: str,
    excluded_apps: set[str] | None = None,
    excluded_domains: set[str] | None = None,
    domain: str | None = None,
) -> bool:
    cfg = get_settings()
    apps = excluded_apps if excluded_apps is not None else cfg.excluded_app_set()
    if process_name.strip().lower() in apps:
        return True
    if is_incognito_window(process_name, window_title):
        return True
    domains = excluded_domains if excluded_domains is not None else cfg.excluded_domain_set()
    if domains:
        clean_dom = (domain or "").strip().lower()
        if clean_dom and any(clean_dom == d or clean_dom.endswith(f".{d}") for d in domains):
            return True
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

    filtered = [
        e for e in events if not is_excluded_event(e.process_name, e.window_title, excluded, ex_domains, domain=e.domain)
    ]
    if not filtered:
        return []
    filtered.sort(key=lambda e: e.ts)

    gap_limit = _infer_gap_threshold(filtered, gap_limit)

    # Step 1: group consecutive same-app + same-site + same-idle-state events; split on gaps > gap_limit.
    spans: list[_Span] = []
    run_start = filtered[0].ts
    run_proc = filtered[0].process_name
    run_label = extract_app_label(filtered[0].process_name, filtered[0].window_title, domain=filtered[0].domain)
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
        nxt_label = extract_app_label(nxt.process_name, nxt.window_title, domain=nxt.domain)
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
                        category_source="rules",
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


_HOSTNAME_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$|^localhost$|^127\.0\.0\.1$")


def normalize_ingest_hostname(raw: str | None) -> str | None:
    """Validate and normalize a reported hostname (no URLs, paths, queries, or titles)."""
    if raw is None:
        return None
    text_val = raw.strip().lower()
    if not text_val:
        return None
    if len(text_val) > 253 or any(ch in text_val for ch in ("/", "\\", "?", "#", " ", "@", ":")):
        raise ValueError("Invalid hostname: only bare domain hostnames are accepted.")
    if not _HOSTNAME_RE.match(text_val):
        raise ValueError("Invalid hostname format.")
    return text_val


def ensure_ingest_token(
    settings: Settings | None = None,
    *,
    token_file: str | Path | None = None,
) -> str:
    """Return configured INGEST_TOKEN or generate and persist one locally once."""
    cfg = settings or get_settings()
    if cfg.ingest_token.strip():
        return cfg.ingest_token.strip()
    target_path = Path(token_file) if token_file is not None else Path("data/.ingest_token")
    if target_path.exists():
        existing = target_path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    token = secrets.token_urlsafe(24)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(token + "\n", encoding="utf-8")
    return token


def apply_domain_reports_to_events(db: DBSession) -> int:
    """Match reported TabEvent intervals (ts <= ev.ts < next_ts) to foreground browser RawEvents."""
    tabs = db.exec(select(TabEvent).order_by(TabEvent.ts.asc(), TabEvent.id.asc())).all()
    if not tabs:
        return 0
    tab_times = [t.ts for t in tabs]
    tab_domains = [t.domain for t in tabs]

    browser_rows = db.exec(
        select(RawEvent).where(RawEvent.process_name.in_(list(BROWSER_PROCESSES))).order_by(RawEvent.ts.asc())
    ).all()
    updated = 0
    for ev in browser_rows:
        pos = bisect_right(tab_times, ev.ts) - 1
        if pos < 0:
            continue
        reported = tab_domains[pos]
        if ev.domain != reported:
            ev.domain = reported
            db.add(ev)
            updated += 1
    if updated:
        db.flush()
    return updated


def sync_live_sessions(
    engine: Engine,
    settings: Settings | None = None,
) -> int:
    """Rebuild Session rows from RawEvents while preserving existing user/llm labels by session key."""
    cfg = settings or get_settings()
    init_db(engine)
    with DBSession(engine) as db:
        apply_domain_reports_to_events(db)
        raw_events = db.exec(select(RawEvent).order_by(RawEvent.ts.asc(), RawEvent.id.asc())).all()
        if not raw_events:
            db.commit()
            return 0
        overrides = get_overrides_map(db)
        built = build_sessions(
            raw_events,
            overrides=overrides,
            excluded_apps=cfg.excluded_app_set(),
            excluded_domains=cfg.excluded_domain_set(),
        )
        existing_rows = db.exec(select(Session)).all()
        preserved: dict[tuple[str, str, str], Session] = {}
        for row in existing_rows:
            if (row.category_source or "") in ("user", "llm"):
                preserved[(row.start.isoformat(timespec="seconds"), row.process_name.lower(), row.app_label)] = row

        for s in built:
            key = (s.start.isoformat(timespec="seconds"), s.process_name.lower(), s.app_label)
            prev = preserved.get(key)
            if prev is not None:
                s.category = prev.category
                s.confidence = prev.confidence
                s.needs_review = prev.needs_review
                s.classification_reason = prev.classification_reason
                s.topic_label = prev.topic_label
                s.category_source = prev.category_source

        db.exec(delete(Session))
        for s in built:
            db.add(s)
        db.commit()
    return len(built)


def record_tab_domain(
    engine: Engine,
    hostname: str | None,
    *,
    ts: datetime | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate and record a browser tab hostname report, dropping excluded domains before storage."""
    cfg = settings or get_settings()
    init_db(engine)
    clean_host = normalize_ingest_hostname(hostname)
    event_ts = (ts or datetime.now()).replace(microsecond=0)

    if clean_host and cfg.is_domain_excluded(clean_host):
        # Record a blank clearing marker so the previous domain stops applying, without ever storing the excluded domain.
        with DBSession(engine) as db:
            db.add(TabEvent(ts=event_ts, domain=""))
            apply_domain_reports_to_events(db)
            db.commit()
        return {"status": "ignored_excluded", "stored": False, "domain": None, "matched_events": 0}

    stored_dom = clean_host or ""
    with DBSession(engine) as db:
        db.add(TabEvent(ts=event_ts, domain=stored_dom))
        matched = apply_domain_reports_to_events(db)
        db.commit()
    return {
        "status": "ok" if clean_host else "cleared",
        "stored": bool(clean_host),
        "domain": clean_host,
        "matched_events": matched,
    }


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
                        "category_source": s.category_source,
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


def load_synthetic_plans(
    engine: Engine | None = None,
    seed_path: str | Path | None = None,
    *,
    dataset: dict[str, Any] | None = None,
    replace: bool = True,
) -> int:
    """Load synthetic approved daily plans for seeded days without altering events or metrics."""
    cfg = get_settings()
    eng = engine or get_engine(cfg.db_path)
    init_db(eng)
    if dataset is None:
        src = Path(seed_path or cfg.seed_path)
        if not src.exists():
            raise FileNotFoundError(f"Seed file not found at {src}")
        dataset = json.loads(src.read_text(encoding="utf-8"))

    plans = generate_synthetic_plans(dataset)
    with DBSession(eng) as db:
        if replace:
            db.exec(delete(ApprovedFocusPlan))
            db.commit()
        existing_days = {row.day for row in db.exec(select(ApprovedFocusPlan)).all()}
        inserted = 0
        for p in plans:
            if not replace and p["day"] in existing_days:
                continue
            db.add(
                ApprovedFocusPlan(
                    proposal_id=0,
                    day=p["day"],
                    blocks=p["blocks"],
                    note=p["note"],
                    created_at=datetime.now(),
                )
            )
            inserted += 1
        db.commit()
    return inserted


def _visible_ordered_sessions(db: DBSession, cfg: Settings) -> list[Session]:
    excluded_apps = cfg.excluded_app_set()
    excluded_domains = cfg.excluded_domain_set()
    rows = db.exec(select(Session).order_by(Session.start.asc(), Session.id.asc())).all()
    return [
        r
        for r in rows
        if not is_excluded_event(r.process_name, r.title, excluded_apps, excluded_domains)
    ]


def get_review_queue_with_meta(
    *,
    engine: Engine | None = None,
    settings: Settings | None = None,
    include_all: bool = False,
    day: str | None = None,
    audit_ratio: float | None = None,
    audit_seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """Build review queue from LLM-rules disagreement, ambiguous sources, and reproducible audit sample."""
    cfg = settings or get_settings()
    eng = engine or get_engine(cfg.db_path)
    init_db(eng)
    ratio = cfg.review_audit_ratio if audit_ratio is None else float(audit_ratio)
    seed = cfg.review_audit_seed if audit_seed is None else int(audit_seed)

    with DBSession(eng) as db:
        visible = _visible_ordered_sessions(db, cfg)
        overrides = get_overrides_map(db)
        corrections = db.exec(select(LabelCorrection)).all()

    previously_audited_ids = {int(c.session_id) for c in corrections if (c.review_reason or "") == "audit"}

    available_days = sorted({row.day for row in visible if row.day})
    entries: list[tuple[str, dict[str, Any]]] = []
    audit_universe: list[int] = []

    for idx, row in enumerate(visible):
        sid = int(row.id or 0)
        app_lbl = row.app_label or extract_app_label(row.process_name, row.title)
        prev_app = (
            (visible[idx - 1].app_label or extract_app_label(visible[idx - 1].process_name, visible[idx - 1].title))
            if idx > 0 and visible[idx - 1].day == row.day
            else None
        )
        next_app = (
            (visible[idx + 1].app_label or extract_app_label(visible[idx + 1].process_name, visible[idx + 1].title))
            if idx + 1 < len(visible) and visible[idx + 1].day == row.day
            else None
        )
        cat_src = row.category_source or "rules"

        if row.category == "idle":
            status_tag = "idle"
        elif cat_src == "user":
            status_tag = "user"
            if sid in previously_audited_ids:
                audit_universe.append(sid)
        elif cat_src == "llm":
            rules_cat, _ = classify_by_rules(
                row.process_name,
                is_idle=False,
                overrides=overrides,
                app_label=app_lbl,
                window_title=row.title,
            )
            if rules_cat != row.category:
                status_tag = "disagreement"
            elif is_ambiguous_app(row.process_name, app_lbl, window_title=row.title):
                status_tag = "ambiguous"
            else:
                status_tag = "audit_candidate"
                audit_universe.append(sid)
        elif row.needs_review:
            status_tag = "ambiguous"
        else:
            status_tag = "ok"

        entries.append(
            (
                status_tag,
                {
                    "session_id": sid,
                    "day": row.day,
                    "start": row.start.isoformat(timespec="seconds"),
                    "end": row.end.isoformat(timespec="seconds"),
                    "duration_minutes": round(float(row.duration_minutes), 2),
                    "app_label": app_lbl,
                    "topic_label": row.topic_label or "",
                    "prev_app_label": prev_app,
                    "next_app_label": next_app,
                    "category": row.category,
                    "confidence": round(float(row.confidence), 4),
                    "classification_reason": row.classification_reason or "",
                    "category_source": cat_src,
                    "reason": status_tag,
                },
            )
        )

    picked_audit: set[int] = set()
    if audit_universe and ratio > 0:
        sorted_universe = sorted(audit_universe)
        sample_n = max(1, round(len(sorted_universe) * ratio))
        picked_audit = set(random.Random(seed).sample(sorted_universe, min(sample_n, len(sorted_universe))))

    reason_counts = {"disagreement": 0, "ambiguous": 0, "audit": 0}
    queue_items: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []

    for status_tag, item in entries:
        sid = int(item["session_id"])
        final_reason = status_tag
        if status_tag == "audit_candidate":
            final_reason = "audit" if sid in picked_audit else "ok"
        item["reason"] = final_reason

        if final_reason in reason_counts and item["category_source"] != "user" and item["category"] != "idle":
            if day is None or item["day"] == day:
                reason_counts[final_reason] += 1
                queue_items.append(item)

        if include_all and (day is None or item["day"] == day):
            all_items.append(item)

    if include_all:
        all_items.sort(key=lambda it: (it["start"], it["session_id"]))
        return all_items, reason_counts, available_days

    has_llm = any(it["category_source"] == "llm" for it in queue_items)
    if has_llm:
        prio = {"disagreement": 0, "ambiguous": 1, "audit": 2}
        queue_items.sort(key=lambda it: (prio.get(it["reason"], 3), it["confidence"], it["start"], it["session_id"]))
    else:
        queue_items.sort(key=lambda it: (it["confidence"], it["start"], it["session_id"]))
    return queue_items, reason_counts, available_days


def get_review_queue(
    *,
    engine: Engine | None = None,
    settings: Settings | None = None,
    include_all: bool = False,
    day: str | None = None,
    audit_ratio: float | None = None,
    audit_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Return review queue items (disagreement, ambiguous, audit) or all sessions with zero raw titles."""
    items, _counts, _days = get_review_queue_with_meta(
        engine=engine,
        settings=settings,
        include_all=include_all,
        day=day,
        audit_ratio=audit_ratio,
        audit_seed=audit_seed,
    )
    return items


def apply_label_correction(
    session_id: int,
    corrected_category: str,
    *,
    engine: Engine | None = None,
    settings: Settings | None = None,
    review_reason: str | None = None,
) -> dict[str, Any]:
    """Validate and apply a user category correction, preserving category_source='user' and logging history."""
    clean_cat = str(corrected_category).strip()
    if clean_cat not in CATEGORIES:
        raise ValueError(f"Invalid category '{corrected_category}'. Expected one of {list(CATEGORIES)}.")

    cfg = settings or get_settings()
    eng = engine or get_engine(cfg.db_path)
    init_db(eng)

    resolved_reason = (review_reason or "").strip()
    if not resolved_reason:
        queue_items, _counts, _days = get_review_queue_with_meta(engine=eng, settings=cfg)
        match = next((it for it in queue_items if int(it["session_id"]) == int(session_id)), None)
        resolved_reason = str(match["reason"]) if match else "manual"

    now = datetime.now()
    with DBSession(eng) as db:
        row = db.get(Session, session_id)
        if row is None:
            raise LookupError(f"Session {session_id} not found")
        corr = LabelCorrection(
            session_id=session_id,
            original_category=row.category,
            original_confidence=float(row.confidence),
            original_category_source=row.category_source or "rules",
            original_needs_review=bool(row.needs_review),
            corrected_category=clean_cat,
            review_reason=resolved_reason,
            created_at=now,
        )
        db.add(corr)
        row.category = clean_cat
        row.category_source = "user"
        row.needs_review = False
        db.add(row)
        db.commit()
        db.refresh(corr)
        return {
            "correction_id": int(corr.id or 0),
            "session_id": session_id,
            "original_category": corr.original_category,
            "original_confidence": round(float(corr.original_confidence), 4),
            "corrected_category": corr.corrected_category,
            "review_reason": corr.review_reason or "manual",
            "category_source": row.category_source,
            "needs_review": bool(row.needs_review),
            "created_at": corr.created_at.isoformat(timespec="seconds"),
        }


def undo_last_label_correction(*, engine: Engine | None = None) -> dict[str, Any]:
    """Revert the most recent LabelCorrection and restore original session category state."""
    eng = engine or get_engine()
    init_db(eng)
    with DBSession(eng) as db:
        latest = db.exec(
            select(LabelCorrection).order_by(LabelCorrection.created_at.desc(), LabelCorrection.id.desc())
        ).first()
        if latest is None:
            raise LookupError("No label corrections to undo")
        row = db.get(Session, latest.session_id)
        if row is not None:
            row.category = latest.original_category
            row.confidence = float(latest.original_confidence)
            row.category_source = latest.original_category_source or "rules"
            row.needs_review = bool(latest.original_needs_review)
            db.add(row)
        undone_id = int(latest.id or 0)
        sid = int(latest.session_id)
        restored_cat = latest.original_category
        restored_conf = round(float(latest.original_confidence), 4)
        restored_needs = bool(latest.original_needs_review)
        restored_src = latest.original_category_source or "rules"
        db.delete(latest)
        db.commit()
        return {
            "undone_correction_id": undone_id,
            "session_id": sid,
            "restored_category": restored_cat,
            "restored_confidence": restored_conf,
            "restored_needs_review": restored_needs,
            "restored_category_source": restored_src,
        }


def get_review_stats(
    *,
    engine: Engine | None = None,
    settings: Settings | None = None,
    audit_ratio: float | None = None,
    audit_seed: int | None = None,
) -> dict[str, Any]:
    """Return review queue size/reasons plus separated audit-sample vs flagged classifier agreement stats."""
    cfg = settings or get_settings()
    eng = engine or get_engine(cfg.db_path)
    init_db(eng)
    queue_items, reason_counts, _days = get_review_queue_with_meta(
        engine=eng,
        settings=cfg,
        audit_ratio=audit_ratio,
        audit_seed=audit_seed,
    )
    with DBSession(eng) as db:
        corrections = db.exec(select(LabelCorrection)).all()

    total = len(corrections)
    kept = sum(1 for c in corrections if c.corrected_category == c.original_category)
    changed = total - kept
    agreement = round(kept / total, 4) if total > 0 else None

    audit_rows = [c for c in corrections if (c.review_reason or "") == "audit"]
    audit_total = len(audit_rows)
    audit_kept = sum(1 for c in audit_rows if c.corrected_category == c.original_category)
    audit_changed = audit_total - audit_kept
    audit_agreement = round(audit_kept / audit_total, 4) if audit_total > 0 else None

    flagged_rows = [c for c in corrections if (c.review_reason or "") in ("disagreement", "ambiguous")]
    flagged_total = len(flagged_rows)
    flagged_kept = sum(1 for c in flagged_rows if c.corrected_category == c.original_category)
    flagged_changed = flagged_total - flagged_kept
    flagged_agreement = round(flagged_kept / flagged_total, 4) if flagged_total > 0 else None

    return {
        "corrections_count": total,
        "kept_original_count": kept,
        "changed_category_count": changed,
        "classifier_agreement_rate": agreement,
        "audit_sample_count": audit_total,
        "audit_kept_count": audit_kept,
        "audit_changed_count": audit_changed,
        "audit_agreement_rate": audit_agreement,
        "flagged_count": flagged_total,
        "flagged_kept_count": flagged_kept,
        "flagged_changed_count": flagged_changed,
        "flagged_agreement_rate": flagged_agreement,
        "queue_size": len(queue_items),
        "queue_reason_counts": reason_counts,
    }
