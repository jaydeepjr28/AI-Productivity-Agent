from __future__ import annotations

from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
import hmac
import json
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine
from sqlmodel import Session as DBSession
from sqlmodel import func, select

from backend.agent import (
    AppLimitDetails,
    FocusPlanDetails,
    build_agent_graph,
    create_sqlite_checkpointer,
    get_thread_history,
    stream_agent_events,
)
from backend.classify import (
    DEFAULT_EVAL_RESULTS_DIR,
    Category,
    build_user_labeled_examples,
    sanitize_classifier_report,
)
from backend.db import (
    ApprovedAppLimit,
    ApprovedFocusPlan,
    Goal,
    MemoryNote,
    Proposal,
    Session,
    add_memory_note,
    apply_label_correction,
    delete_memory_note,
    edit_memory_note,
    ensure_ingest_token,
    get_engine,
    get_review_queue_with_meta,
    get_review_stats,
    get_settings,
    init_db,
    list_memory_events,
    list_memory_notes,
    record_tab_domain,
    revert_memory_event,
    sync_live_sessions,
    undo_last_label_correction,
)
from backend.reflect import (
    compute_patterns,
    compute_plan_adherence,
    get_latest_data_day,
    get_plans,
    list_reflection_runs,
    plan_day,
    run_nightly_reflection,
    start_reflection_scheduler,
    stop_reflection_scheduler,
)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    db_ready: bool
    session_count: int
    goal_count: int
    min_day: str | None = None
    max_day: str | None = None


class UsageBucket(BaseModel):
    key: str
    minutes: float
    session_count: int
    category: str | None = None


class UsageResponse(BaseModel):
    start: str
    end: str
    group_by: Literal["category", "app", "tab", "day"]
    unit: Literal["minutes"] = "minutes"
    total_minutes: float
    active_minutes: float
    idle_minutes: float
    items: list[UsageBucket]


class SessionPublic(BaseModel):
    """Public timeline item; raw window titles stay local and are never exposed."""

    id: int
    day: str
    start: datetime
    end: datetime
    duration_minutes: float
    process_name: str
    app_label: str
    category: str
    confidence: float


class SessionsResponse(BaseModel):
    day: str
    unit: Literal["minutes"] = "minutes"
    total_active_minutes: float
    total_idle_minutes: float
    sessions: list[SessionPublic]


class GoalProgress(BaseModel):
    id: str
    name: str
    categories: list[str]
    operator: str
    target_minutes: int
    actual_minutes: float
    progress_pct: float
    met: bool
    description: str


class GoalsProgressResponse(BaseModel):
    day: str
    unit: Literal["minutes"] = "minutes"
    goals: list[GoalProgress]


class ProposalPublic(BaseModel):
    id: int
    kind: str
    details: dict[str, Any]
    status: str
    created_at: datetime
    decided_at: datetime | None = None


class ProposalsResponse(BaseModel):
    proposals: list[ProposalPublic]


class ProposalDecisionResponse(BaseModel):
    proposal: ProposalPublic
    applied_id: int | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    thread_id: str | None = None


class ChatSSEEventDoc(BaseModel):
    event: Literal["token", "tool_call", "tool_result", "memory_used", "proposal", "done", "error"]
    data: dict[str, Any]


class ThreadToolSummary(BaseModel):
    id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    status: str = "done"


class ThreadMessagePublic(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    tools: list[ThreadToolSummary] = Field(default_factory=list)
    memory_used: list[dict[str, Any]] = Field(default_factory=list)
    proposals: list[dict[str, Any]] = Field(default_factory=list)


class ThreadMessagesResponse(BaseModel):
    thread_id: str
    messages: list[ThreadMessagePublic]


class PlanBlockPublic(BaseModel):
    start: str
    end: str
    category: str
    label: str = ""


class ApprovedPlanPublic(BaseModel):
    id: int
    proposal_id: int
    day: str
    blocks: list[PlanBlockPublic]
    note: str = ""
    created_at: str


class PlansResponse(BaseModel):
    day: str
    plan: ApprovedPlanPublic | None = None
    plans: list[ApprovedPlanPublic] = Field(default_factory=list)


class CategoryMinutesPublic(BaseModel):
    category: str
    minutes: float


class BlockAdherencePublic(BaseModel):
    index: int
    start: str
    end: str
    category: str
    label: str = ""
    planned_minutes: float
    matched_minutes: float
    completion_pct: float
    instead: list[CategoryMinutesPublic] = Field(default_factory=list)


class PlanAdherenceResponse(BaseModel):
    day: str
    has_plan: bool
    unit: Literal["minutes"] = "minutes"
    plan: ApprovedPlanPublic | None = None
    total_planned_minutes: float
    total_matched_minutes: float
    overall_completion_pct: float
    blocks: list[BlockAdherencePublic] = Field(default_factory=list)
    gap_categories: list[CategoryMinutesPublic] = Field(default_factory=list)
    day_category_totals: dict[str, float] = Field(default_factory=dict)


class PatternsResponse(BaseModel):
    start: str
    end: str
    days_count: int
    active_days: int
    metrics: dict[str, dict[str, Any]]
    morning_vs_afternoon: dict[str, Any]
    focus_before_switch: dict[str, Any]
    switch_rate: dict[str, Any]
    best_and_worst_hours_by_category: dict[str, dict[str, Any]]


class MemoryNotePublic(BaseModel):
    id: int
    note: str
    kind: str
    source: str
    status: str
    pinned: bool
    confidence: float
    evidence: dict[str, Any] | None = None
    params: dict[str, Any] | None = None
    created_at: str
    updated_at: str
    deduplicated: bool | None = None
    archived_due_to_cap: list[int] | None = None


class MemoryListResponse(BaseModel):
    notes: list[MemoryNotePublic]


class MemoryCreateRequest(BaseModel):
    note: str = Field(min_length=1)
    kind: Literal["pattern", "preference", "goal"] = "preference"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    pinned: bool = False
    evidence: dict[str, Any] | None = None
    params: dict[str, Any] | None = None


class MemoryUpdateRequest(BaseModel):
    note: str | None = None
    kind: Literal["pattern", "preference", "goal"] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    pinned: bool | None = None
    status: Literal["active", "archived"] | None = None
    params: dict[str, Any] | None = None


class MemoryPinRequest(BaseModel):
    pinned: bool


class MemoryEventPublic(BaseModel):
    id: int
    memory_id: int
    action: str
    actor: str
    reason: str
    before_state: dict[str, Any] | None = None
    after_state: dict[str, Any] | None = None
    created_at: str


class MemoryEventsResponse(BaseModel):
    events: list[MemoryEventPublic]


class MemoryRevertResponse(BaseModel):
    reverted_event_id: int
    restored: MemoryNotePublic | None = None
    event: MemoryEventPublic


class ReflectionRunResult(BaseModel):
    run_id: int | None = None
    day: str
    status: str
    already_ran: bool = False
    applied_count: int = 0
    dropped_count: int = 0
    applied_changes: list[dict[str, Any]] = Field(default_factory=list)
    dropped_changes: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""


class ReflectionRunSummaryPublic(BaseModel):
    id: int
    day: str
    status: str
    applied_count: int
    dropped_count: int
    dropped_reasons: list[str] = Field(default_factory=list)
    summary: str = ""
    created_at: str


class ReflectionRunsResponse(BaseModel):
    runs: list[ReflectionRunSummaryPublic]


class PlanDayResponse(BaseModel):
    proposal: ProposalPublic
    cited_memory: list[MemoryNotePublic] = Field(default_factory=list)
    afternoon_block_cap_minutes: int
    patterns_range: str


class ReviewQueueItem(BaseModel):
    session_id: int
    day: str
    start: str
    end: str
    duration_minutes: float
    app_label: str
    topic_label: str
    prev_app_label: str | None = None
    next_app_label: str | None = None
    category: str
    confidence: float
    classification_reason: str
    category_source: str
    reason: str = "disagreement"


class ReviewQueueResponse(BaseModel):
    total: int
    mode: str = "queue"
    reason_counts: dict[str, int] = Field(default_factory=dict)
    available_days: list[str] = Field(default_factory=list)
    items: list[ReviewQueueItem]


class ReviewCorrectionRequest(BaseModel):
    corrected_category: Category


class ReviewCorrectionResponse(BaseModel):
    correction_id: int
    session_id: int
    original_category: str
    original_confidence: float
    corrected_category: str
    review_reason: str = "manual"
    category_source: str
    needs_review: bool
    created_at: str


class ReviewUndoResponse(BaseModel):
    undone_correction_id: int
    session_id: int
    restored_category: str
    restored_confidence: float
    restored_needs_review: bool
    restored_category_source: str


class ReviewStatsResponse(BaseModel):
    corrections_count: int
    kept_original_count: int
    changed_category_count: int
    classifier_agreement_rate: float | None = None
    audit_sample_count: int = 0
    audit_kept_count: int = 0
    audit_changed_count: int = 0
    audit_agreement_rate: float | None = None
    flagged_count: int = 0
    flagged_kept_count: int = 0
    flagged_changed_count: int = 0
    flagged_agreement_rate: float | None = None
    queue_size: int
    queue_reason_counts: dict[str, int] = Field(default_factory=dict)


class ClassifierEvalRun(BaseModel):
    filename: str
    mode: str | None = None
    model: str | None = None
    timestamp: str | None = None
    llm_available: bool | None = None
    llm_status: str | None = None
    split: dict[str, int] | None = None
    dev: dict[str, Any] | None = None
    held_out: dict[str, Any] | None = None


class ClassifierEvalEndpointResponse(BaseModel):
    available: bool
    rerun_command: str = "uv run python -m backend.classify --eval"
    user_rerun_command: str = "uv run python -m backend.classify --eval-user"
    sessions_rerun_command: str = "uv run python -m backend.classify --eval-sessions"
    mode: str | None = None
    model: str | None = None
    timestamp: str | None = None
    llm_available: bool | None = None
    llm_status: str | None = None
    split: dict[str, int] | None = None
    same_domain_ambiguous_domains: list[str] = Field(default_factory=list)
    dev: dict[str, Any] | None = None
    held_out: dict[str, Any] | None = None
    runs: list[ClassifierEvalRun] = Field(default_factory=list)
    user_eval: dict[str, Any] | None = None
    user_labeled_count: int = 0
    sessions_eval: dict[str, Any] | None = None


class AgentEvalQuestionResult(BaseModel):
    id: str
    kind: str
    question: str
    expected_tools: str
    actual_tools: list[str] = Field(default_factory=list)
    headline_actual: str
    headline_ground_truth: str
    passed: bool


class AgentEvalEndpointResponse(BaseModel):
    available: bool
    rerun_command: str = '$env:RUN_LIVE_AGENT_EVALS="true"; uv run pytest -v -k test_eval_agent_numeric_consistency'
    mode: str | None = None
    model: str | None = None
    timestamp: str | None = None
    total_count: int = 0
    passed_count: int = 0
    all_passed: bool = False
    questions: list[AgentEvalQuestionResult] = Field(default_factory=list)


class ReflectionEvalEndpointResponse(BaseModel):
    available: bool
    rerun_command: str = '$env:RUN_LIVE_AGENT_EVALS="true"; uv run pytest -v -k test_eval_reflection_live'
    mode: str | None = None
    model: str | None = None
    timestamp: str | None = None
    day: str | None = None
    status: str | None = None
    passed: bool = False
    applied_count: int = 0
    dropped_count: int = 0
    morning_focus_minutes: float | None = None
    afternoon_focus_minutes: float | None = None
    note: str | None = None
    confidence: float | None = None
    params: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    summary: str = ""


class TabIngestRequest(BaseModel):
    hostname: str | None = None
    ts: datetime | None = None


class TabIngestResponse(BaseModel):
    status: str
    stored: bool
    domain: str | None = None
    matched_events: int = 0


def _strip_raw_titles(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_strip_raw_titles(item) for item in obj]
    if isinstance(obj, dict):
        return {
            k: _strip_raw_titles(v)
            for k, v in obj.items()
            if k not in ("window_title", "title")
        }
    return obj


_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "test", "testserver"}


def _extract_host_name(host_header: str) -> str:
    raw = (host_header or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    return raw.split(":", 1)[0]


def _is_allowed_local_origin(value: str) -> bool:
    raw = (value or "").strip()
    if not raw or raw.lower() == "null":
        return False
    parsed = urlparse(raw)
    return parsed.scheme == "http" and (parsed.hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}


def create_app(
    db_path: str | Path | None = None,
    engine: Engine | None = None,
    *,
    agent_model: Any | None = None,
    reflection_model: Any | None = None,
    chroma_client: Any | None = None,
    chroma_path: str | Path | None = None,
    checkpoint_db_path: str | Path | None = None,
    checkpointer: Any | None = None,
    enable_scheduler: bool | None = None,
    eval_results_dir: str | Path | None = None,
    today: str | None = None,
    ingest_token: str | None = None,
) -> FastAPI:
    cfg = get_settings()
    eng = engine or get_engine(db_path)
    is_isolated_test = db_path is not None or engine is not None
    if ingest_token is not None:
        resolved_ingest_token = ingest_token
    elif cfg.ingest_token.strip():
        resolved_ingest_token = cfg.ingest_token.strip()
    elif is_isolated_test:
        if db_path is not None and str(db_path) != ":memory:":
            resolved_ingest_token = ensure_ingest_token(cfg, token_file=Path(db_path).parent / ".ingest_token")
        else:
            resolved_ingest_token = secrets.token_urlsafe(24)
    else:
        resolved_ingest_token = ensure_ingest_token(cfg, token_file=Path("data/.ingest_token"))
    resolved_eval_dir: Path | None = (
        Path(eval_results_dir)
        if eval_results_dir is not None
        else (
            (Path(db_path).parent / "eval_results")
            if (is_isolated_test and db_path is not None and str(db_path) != ":memory:")
            else (None if is_isolated_test else DEFAULT_EVAL_RESULTS_DIR)
        )
    )
    cp_path: str | Path | None = (
        checkpoint_db_path
        if checkpoint_db_path is not None
        else (None if is_isolated_test else cfg.effective_checkpoint_db_path())
    )
    scheduler_enabled = (
        enable_scheduler
        if enable_scheduler is not None
        else (False if is_isolated_test else cfg.enable_scheduler)
    )

    active_checkpointer: Any | None = checkpointer
    cp_conn: sqlite3.Connection | None = None
    scheduler: Any | None = None
    cached_graph: Any | None = None

    def _ensure_checkpointer() -> Any:
        nonlocal active_checkpointer, cp_conn
        if active_checkpointer is None:
            if cp_path is not None and str(cp_path) != ":memory:":
                active_checkpointer, cp_conn = create_sqlite_checkpointer(cp_path)
            else:
                active_checkpointer = InMemorySaver()
        return active_checkpointer

    def _ensure_graph() -> Any:
        nonlocal cached_graph
        if cached_graph is None:
            cached_graph = build_agent_graph(
                engine=eng,
                chroma_client=chroma_client,
                chroma_path=chroma_path,
                model=agent_model,
                settings=cfg,
                checkpointer=_ensure_checkpointer(),
                today=today,
            )
        return cached_graph

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal scheduler
        init_db(eng)
        _ensure_checkpointer()
        if scheduler_enabled:
            scheduler = start_reflection_scheduler(eng, cfg)
        try:
            yield
        finally:
            if scheduler is not None:
                stop_reflection_scheduler()
                scheduler = None
            if cp_conn is not None:
                cp_conn.close()

    application = FastAPI(
        title="AI Productivity Agent API",
        version="0.5.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def _enforce_local_origin(request: Request, call_next):
        if request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"} and request.url.path != "/ingest/tab":
            host_name = _extract_host_name(request.headers.get("host", ""))
            if host_name not in _ALLOWED_LOCAL_HOSTS:
                return JSONResponse(status_code=403, content={"detail": "Forbidden Host for state-changing request."})

            origin = request.headers.get("origin")
            if origin is not None:
                if not _is_allowed_local_origin(origin):
                    return JSONResponse(status_code=403, content={"detail": "Forbidden Origin for state-changing request."})
            else:
                # Deliberate missing-Origin policy: local CLI/test clients omit Origin, so allow them only
                # when Host is local and neither Sec-Fetch-Site nor Referer indicates a cross-site origin.
                sec_fetch = (request.headers.get("sec-fetch-site") or "").strip().lower()
                referer = request.headers.get("referer")
                if sec_fetch == "cross-site" or (referer is not None and not _is_allowed_local_origin(referer)):
                    return JSONResponse(status_code=403, content={"detail": "Cross-site state-changing request rejected."})
        return await call_next(request)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_origin_regex=r"^chrome-extension://.*|^http://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_db():
        with DBSession(eng) as db:
            yield db

    def _to_proposal_public(row: Proposal) -> ProposalPublic:
        return ProposalPublic(
            id=row.id or 0,
            kind=row.kind,
            details=row.details,
            status=row.status,
            created_at=row.created_at,
            decided_at=row.decided_at,
        )

    @application.get("/health", response_model=HealthResponse)
    def health(db: DBSession = Depends(get_db)) -> HealthResponse:
        session_count = db.exec(select(func.count()).select_from(Session)).one()
        goal_count = db.exec(select(func.count()).select_from(Goal)).one()
        min_day, max_day = db.exec(select(func.min(Session.day), func.max(Session.day))).one()
        return HealthResponse(
            status="ok",
            db_ready=True,
            session_count=int(session_count),
            goal_count=int(goal_count),
            min_day=min_day,
            max_day=max_day,
        )

    @application.get("/usage", response_model=UsageResponse)
    def get_usage(
        start: date | None = Query(default=None),
        end: date | None = Query(default=None),
        group_by: Literal["category", "app", "tab", "day"] = Query(default="category"),
        db: DBSession = Depends(get_db),
    ) -> UsageResponse:
        start_d = start or end or date.today()
        end_d = end or start_d
        if end_d < start_d:
            raise HTTPException(status_code=400, detail="end date must be on or after start date")

        start_str = start_d.isoformat()
        end_str = end_d.isoformat()
        rows = db.exec(
            select(Session).where(Session.day >= start_str, Session.day <= end_str)
        ).all()

        active_minutes = sum(r.duration_minutes for r in rows if r.category != "idle")
        idle_minutes = sum(r.duration_minutes for r in rows if r.category == "idle")
        total_minutes = active_minutes + idle_minutes

        bucket_mins: dict[str, float] = defaultdict(float)
        bucket_counts: dict[str, int] = defaultdict(int)
        bucket_cat_mins: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

        if group_by == "day":
            cur = start_d
            while cur <= end_d:
                bucket_mins[cur.isoformat()] = 0.0
                bucket_counts[cur.isoformat()] = 0
                cur += timedelta(days=1)

        for r in rows:
            if group_by == "category":
                key = r.category
            elif group_by == "app":
                if r.category == "idle":
                    continue
                key = r.process_name
            elif group_by == "tab":
                if r.category == "idle":
                    continue
                key = r.app_label or r.process_name
            else:
                if r.category == "idle":
                    continue
                key = r.day
            bucket_mins[key] += r.duration_minutes
            bucket_counts[key] += 1
            bucket_cat_mins[key][r.category] += r.duration_minutes

        if group_by == "day":
            keys = sorted(bucket_mins.keys())
        else:
            keys = sorted(bucket_mins.keys(), key=lambda k: bucket_mins[k], reverse=True)

        items: list[UsageBucket] = []
        for k in keys:
            cat = None
            if group_by == "category":
                cat = k
            elif group_by in ("app", "tab") and bucket_cat_mins[k]:
                cat = max(bucket_cat_mins[k].items(), key=lambda kv: kv[1])[0]
            items.append(
                UsageBucket(
                    key=k,
                    minutes=round(bucket_mins[k], 2),
                    session_count=bucket_counts[k],
                    category=cat,
                )
            )

        return UsageResponse(
            start=start_str,
            end=end_str,
            group_by=group_by,
            unit="minutes",
            total_minutes=round(total_minutes, 2),
            active_minutes=round(active_minutes, 2),
            idle_minutes=round(idle_minutes, 2),
            items=items,
        )

    @application.get("/sessions", response_model=SessionsResponse)
    def get_sessions(
        day: date | None = Query(default=None),
        db: DBSession = Depends(get_db),
    ) -> SessionsResponse:
        day_str = (day or date.today()).isoformat()
        rows = db.exec(
            select(Session).where(Session.day == day_str).order_by(Session.start.asc())
        ).all()

        active_minutes = sum(r.duration_minutes for r in rows if r.category != "idle")
        idle_minutes = sum(r.duration_minutes for r in rows if r.category == "idle")

        return SessionsResponse(
            day=day_str,
            unit="minutes",
            total_active_minutes=round(active_minutes, 2),
            total_idle_minutes=round(idle_minutes, 2),
            sessions=[
                SessionPublic(
                    id=r.id or 0,
                    day=r.day,
                    start=r.start,
                    end=r.end,
                    duration_minutes=round(r.duration_minutes, 2),
                    process_name=r.process_name,
                    app_label=r.app_label or r.process_name,
                    category=r.category,
                    confidence=r.confidence,
                )
                for r in rows
            ],
        )

    @application.get("/goals/progress", response_model=GoalsProgressResponse)
    def get_goals_progress(
        day: date | None = Query(default=None),
        db: DBSession = Depends(get_db),
    ) -> GoalsProgressResponse:
        day_str = (day or date.today()).isoformat()
        goals = db.exec(select(Goal)).all()
        rows = db.exec(select(Session).where(Session.day == day_str)).all()

        by_cat: dict[str, float] = defaultdict(float)
        for r in rows:
            by_cat[r.category] += r.duration_minutes

        items: list[GoalProgress] = []
        for g in goals:
            actual = round(sum(by_cat.get(c, 0.0) for c in g.categories), 2)
            met = actual >= g.target_minutes if g.operator == ">=" else actual <= g.target_minutes
            pct = round((actual / g.target_minutes) * 100.0, 1) if g.target_minutes > 0 else 0.0
            items.append(
                GoalProgress(
                    id=g.id,
                    name=g.name,
                    categories=g.categories,
                    operator=g.operator,
                    target_minutes=g.target_minutes,
                    actual_minutes=actual,
                    progress_pct=pct,
                    met=met,
                    description=g.description,
                )
            )

        return GoalsProgressResponse(day=day_str, unit="minutes", goals=items)

    @application.get("/proposals", response_model=ProposalsResponse)
    def list_proposals(db: DBSession = Depends(get_db)) -> ProposalsResponse:
        rows = db.exec(select(Proposal).order_by(Proposal.created_at.desc(), Proposal.id.desc())).all()
        return ProposalsResponse(proposals=[_to_proposal_public(r) for r in rows])

    @application.post("/proposals/{proposal_id}/approve", response_model=ProposalDecisionResponse)
    def approve_proposal(proposal_id: int, db: DBSession = Depends(get_db)) -> ProposalDecisionResponse:
        row = db.get(Proposal, proposal_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Proposal {proposal_id} not found")
        if row.status != "pending":
            raise HTTPException(status_code=409, detail=f"Proposal {proposal_id} is already {row.status}")

        now = datetime.now()
        applied_id: int | None = None
        if row.kind == "focus_plan":
            plan_details = FocusPlanDetails.model_validate(row.details)
            plan = ApprovedFocusPlan(
                proposal_id=row.id or proposal_id,
                day=plan_details.day or str(row.details.get("day") or date.today().isoformat()),
                blocks=[b.model_dump() for b in plan_details.blocks],
                note=plan_details.note,
                created_at=now,
            )
            db.add(plan)
            db.flush()
            applied_id = plan.id
        elif row.kind == "app_limit":
            limit_details = AppLimitDetails.model_validate(row.details)
            limit_row = ApprovedAppLimit(
                proposal_id=row.id or proposal_id,
                target=limit_details.target,
                max_minutes_per_day=limit_details.max_minutes_per_day,
                days=limit_details.days,
                created_at=now,
            )
            db.add(limit_row)
            db.flush()
            applied_id = limit_row.id
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported proposal kind '{row.kind}'")

        row.status = "approved"
        row.decided_at = now
        db.add(row)
        db.commit()
        db.refresh(row)
        return ProposalDecisionResponse(proposal=_to_proposal_public(row), applied_id=applied_id)

    @application.post("/proposals/{proposal_id}/reject", response_model=ProposalDecisionResponse)
    def reject_proposal(proposal_id: int, db: DBSession = Depends(get_db)) -> ProposalDecisionResponse:
        row = db.get(Proposal, proposal_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Proposal {proposal_id} not found")
        if row.status != "pending":
            raise HTTPException(status_code=409, detail=f"Proposal {proposal_id} is already {row.status}")

        row.status = "rejected"
        row.decided_at = datetime.now()
        db.add(row)
        db.commit()
        db.refresh(row)
        return ProposalDecisionResponse(proposal=_to_proposal_public(row), applied_id=None)

    @application.post(
        "/chat",
        responses={
            200: {
                "description": "Server-Sent Events stream of ChatSSEEvent payloads",
                "content": {
                    "text/event-stream": {
                        "schema": ChatSSEEventDoc.model_json_schema(),
                    }
                },
            }
        },
    )
    def chat(req: ChatRequest) -> StreamingResponse:
        graph = _ensure_graph()

        def event_stream():
            for ev in stream_agent_events(
                req.message,
                thread_id=req.thread_id,
                graph=graph,
            ):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'])}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.get("/chat/threads/{thread_id}/messages", response_model=ThreadMessagesResponse)
    def get_chat_thread_messages(thread_id: str) -> ThreadMessagesResponse:
        graph = _ensure_graph()
        history = get_thread_history(graph, thread_id)
        return ThreadMessagesResponse(
            thread_id=thread_id,
            messages=[ThreadMessagePublic.model_validate(m) for m in history],
        )

    @application.get("/plans", response_model=PlansResponse)
    def list_plans(day: str | None = Query(default=None, description="YYYY-MM-DD")) -> PlansResponse:
        target_day = day or get_latest_data_day(eng)
        try:
            res = get_plans(target_day, engine=eng, settings=cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return PlansResponse.model_validate(res)

    @application.get("/plans/adherence", response_model=PlanAdherenceResponse)
    def get_plan_adherence(day: str | None = Query(default=None, description="YYYY-MM-DD")) -> PlanAdherenceResponse:
        target_day = day or get_latest_data_day(eng)
        try:
            res = compute_plan_adherence(target_day, engine=eng, settings=cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return PlanAdherenceResponse.model_validate(res)

    @application.post("/plans/propose", response_model=PlanDayResponse)
    def propose_day_plan(
        day: str | None = Query(default=None, description="YYYY-MM-DD"),
        db: DBSession = Depends(get_db),
    ) -> PlanDayResponse:
        target_day = day or get_latest_data_day(eng)
        try:
            res = plan_day(target_day, engine=eng, settings=cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        prop_id = int(res["proposal"]["proposal_id"])
        row = db.get(Proposal, prop_id)
        if row is None:
            raise HTTPException(status_code=500, detail="Generated proposal could not be loaded")
        return PlanDayResponse(
            proposal=_to_proposal_public(row),
            cited_memory=[MemoryNotePublic.model_validate(n) for n in res.get("cited_memory", [])],
            afternoon_block_cap_minutes=int(res["afternoon_block_cap_minutes"]),
            patterns_range=str(res["patterns_range"]),
        )

    @application.get("/patterns", response_model=PatternsResponse)
    def get_patterns(
        start: str | None = Query(default=None, description="YYYY-MM-DD"),
        end: str | None = Query(default=None, description="YYYY-MM-DD"),
        db: DBSession = Depends(get_db),
    ) -> PatternsResponse:
        resolved_end = end or get_latest_data_day(eng)
        if start is None:
            min_day = db.exec(select(func.min(Session.day))).one()
            default_start = (date.fromisoformat(resolved_end) - timedelta(days=20)).isoformat()
            resolved_start = max(min_day, default_start) if min_day else default_start
        else:
            resolved_start = start
        try:
            res = compute_patterns(resolved_start, resolved_end, engine=eng, settings=cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return PatternsResponse.model_validate(res)

    @application.get("/memory", response_model=MemoryListResponse)
    def get_memory_list(
        status: Literal["active", "archived"] | None = Query(default=None),
    ) -> MemoryListResponse:
        notes = list_memory_notes(status=status, engine=eng)
        return MemoryListResponse(notes=[MemoryNotePublic.model_validate(n) for n in notes])

    @application.post("/memory", response_model=MemoryNotePublic)
    def create_memory(req: MemoryCreateRequest) -> MemoryNotePublic:
        try:
            created = add_memory_note(
                req.note,
                kind=req.kind,
                source="user",
                confidence=req.confidence,
                pinned=req.pinned,
                evidence=req.evidence,
                params=req.params,
                actor="user",
                reason="created via UI",
                engine=eng,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return MemoryNotePublic.model_validate(created)

    @application.patch("/memory/{memory_id}", response_model=MemoryNotePublic)
    def patch_memory(memory_id: int, req: MemoryUpdateRequest) -> MemoryNotePublic:
        try:
            updated = edit_memory_note(
                memory_id,
                note=req.note,
                kind=req.kind,
                confidence=req.confidence,
                pinned=req.pinned,
                status=req.status,
                params=req.params,
                actor="user",
                reason="edited via UI",
                action="archive" if req.status == "archived" and req.note is None else "edit",
                engine=eng,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return MemoryNotePublic.model_validate(updated)

    @application.post("/memory/{memory_id}/pin", response_model=MemoryNotePublic)
    def toggle_pin_memory(
        memory_id: int,
        req: MemoryPinRequest | None = None,
        db: DBSession = Depends(get_db),
    ) -> MemoryNotePublic:
        row = db.get(MemoryNote, memory_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Memory note {memory_id} not found")
        target_pin = (not row.pinned) if req is None else req.pinned
        updated = edit_memory_note(
            memory_id,
            pinned=target_pin,
            actor="user",
            reason="pinned via UI" if target_pin else "unpinned via UI",
            action="pin" if target_pin else "unpin",
            engine=eng,
        )
        return MemoryNotePublic.model_validate(updated)

    @application.post("/memory/{memory_id}/archive", response_model=MemoryNotePublic)
    def archive_memory(memory_id: int) -> MemoryNotePublic:
        try:
            updated = edit_memory_note(
                memory_id,
                status="archived",
                actor="user",
                reason="archived via UI",
                action="archive",
                engine=eng,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return MemoryNotePublic.model_validate(updated)

    @application.delete("/memory/{memory_id}", response_model=MemoryNotePublic)
    def remove_memory(memory_id: int) -> MemoryNotePublic:
        try:
            deleted = delete_memory_note(memory_id, actor="user", reason="deleted via UI", engine=eng)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return MemoryNotePublic.model_validate(deleted)

    @application.get("/memory/events", response_model=MemoryEventsResponse)
    def get_memory_events(limit: int = Query(default=50, ge=1, le=200)) -> MemoryEventsResponse:
        events = list_memory_events(limit=limit, engine=eng)
        return MemoryEventsResponse(events=[MemoryEventPublic.model_validate(e) for e in events])

    @application.post("/memory/events/{event_id}/revert", response_model=MemoryRevertResponse)
    def revert_memory(event_id: int) -> MemoryRevertResponse:
        try:
            res = revert_memory_event(event_id, actor="user", engine=eng)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return MemoryRevertResponse.model_validate(res)

    @application.post("/reflect", response_model=ReflectionRunResult)
    def trigger_reflection(
        day: str | None = Query(default=None, description="YYYY-MM-DD"),
        force: bool = Query(default=False),
    ) -> ReflectionRunResult:
        try:
            res = run_nightly_reflection(
                day=day,
                force=force,
                engine=eng,
                settings=cfg,
                model=reflection_model,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ReflectionRunResult.model_validate(res)

    @application.get("/reflect/runs", response_model=ReflectionRunsResponse)
    def get_reflection_runs(limit: int = Query(default=25, ge=1, le=100)) -> ReflectionRunsResponse:
        runs = list_reflection_runs(limit=limit, engine=eng)
        return ReflectionRunsResponse.model_validate({"runs": runs})

    @application.post("/ingest/tab", response_model=TabIngestResponse)
    def ingest_tab(
        req: TabIngestRequest,
        x_ingest_token: str | None = Header(default=None, alias="X-Ingest-Token"),
    ) -> TabIngestResponse:
        if not x_ingest_token or not hmac.compare_digest(x_ingest_token.strip(), resolved_ingest_token):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Ingest-Token header.")
        try:
            res = record_tab_domain(eng, req.hostname, ts=req.ts, settings=cfg)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if res["matched_events"] > 0:
            sync_live_sessions(eng, settings=cfg)
        return TabIngestResponse.model_validate(res)

    @application.get("/review/queue", response_model=ReviewQueueResponse)
    def review_queue(
        mode: Literal["queue", "all"] = Query(default="queue"),
        day: str | None = Query(default=None),
    ) -> ReviewQueueResponse:
        items, reason_counts, available_days = get_review_queue_with_meta(
            engine=eng,
            settings=cfg,
            include_all=(mode == "all"),
            day=day,
        )
        return ReviewQueueResponse(
            total=len(items),
            mode=mode,
            reason_counts=reason_counts,
            available_days=available_days,
            items=[ReviewQueueItem.model_validate(item) for item in items],
        )

    @application.get("/review/stats", response_model=ReviewStatsResponse)
    def review_stats() -> ReviewStatsResponse:
        stats = get_review_stats(engine=eng, settings=cfg)
        return ReviewStatsResponse.model_validate(stats)

    @application.post("/review/undo", response_model=ReviewUndoResponse)
    def review_undo() -> ReviewUndoResponse:
        try:
            res = undo_last_label_correction(engine=eng)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return ReviewUndoResponse.model_validate(res)

    @application.post("/review/{session_id}", response_model=ReviewCorrectionResponse)
    def submit_review_correction(session_id: int, req: ReviewCorrectionRequest) -> ReviewCorrectionResponse:
        try:
            res = apply_label_correction(session_id, req.corrected_category.value, engine=eng)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ReviewCorrectionResponse.model_validate(res)

    def _read_eval_json(filename: str) -> dict[str, Any] | None:
        if resolved_eval_dir is None:
            return None
        path = resolved_eval_dir / filename
        if not path.exists():
            return None
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def _load_classifier_runs(primary_raw: dict[str, Any] | None) -> list[ClassifierEvalRun]:
        if resolved_eval_dir is None or not resolved_eval_dir.exists():
            return []
        collected: list[tuple[str, dict[str, Any]]] = []
        seen_keys: set[tuple[str | None, str | None]] = set()
        for path in sorted(resolved_eval_dir.glob("classifier_*.json")):
            if path.name == "classifier_mocked.json":
                continue
            parsed = _read_eval_json(path.name)
            if not parsed or ("held_out" not in parsed and "dev" not in parsed):
                continue
            cleaned_run = _strip_raw_titles(sanitize_classifier_report(parsed))
            collected.append((path.name, cleaned_run))
            seen_keys.add((cleaned_run.get("model"), cleaned_run.get("timestamp")))
        if primary_raw is not None:
            cleaned_primary = _strip_raw_titles(sanitize_classifier_report(primary_raw))
            key = (cleaned_primary.get("model"), cleaned_primary.get("timestamp"))
            if key not in seen_keys:
                collected.append(("classifier.json", cleaned_primary))
        collected.sort(key=lambda item: str(item[1].get("timestamp") or ""), reverse=True)
        return [
            ClassifierEvalRun(
                filename=fname,
                mode=data.get("mode"),
                model=data.get("model"),
                timestamp=data.get("timestamp"),
                llm_available=data.get("llm_available"),
                llm_status=data.get("llm_status"),
                split=data.get("split"),
                dev=data.get("dev"),
                held_out=data.get("held_out"),
            )
            for fname, data in collected
        ]

    @application.get("/evals/classifier", response_model=ClassifierEvalEndpointResponse)
    def get_classifier_eval() -> ClassifierEvalEndpointResponse:
        init_db(eng)
        user_count = len(build_user_labeled_examples(engine=eng, settings=cfg))
        raw = _read_eval_json("classifier.json")
        raw_user = _read_eval_json("user_classifier.json")
        sanitized_user = _strip_raw_titles(sanitize_classifier_report(raw_user)) if raw_user else None
        raw_sessions = _read_eval_json("sessions.json")
        if raw_sessions is None and resolved_eval_dir is not None and resolved_eval_dir.exists():
            sess_files = sorted(resolved_eval_dir.glob("sessions_*.json"), reverse=True)
            if sess_files:
                raw_sessions = _read_eval_json(sess_files[0].name)
        sanitized_sessions = _strip_raw_titles(sanitize_classifier_report(raw_sessions)) if raw_sessions else None
        runs = _load_classifier_runs(raw)
        if raw is None and not runs:
            return ClassifierEvalEndpointResponse(
                available=False,
                user_eval=sanitized_user,
                user_labeled_count=user_count,
                sessions_eval=sanitized_sessions,
            )
        clean = (
            _strip_raw_titles(sanitize_classifier_report(raw))
            if raw is not None
            else runs[0].model_dump()
        )
        return ClassifierEvalEndpointResponse(
            available=True,
            mode=clean.get("mode"),
            model=clean.get("model"),
            timestamp=clean.get("timestamp"),
            llm_available=clean.get("llm_available"),
            llm_status=clean.get("llm_status"),
            split=clean.get("split"),
            same_domain_ambiguous_domains=clean.get("same_domain_ambiguous_domains") or [],
            dev=clean.get("dev"),
            held_out=clean.get("held_out"),
            runs=runs,
            user_eval=sanitized_user,
            user_labeled_count=user_count,
            sessions_eval=sanitized_sessions,
        )

    @application.get("/evals/agent", response_model=AgentEvalEndpointResponse)
    def get_agent_eval() -> AgentEvalEndpointResponse:
        raw = _read_eval_json("agent.json")
        if raw is None:
            return AgentEvalEndpointResponse(available=False)
        clean = _strip_raw_titles(raw)
        return AgentEvalEndpointResponse(
            available=True,
            mode=clean.get("mode"),
            model=clean.get("model"),
            timestamp=clean.get("timestamp"),
            total_count=int(clean.get("total_count", len(clean.get("questions") or []))),
            passed_count=int(clean.get("passed_count", 0)),
            all_passed=bool(clean.get("all_passed", False)),
            questions=[AgentEvalQuestionResult.model_validate(q) for q in (clean.get("questions") or [])],
        )

    @application.get("/evals/reflection", response_model=ReflectionEvalEndpointResponse)
    def get_reflection_eval() -> ReflectionEvalEndpointResponse:
        raw = _read_eval_json("reflection.json")
        if raw is None:
            return ReflectionEvalEndpointResponse(available=False)
        clean = _strip_raw_titles(raw)
        return ReflectionEvalEndpointResponse(
            available=True,
            mode=clean.get("mode"),
            model=clean.get("model"),
            timestamp=clean.get("timestamp"),
            day=clean.get("day"),
            status=clean.get("status"),
            passed=bool(clean.get("passed", False)),
            applied_count=int(clean.get("applied_count", 0)),
            dropped_count=int(clean.get("dropped_count", 0)),
            morning_focus_minutes=clean.get("morning_focus_minutes"),
            afternoon_focus_minutes=clean.get("afternoon_focus_minutes"),
            note=clean.get("note"),
            confidence=clean.get("confidence"),
            params=clean.get("params"),
            evidence=clean.get("evidence"),
            summary=str(clean.get("summary") or ""),
        )

    return application


app = create_app()
