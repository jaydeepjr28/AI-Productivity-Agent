from __future__ import annotations

from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sqlite3
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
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
from backend.db import (
    ApprovedAppLimit,
    ApprovedFocusPlan,
    Goal,
    MemoryNote,
    Proposal,
    Session,
    add_memory_note,
    delete_memory_note,
    edit_memory_note,
    get_engine,
    get_settings,
    init_db,
    list_memory_events,
    list_memory_notes,
    revert_memory_event,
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


class MemoryUpdateRequest(BaseModel):
    note: str | None = None
    kind: Literal["pattern", "preference", "goal"] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    pinned: bool | None = None
    status: Literal["active", "archived"] | None = None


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
    today: str | None = None,
) -> FastAPI:
    cfg = get_settings()
    eng = engine or get_engine(db_path)
    is_isolated_test = db_path is not None or engine is not None
    cp_path: str | Path | None = (
        checkpoint_db_path
        if checkpoint_db_path is not None
        else (None if is_isolated_test else cfg.checkpoint_db_path)
    )
    scheduler_enabled = enable_scheduler if enable_scheduler is not None else (not is_isolated_test)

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
                scheduler.shutdown(wait=False)
                scheduler = None
            if cp_conn is not None:
                cp_conn.close()

    application = FastAPI(
        title="AI Productivity Agent API",
        version="0.5.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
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

    return application


app = create_app()
