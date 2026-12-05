from __future__ import annotations

from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine
from sqlmodel import Session as DBSession
from sqlmodel import func, select

from backend.agent import AppLimitDetails, FocusPlanDetails, build_agent_graph, stream_agent_events
from backend.db import (
    ApprovedAppLimit,
    ApprovedFocusPlan,
    Goal,
    Proposal,
    Session,
    get_engine,
    init_db,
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


def create_app(
    db_path: str | Path | None = None,
    engine: Engine | None = None,
    *,
    agent_model: Any | None = None,
    chroma_client: Any | None = None,
    chroma_path: str | Path | None = None,
    today: str | None = None,
) -> FastAPI:
    eng = engine or get_engine(db_path)
    checkpointer = InMemorySaver()
    cached_graph: Any | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db(eng)
        yield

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
        nonlocal cached_graph
        if cached_graph is None:
            cached_graph = build_agent_graph(
                engine=eng,
                chroma_client=chroma_client,
                chroma_path=chroma_path,
                model=agent_model,
                checkpointer=checkpointer,
                today=today,
            )

        def event_stream():
            for ev in stream_agent_events(
                req.message,
                thread_id=req.thread_id,
                graph=cached_graph,
            ):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'])}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return application


app = create_app()
