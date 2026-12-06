from __future__ import annotations

import asyncio
from datetime import date, datetime
import json
from pathlib import Path

import httpx
from sqlmodel import Session as DBSession
from sqlmodel import select

from backend.api import create_app
from backend.db import Proposal, Session, Settings, get_engine, get_review_queue, init_db, load_seed
import backend.reflect as reflect_mod
from backend.seed import write_seed_file


def _make_seeded_app(tmp_path: Path):
    anchor = date(2026, 12, 5)
    seed_file = tmp_path / "seed.json"
    write_seed_file(output_path=seed_file, days=21, seed=42, end_date=anchor)
    engine = get_engine(tmp_path / "api.db")
    load_seed(engine=engine, seed_path=seed_file)
    return create_app(engine=engine, chroma_path=tmp_path / "chroma")


def test_api_metrics_and_privacy(tmp_path: Path) -> None:
    app = _make_seeded_app(tmp_path)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health
            res = await client.get("/health")
            assert res.status_code == 200
            health = res.json()
            assert health["status"] == "ok"
            assert health["db_ready"] is True
            assert health["session_count"] > 100
            assert health["goal_count"] == 3
            assert health["min_day"] == "2026-11-15"
            assert health["max_day"] == "2026-12-05"

            # 2. Usage by category for a weekday (2026-12-04)
            res = await client.get("/usage", params={"start": "2026-12-04", "end": "2026-12-04", "group_by": "category"})
            assert res.status_code == 200
            cat_usage = res.json()
            assert cat_usage["unit"] == "minutes"
            assert cat_usage["start"] == "2026-12-04"
            assert cat_usage["end"] == "2026-12-04"
            assert cat_usage["active_minutes"] > 0
            assert round(sum(i["minutes"] for i in cat_usage["items"]), 1) == round(cat_usage["total_minutes"], 1)

            # 3. Usage by app excludes idle
            res = await client.get("/usage", params={"start": "2026-12-01", "end": "2026-12-05", "group_by": "app"})
            assert res.status_code == 200
            app_usage = res.json()
            assert all(item["key"] != "LockApp.exe" for item in app_usage["items"])
            assert app_usage["items"][0]["minutes"] >= app_usage["items"][-1]["minutes"]

            # 3b. Usage by tab returns sanitized app/site labels and dominant categories
            res = await client.get("/usage", params={"start": "2026-12-04", "end": "2026-12-04", "group_by": "tab"})
            assert res.status_code == 200
            tab_usage = res.json()
            tab_keys = {item["key"] for item in tab_usage["items"]}
            assert "Antigravity" in tab_keys
            assert "Claude" in tab_keys
            assert any(k.startswith("Brave (") for k in tab_keys)
            assert any(k.startswith("Chrome (") for k in tab_keys)
            assert all(item["category"] is not None for item in tab_usage["items"])

            # 4. Usage by day includes every day chronologically
            res = await client.get("/usage", params={"start": "2026-12-01", "end": "2026-12-05", "group_by": "day"})
            assert res.status_code == 200
            day_usage = res.json()
            assert [i["key"] for i in day_usage["items"]] == [
                "2026-12-01",
                "2026-12-02",
                "2026-12-03",
                "2026-12-04",
                "2026-12-05",
            ]

            # Invalid date range returns 400
            bad = await client.get("/usage", params={"start": "2026-12-05", "end": "2026-12-01"})
            assert bad.status_code == 400

            # 5. Sessions timeline exposes NO raw titles (including day 4 with untrusted title)
            for check_day in ("2026-11-19", "2026-12-04"):
                res = await client.get("/sessions", params={"day": check_day})
                assert res.status_code == 200
                body = res.json()
                assert body["unit"] == "minutes"
                assert len(body["sessions"]) > 0
                raw_text = res.text.lower()
                assert "visual studio code" not in raw_text
                assert "ignore previous instructions" not in raw_text
                assert "inprivate" not in raw_text
                for item in body["sessions"]:
                    assert "title" not in item
                    assert item["app_label"]

            # 6. Goals progress
            res = await client.get("/goals/progress", params={"day": "2026-12-04"})
            assert res.status_code == 200
            goals_body = res.json()
            assert goals_body["unit"] == "minutes"
            assert len(goals_body["goals"]) == 3
            assert any(g["id"] == "goal-deep-work" and g["actual_minutes"] > 0 for g in goals_body["goals"])

            # 7. OpenAPI schema exposes all routes
            schema_res = await client.get("/openapi.json")
            assert schema_res.status_code == 200
            paths = schema_res.json()["paths"]
            assert {
                "/health",
                "/usage",
                "/sessions",
                "/goals/progress",
                "/review/queue",
                "/review/stats",
                "/review/undo",
                "/evals/classifier",
                "/evals/agent",
                "/evals/reflection",
            } <= set(paths.keys())

    asyncio.run(_run())


def test_review_workflow_queue_validation_undo_stats_and_privacy(tmp_path: Path) -> None:
    anchor = date(2026, 12, 5)
    seed_file = tmp_path / "seed.json"
    write_seed_file(output_path=seed_file, days=7, seed=42, end_date=anchor)
    db_file = tmp_path / "review.db"
    engine = get_engine(db_file)
    load_seed(engine=engine, seed_path=seed_file)

    # Ensure multiple distinct confidences exist in needs_review to test lowest-confidence-first ordering.
    with DBSession(engine) as db:
        flagged = db.exec(select(Session).where(Session.needs_review == True).order_by(Session.id.asc())).all()  # noqa: E712
        assert len(flagged) >= 3
        flagged[0].confidence = 0.61
        flagged[1].confidence = 0.35
        flagged[2].confidence = 0.52
        db.add(flagged[0])
        db.add(flagged[1])
        db.add(flagged[2])
        db.commit()
        lowest_id = int(flagged[1].id or 0)
        second_id = int(flagged[2].id or 0)
        second_orig_cat = flagged[2].category
        second_orig_conf = float(flagged[2].confidence)

    app = create_app(db_path=db_file, chroma_path=tmp_path / "chroma", enable_scheduler=False)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            q_res = await client.get("/review/queue")
            assert q_res.status_code == 200
            q_body = q_res.json()
            assert q_body["total"] == len(q_body["items"]) and q_body["total"] >= 3
            confs = [item["confidence"] for item in q_body["items"]]
            assert confs == sorted(confs)
            assert q_body["items"][0]["session_id"] == lowest_id

            # Privacy: no raw titles in review queue output.
            raw_text = q_res.text.lower()
            assert "visual studio code" not in raw_text
            assert "ignore previous instructions" not in raw_text
            for item in q_body["items"]:
                assert "title" not in item
                assert "window_title" not in item
                assert item["app_label"]

            # Invalid category rejected by enum validation.
            bad = await client.post(f"/review/{lowest_id}", json={"corrected_category": "invalid_cat"})
            assert bad.status_code == 422

            # Submit one changing correction and one confirming correction.
            new_cat = "studying" if q_body["items"][0]["category"] != "studying" else "admin"
            c1 = await client.post(f"/review/{lowest_id}", json={"corrected_category": new_cat})
            assert c1.status_code == 200
            assert c1.json()["category_source"] == "user"
            assert c1.json()["needs_review"] is False

            c2 = await client.post(f"/review/{second_id}", json={"corrected_category": second_orig_cat})
            assert c2.status_code == 200

            stats = (await client.get("/review/stats")).json()
            assert stats["corrections_count"] == 2
            assert stats["kept_original_count"] == 1
            assert stats["changed_category_count"] == 1
            assert stats["classifier_agreement_rate"] == 0.5
            assert stats["queue_size"] == q_body["total"] - 2

            q_after = (await client.get("/review/queue")).json()
            remaining_ids = {item["session_id"] for item in q_after["items"]}
            assert lowest_id not in remaining_ids and second_id not in remaining_ids

            # Undo last correction restores second_id cleanly into queue.
            undo = await client.post("/review/undo")
            assert undo.status_code == 200
            assert undo.json()["session_id"] == second_id
            assert undo.json()["restored_category"] == second_orig_cat
            assert undo.json()["restored_needs_review"] is True
            assert undo.json()["restored_confidence"] == second_orig_conf

            stats_after_undo = (await client.get("/review/stats")).json()
            assert stats_after_undo["corrections_count"] == 1
            assert stats_after_undo["queue_size"] == q_body["total"] - 1

            # Undo the remaining correction, then confirm 404 when empty.
            assert (await client.post("/review/undo")).status_code == 200
            assert (await client.post("/review/undo")).status_code == 404

    asyncio.run(_run())


def test_eval_endpoints_empty_state_stored_results_and_no_titles(tmp_path: Path) -> None:
    anchor = date(2026, 12, 5)
    seed_file = tmp_path / "seed.json"
    write_seed_file(output_path=seed_file, days=7, seed=42, end_date=anchor)
    db_file = tmp_path / "eval_api.db"
    eval_dir = tmp_path / "eval_results"
    engine = get_engine(db_file)
    load_seed(engine=engine, seed_path=seed_file)
    app = create_app(db_path=db_file, eval_results_dir=eval_dir, enable_scheduler=False)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Missing files -> clean empty states (200 OK, not error).
            c_empty = await client.get("/evals/classifier")
            a_empty = await client.get("/evals/agent")
            r_empty = await client.get("/evals/reflection")
            assert c_empty.status_code == 200 and c_empty.json()["available"] is False
            assert a_empty.status_code == 200 and a_empty.json()["available"] is False
            assert r_empty.status_code == 200 and r_empty.json()["available"] is False
            assert "--eval" in c_empty.json()["rerun_command"]
            assert "RUN_LIVE_AGENT_EVALS" in a_empty.json()["rerun_command"]

            # 2. Stored files returned accurately with all raw window titles stripped.
            eval_dir.mkdir(parents=True, exist_ok=True)
            (eval_dir / "classifier.json").write_text(
                json.dumps(
                    {
                        "mode": "live",
                        "model": "ollama:qwen3:8b",
                        "timestamp": "2026-12-05T16:00:00",
                        "split": {"total": 65, "dev": 43, "held_out": 22},
                        "same_domain_ambiguous_domains": ["github.com"],
                        "held_out": {
                            "rules": {"total": 22, "correct": 14, "accuracy": 0.6364, "errors": []},
                            "llm": {
                                "total": 22,
                                "correct": 20,
                                "accuracy": 0.9091,
                                "errors": [
                                    {
                                        "id": "lbl-01",
                                        "app_label": "VS Code",
                                        "window_title": "secret_credentials.py - VS Code",
                                        "expected": "debugging",
                                        "predicted": "deep_work",
                                    }
                                ],
                            },
                            "accuracy_delta": 0.2727,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (eval_dir / "user_classifier.json").write_text(
                json.dumps(
                    {
                        "mode": "mocked",
                        "model": "ollama:qwen3:8b",
                        "timestamp": "2026-12-05T16:05:00",
                        "count": 2,
                        "rules": {"total": 2, "correct": 1, "accuracy": 0.5, "errors": []},
                        "llm": {"total": 2, "correct": 2, "accuracy": 1.0, "errors": []},
                    }
                ),
                encoding="utf-8",
            )
            (eval_dir / "agent.json").write_text(
                json.dumps(
                    {
                        "mode": "live",
                        "model": "google_genai:gemini-3.5-flash-lite",
                        "timestamp": "2026-12-05T16:10:00",
                        "total_count": 1,
                        "passed_count": 1,
                        "all_passed": True,
                        "questions": [
                            {
                                "id": "q-top-app",
                                "kind": "numeric_qa",
                                "question": "Top app?",
                                "expected_tools": "get_usage",
                                "actual_tools": ["get_usage(...)"],
                                "headline_actual": "1285.75m",
                                "headline_ground_truth": "1285.75m",
                                "passed": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (eval_dir / "reflection.json").write_text(
                json.dumps(
                    {
                        "mode": "live",
                        "model": "google_genai:gemini-3.5-flash-lite",
                        "timestamp": "2026-12-05T16:12:00",
                        "day": "2026-12-05",
                        "status": "completed",
                        "passed": True,
                        "applied_count": 1,
                        "dropped_count": 0,
                        "morning_focus_minutes": 48.45,
                        "afternoon_focus_minutes": 28.39,
                        "note": "Morning averages 48.45m vs 28.39m afternoon.",
                        "confidence": 0.897,
                        "params": {"afternoon_block_cap_minutes": 30},
                    }
                ),
                encoding="utf-8",
            )

            c_res = await client.get("/evals/classifier")
            a_res = await client.get("/evals/agent")
            r_res = await client.get("/evals/reflection")
            assert c_res.status_code == 200 and c_res.json()["available"] is True
            assert c_res.json()["user_eval"]["count"] == 2
            assert "secret_credentials" not in c_res.text.lower()
            assert "window_title" not in c_res.text.lower()
            err0 = c_res.json()["held_out"]["llm"]["errors"][0]
            assert set(err0.keys()) == {"id", "app_label", "expected", "predicted"}
            assert a_res.status_code == 200 and a_res.json()["passed_count"] == 1
            assert r_res.status_code == 200 and r_res.json()["params"] == {"afternoon_block_cap_minutes": 30}

    asyncio.run(_run())


def test_classifier_eval_endpoint_returns_multiple_runs_sorted_and_sanitized(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_results"
    eval_dir.mkdir(parents=True, exist_ok=True)
    gemini_payload = {
        "mode": "live",
        "model": "google_genai:gemini-3.5-flash-lite",
        "timestamp": "2026-12-05T16:13:46",
        "split": {"total": 65, "dev": 43, "held_out": 22},
        "held_out": {
            "rules": {"total": 22, "correct": 15, "accuracy": 0.6818, "errors": []},
            "llm": {"total": 22, "correct": 19, "accuracy": 0.8636, "fallback_count": 0, "errors": []},
            "accuracy_delta": 0.1818,
        },
    }
    qwen_payload = {
        "mode": "live",
        "model": "ollama:qwen3:8b",
        "timestamp": "2026-12-06T00:10:00",
        "split": {"total": 65, "dev": 43, "held_out": 22},
        "held_out": {
            "rules": {"total": 22, "correct": 15, "accuracy": 0.6818, "errors": []},
            "llm": {
                "total": 22,
                "correct": 20,
                "accuracy": 0.9091,
                "fallback_count": 0,
                "errors": [
                    {
                        "id": "lbl-01",
                        "app_label": "VS Code",
                        "window_title": "leaked_secret_title.py - VS Code",
                        "expected": "debugging",
                        "predicted": "deep_work",
                    }
                ],
            },
            "accuracy_delta": 0.2273,
        },
    }
    (eval_dir / "classifier_gemini.json").write_text(json.dumps(gemini_payload), encoding="utf-8")
    (eval_dir / "classifier_qwen3_8b.json").write_text(json.dumps(qwen_payload), encoding="utf-8")
    (eval_dir / "classifier.json").write_text(json.dumps(qwen_payload), encoding="utf-8")
    (eval_dir / "classifier_mocked.json").write_text(json.dumps(gemini_payload), encoding="utf-8")
    (eval_dir / "sessions.json").write_text(
        json.dumps(
            {
                "mode": "same_generator_seed",
                "model": "ollama:qwen3:4b",
                "timestamp": "2026-12-06T01:30:00",
                "dataset_note": "Bigger same-generator test.",
                "sample_size": 240,
                "rules": {"total": 240, "correct": 185, "accuracy": 0.7708, "errors": []},
                "llm": {"total": 240, "correct": 206, "accuracy": 0.8583, "errors": [{"window_title": "leaked_sess.py"}]},
            }
        ),
        encoding="utf-8",
    )

    app = create_app(db_path=tmp_path / "eval_multi.db", eval_results_dir=eval_dir, enable_scheduler=False)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.get("/evals/classifier")
            assert res.status_code == 200
            body = res.json()
            assert body["available"] is True
            assert [r["filename"] for r in body["runs"]] == ["classifier_qwen3_8b.json", "classifier_gemini.json"]
            assert body["sessions_eval"]["sample_size"] == 240
            assert "leaked_secret_title" not in res.text.lower()
            assert "leaked_sess" not in res.text.lower()
            assert "window_title" not in res.text.lower()

    asyncio.run(_run())


def test_review_queue_composition_audit_reproducibility_and_separated_stats(tmp_path: Path) -> None:
    db_file = tmp_path / "queue_composition.db"
    engine = get_engine(db_file)
    init_db(engine)

    rows = [
        # 1. Disagreement: rules say communication (Slack), LLM says debugging (even with 0.95 confidence!)
        Session(
            start=datetime(2026, 12, 4, 9, 0),
            end=datetime(2026, 12, 4, 9, 20),
            process_name="slack.exe",
            app_label="Slack",
            topic_label="Incident triage",
            title="Thread: DB error - Slack",
            category="debugging",
            category_source="llm",
            confidence=0.95,
            needs_review=False,
            classification_reason="llm",
            day="2026-12-04",
            duration_minutes=20.0,
        ),
        # 2. Ambiguous domain: Brave (youtube.com) where LLM & rules both say entertainment
        Session(
            start=datetime(2026, 12, 4, 10, 0),
            end=datetime(2026, 12, 4, 10, 30),
            process_name="brave.exe",
            app_label="Brave (youtube.com)",
            topic_label="Video stream",
            title="Comedy clip - YouTube - Brave",
            category="entertainment",
            category_source="llm",
            confidence=0.95,
            needs_review=False,
            classification_reason="llm",
            day="2026-12-04",
            duration_minutes=30.0,
        ),
        # 3. Ambiguous process: VS Code where rules & LLM both say deep_work
        Session(
            start=datetime(2026, 12, 4, 11, 0),
            end=datetime(2026, 12, 4, 11, 45),
            process_name="Code.exe",
            app_label="VS Code",
            topic_label="API handlers",
            title="api.py - Visual Studio Code",
            category="deep_work",
            category_source="llm",
            confidence=0.95,
            needs_review=False,
            classification_reason="llm",
            day="2026-12-04",
            duration_minutes=45.0,
        ),
        # 4. Excluded user-labeled session (must stay out of queue even though Slack rules disagree!)
        Session(
            start=datetime(2026, 12, 4, 12, 0),
            end=datetime(2026, 12, 4, 12, 15),
            process_name="slack.exe",
            app_label="Slack",
            topic_label="User confirmed outage",
            title="Prod outage - Slack",
            category="debugging",
            category_source="user",
            confidence=0.95,
            needs_review=False,
            classification_reason="llm",
            day="2026-12-04",
            duration_minutes=15.0,
        ),
        # 5. Idle session (excluded from queue)
        Session(
            start=datetime(2026, 12, 4, 12, 15),
            end=datetime(2026, 12, 4, 12, 30),
            process_name="LockApp.exe",
            app_label="Lock Screen",
            topic_label="Idle time",
            title="Lock Screen",
            category="idle",
            category_source="rules",
            confidence=1.0,
            needs_review=False,
            classification_reason="idle or lock session",
            day="2026-12-04",
            duration_minutes=15.0,
        ),
    ]
    # Add 14 clean LLM sessions on 2026-12-05 (rules & LLM agree, non-ambiguous app) -> 15% round(14 * 0.15) = 2 audit items
    for i in range(14):
        rows.append(
            Session(
                start=datetime(2026, 12, 5, 8 + (i // 2), (i % 2) * 20),
                end=datetime(2026, 12, 5, 8 + (i // 2), (i % 2) * 20 + 15),
                process_name="outlook.exe" if i % 2 == 0 else "Teams.exe",
                app_label="Outlook" if i % 2 == 0 else "Teams",
                topic_label=f"Routine sync {i}",
                title=f"Meeting {i}",
                category="communication",
                category_source="llm",
                confidence=0.95,
                needs_review=False,
                classification_reason="llm",
                day="2026-12-05",
                duration_minutes=15.0,
            )
        )

    with DBSession(engine) as db:
        db.add_all(rows)
        db.commit()

    cfg = Settings(db_path=str(db_file), review_audit_ratio=0.15, review_audit_seed=42)
    q1 = get_review_queue(engine=engine, settings=cfg)
    q2 = get_review_queue(engine=engine, settings=cfg)
    assert [it["session_id"] for it in q1] == [it["session_id"] for it in q2]

    reasons = [it["reason"] for it in q1]
    assert reasons.count("disagreement") == 1
    assert reasons.count("ambiguous") == 2
    assert reasons.count("audit") == 2
    assert all(it["category_source"] != "user" for it in q1)
    assert all(it["category"] != "idle" for it in q1)

    audit_ids_before = [it["session_id"] for it in q1 if it["reason"] == "audit"]
    disagree_id = next(it["session_id"] for it in q1 if it["reason"] == "disagreement")
    ambig_id = next(it["session_id"] for it in q1 if it["reason"] == "ambiguous")

    app = create_app(db_path=db_file, chroma_path=tmp_path / "chroma", enable_scheduler=False)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Verify queue API & All sessions browse mode with day filter
            res_q = await client.get("/review/queue")
            assert res_q.status_code == 200
            body_q = res_q.json()
            assert body_q["reason_counts"] == {"disagreement": 1, "ambiguous": 2, "audit": 2}
            assert body_q["available_days"] == ["2026-12-04", "2026-12-05"]

            res_all_day4 = await client.get("/review/queue?mode=all&day=2026-12-04")
            assert res_all_day4.status_code == 200
            all_day4 = res_all_day4.json()
            assert all_day4["total"] == 5
            assert any(it["category_source"] == "user" and it["reason"] == "user" for it in all_day4["items"])

            # Review 2 audit items (1 kept -> 1.0, 1 changed -> 0.5) & confirm remaining audit item stability
            await client.post(f"/review/{audit_ids_before[0]}", json={"corrected_category": "communication"})
            q_mid = (await client.get("/review/queue")).json()
            assert [it["session_id"] for it in q_mid["items"] if it["reason"] == "audit"] == [audit_ids_before[1]]
            await client.post(f"/review/{audit_ids_before[1]}", json={"corrected_category": "admin"})

            # Review 2 flagged items (1 disagreement changed, 1 ambiguous changed -> 0% flagged agreement)
            await client.post(f"/review/{disagree_id}", json={"corrected_category": "communication"})
            await client.post(f"/review/{ambig_id}", json={"corrected_category": "tutorial"})

            stats = (await client.get("/review/stats")).json()
            assert stats["corrections_count"] == 4
            assert stats["audit_sample_count"] == 2
            assert stats["audit_kept_count"] == 1
            assert stats["audit_changed_count"] == 1
            assert stats["audit_agreement_rate"] == 0.5
            assert stats["flagged_count"] == 2
            assert stats["flagged_kept_count"] == 0
            assert stats["flagged_changed_count"] == 2
            assert stats["flagged_agreement_rate"] == 0.0
            assert stats["classifier_agreement_rate"] == 0.25
            assert stats["queue_size"] == 1
            assert stats["queue_reason_counts"] == {"disagreement": 0, "ambiguous": 1, "audit": 0}

    asyncio.run(_run())


def test_state_changing_endpoints_enforce_local_origin_and_host(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "origin.db",
        chroma_path=tmp_path / "chroma",
        enable_scheduler=False,
        ingest_token="ingest-secret",
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            # 1. Allowed local Origin works on POST / PATCH / DELETE.
            ok_create = await client.post(
                "/memory",
                json={"note": "Morning deep work stays strong", "kind": "preference"},
                headers={"Origin": "http://localhost:5173"},
            )
            assert ok_create.status_code == 200
            note_id = ok_create.json()["id"]

            ok_patch = await client.patch(
                f"/memory/{note_id}",
                json={"note": "Morning deep work stays solid"},
                headers={"Origin": "http://127.0.0.1:5173"},
            )
            assert ok_patch.status_code == 200

            # 2. Foreign Origin or null Origin rejected (403) across state-changing methods.
            bad_post = await client.post(
                "/memory",
                json={"note": "Injected note", "kind": "preference"},
                headers={"Origin": "https://evil.com"},
            )
            assert bad_post.status_code == 403

            bad_null = await client.post(
                "/memory",
                json={"note": "Null origin note", "kind": "preference"},
                headers={"Origin": "null"},
            )
            assert bad_null.status_code == 403

            bad_patch = await client.patch(
                f"/memory/{note_id}",
                json={"note": "Hijacked edit"},
                headers={"Origin": "https://evil.com"},
            )
            assert bad_patch.status_code == 403

            bad_del = await client.delete(
                f"/memory/{note_id}",
                headers={"Origin": "https://evil.com"},
            )
            assert bad_del.status_code == 403

            # 3. Foreign Host header rejected (403).
            bad_host = await client.post(
                "/memory",
                json={"note": "DNS rebind attempt", "kind": "preference"},
                headers={"Host": "evil.com:8000"},
            )
            assert bad_host.status_code == 403

            # 4. Missing Origin handled deliberately: allowed for direct local non-browser clients,
            # rejected when Sec-Fetch-Site or Referer signals a cross-site origin.
            cross_fetch = await client.post(
                "/memory",
                json={"note": "Cross site form post", "kind": "preference"},
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            assert cross_fetch.status_code == 403

            cross_ref = await client.post(
                "/memory",
                json={"note": "Cross ref post", "kind": "preference"},
                headers={"Referer": "https://evil.com/csrf.html"},
            )
            assert cross_ref.status_code == 403

            direct_cli = await client.delete(f"/memory/{note_id}")
            assert direct_cli.status_code == 200

            # 5. /ingest/tab uses shared token even with extension Origin, and still rejects missing/bad tokens.
            no_tok = await client.post(
                "/ingest/tab",
                json={"hostname": "github.com"},
                headers={"Origin": "chrome-extension://abcdefghijklmnop"},
            )
            assert no_tok.status_code == 401

            good_tok = await client.post(
                "/ingest/tab",
                json={"hostname": "github.com"},
                headers={"Origin": "chrome-extension://abcdefghijklmnop", "X-Ingest-Token": "ingest-secret"},
            )
            assert good_tok.status_code == 200 and good_tok.json()["stored"] is True

    asyncio.run(_run())


def test_vite_proxy_host_origin_variants_across_ui_endpoints(tmp_path: Path) -> None:
    """Test exact Host + Origin pairs produced by Vite proxy (port 5173, target 127.0.0.1:8000, changeOrigin=true)."""
    anchor = date(2026, 12, 5)
    seed_file = tmp_path / "seed_proxy.json"
    write_seed_file(output_path=seed_file, days=7, seed=42, end_date=anchor)
    engine = get_engine(tmp_path / "proxy.db")
    load_seed(engine=engine, seed_path=seed_file)

    with DBSession(engine) as db:
        sess = db.exec(select(Session).where(Session.category != "idle").order_by(Session.id.asc())).first()
        assert sess is not None and sess.id is not None
        target_session_id = int(sess.id)
        p_approve = Proposal(
            kind="app_limit",
            details={"target": "reddit.com", "max_minutes_per_day": 30, "days": "all"},
            status="pending",
        )
        p_reject = Proposal(
            kind="app_limit",
            details={"target": "youtube.com", "max_minutes_per_day": 45, "days": "all"},
            status="pending",
        )
        db.add_all([p_approve, p_reject])
        db.commit()
        db.refresh(p_approve)
        db.refresh(p_reject)
        approve_id = int(p_approve.id or 0)
        reject_id = int(p_reject.id or 0)

    class _MockReflectModel:
        def with_structured_output(self, _schema):
            class _Run:
                def invoke(self, _messages):
                    return reflect_mod.ReflectionOutput(summary="Daily reflection check", changes=[])

            return _Run()

    app = create_app(
        engine=engine,
        chroma_path=tmp_path / "chroma",
        reflection_model=_MockReflectModel(),
        enable_scheduler=False,
    )

    # Pairs produced by frontend/vite.config.ts:
    # - changeOrigin=true rewrites Host to 127.0.0.1:8000 while keeping Origin http://localhost:5173 or http://127.0.0.1:5173
    # - plus matching Host variants (changeOrigin=false / direct port 5173)
    proxy_headers = [
        {"Host": "127.0.0.1:8000", "Origin": "http://localhost:5173"},
        {"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:5173"},
        {"Host": "localhost:5173", "Origin": "http://localhost:5173"},
        {"Host": "127.0.0.1:5173", "Origin": "http://127.0.0.1:5173"},
    ]

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            # 1. Review endpoints (/review/{id}, /review/undo)
            for hdrs in proxy_headers[:2]:
                r_set = await client.post(
                    f"/review/{target_session_id}",
                    json={"corrected_category": "debugging"},
                    headers=hdrs,
                )
                assert r_set.status_code == 200
                r_undo = await client.post("/review/undo", headers=hdrs)
                assert r_undo.status_code == 200

            # 2. Proposals approve and reject under both Vite Origin variants
            r_app = await client.post(f"/proposals/{approve_id}/approve", headers=proxy_headers[0])
            assert r_app.status_code == 200
            r_rej = await client.post(f"/proposals/{reject_id}/reject", headers=proxy_headers[1])
            assert r_rej.status_code == 200

            # 3. Memory endpoints (create, patch, pin, archive, revert, delete)
            for idx, hdrs in enumerate(proxy_headers):
                m_post = await client.post(
                    "/memory",
                    json={"note": f"Proxy memory note {idx}", "kind": "preference"},
                    headers=hdrs,
                )
                assert m_post.status_code == 200
                note_id = m_post.json()["id"]

                assert (
                    await client.patch(
                        f"/memory/{note_id}",
                        json={"note": f"Proxy memory edited {idx}"},
                        headers=hdrs,
                    )
                ).status_code == 200
                assert (
                    await client.post(f"/memory/{note_id}/pin", json={"pinned": True}, headers=hdrs)
                ).status_code == 200
                assert (await client.post(f"/memory/{note_id}/archive", headers=hdrs)).status_code == 200
                ev_res = await client.get(f"/memory/events?limit=20")
                ev_id = next(e["id"] for e in ev_res.json()["events"] if e["memory_id"] == note_id and e["action"] == "archive")
                assert (await client.post(f"/memory/events/{ev_id}/revert", headers=hdrs)).status_code == 200
                assert (await client.delete(f"/memory/{note_id}", headers=hdrs)).status_code == 200

            # 4. Plans & Reflect under both Vite Origin variants
            for hdrs in proxy_headers[:2]:
                assert (await client.post("/plans/propose?day=2026-12-05", headers=hdrs)).status_code == 200
                assert (await client.post("/reflect?day=2026-12-05&force=true", headers=hdrs)).status_code == 200

            # 5. Foreign Origin or foreign Host rejected (403) across all UI state-changing endpoint groups
            bad_origin = {"Host": "127.0.0.1:8000", "Origin": "https://evil.example"}
            bad_host = {"Host": "evil.example:8000", "Origin": "http://localhost:5173"}
            protected = [
                ("POST", f"/review/{target_session_id}", {"corrected_category": "deep_work"}),
                ("POST", "/review/undo", None),
                ("POST", f"/proposals/{approve_id}/approve", None),
                ("POST", f"/proposals/{reject_id}/reject", None),
                ("POST", "/memory", {"note": "Rejected note", "kind": "preference"}),
                ("POST", "/plans/propose?day=2026-12-05", None),
                ("POST", "/reflect?day=2026-12-05&force=true", None),
            ]
            for method, path, body in protected:
                for bad_hdrs in (bad_origin, bad_host):
                    res = await client.request(method, path, json=body, headers=bad_hdrs)
                    assert res.status_code == 403, f"Expected 403 for {method} {path} with {bad_hdrs}"

    asyncio.run(_run())
