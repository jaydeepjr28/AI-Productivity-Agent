from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import httpx

from backend.api import create_app
from backend.db import get_engine, load_seed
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
            assert {"/health", "/usage", "/sessions", "/goals/progress"} <= set(paths.keys())

    asyncio.run(_run())
