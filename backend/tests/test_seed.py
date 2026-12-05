from datetime import date

from backend.seed import CATEGORIES, generate_synthetic_dataset


def test_seed_is_deterministic_and_multiweek() -> None:
    anchor = date(2026, 12, 5)
    d1 = generate_synthetic_dataset(days=21, seed=42, end_date=anchor)
    d2 = generate_synthetic_dataset(days=21, seed=42, end_date=anchor)

    assert d1["metadata"] == d2["metadata"]
    assert d1["metadata"]["days"] == 21
    assert d1["metadata"]["start_date"] == "2026-11-15"
    assert d1["metadata"]["end_date"] == "2026-12-05"
    assert len(d1["raw_events"]) > 15000
    assert len(d1["labeled_examples"]) >= 60


def test_seed_contains_required_edge_cases_and_no_keystrokes() -> None:
    dataset = generate_synthetic_dataset(days=21, seed=42, end_date=date(2026, 12, 5))
    edge_cases = {b["edge_case"] for b in dataset["blocks"] if b["edge_case"]}

    assert {"midnight_crossing", "sleep_lock", "crash_open_session", "passive_video", "micro_switch"} <= edge_cases
    assert {"incognito_window", "excluded_app", "untrusted_title"} <= edge_cases

    sample_event = dataset["raw_events"][0]
    assert set(sample_event.keys()) == {"ts", "process_name", "window_title", "idle_seconds", "is_idle"}


def test_seed_encodes_focus_drop_and_category_summaries() -> None:
    dataset = generate_synthetic_dataset(days=21, seed=42, end_date=date(2026, 12, 5))
    summary = dataset["expected_summary"]

    assert set(summary["total_minutes_by_category"].keys()) == set(CATEGORIES)
    # Morning uninterrupted focus blocks should be noticeably longer than afternoon blocks.
    assert summary["avg_morning_focus_minutes"] > summary["avg_afternoon_focus_minutes"] + 10
    assert "LangGraph state machine" in summary["topic_last_seen"]
    assert "FastMCP server tools" in summary["topic_last_seen"]
