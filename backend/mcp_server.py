from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP

from backend import agent

mcp = FastMCP("productivity-agent")


@mcp.tool
def get_usage(
    start: str,
    end: str,
    group_by: Literal["category", "app", "tab", "day"] = "category",
) -> dict[str, Any]:
    """Return precomputed usage totals in minutes for start..end (YYYY-MM-DD)."""
    return agent.get_usage(start, end, group_by)


@mcp.tool
def get_goals() -> dict[str, Any]:
    """Return configured productivity goals."""
    return agent.get_goals()


@mcp.tool
def get_goal_progress(day: str | None = None, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    """Return actual vs target minutes per goal for one day or a start..end date range."""
    return agent.get_goal_progress(day, start=start, end=end)


@mcp.tool
def search_history(query: str, limit: int = 8) -> dict[str, Any]:
    """Search past activity session topic_label and privacy-safe app labels (never raw titles)."""
    return agent.search_history(query, limit=limit)


@mcp.tool
def get_memory() -> dict[str, Any]:
    """Read saved long-term memory notes."""
    return agent.get_memory()


@mcp.tool
def save_memory(note: str) -> dict[str, Any]:
    """Save a new long-term memory note."""
    return agent.save_memory(note)


@mcp.tool
def propose_action(kind: str, details: dict[str, Any]) -> dict[str, Any]:
    """Create a pending focus_plan (blocks with start/end/category) or app_limit (target, max_minutes_per_day, days) proposal."""
    return agent.propose_action(kind, details)


if __name__ == "__main__":
    mcp.run(transport="stdio")
