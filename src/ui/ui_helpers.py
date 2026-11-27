"""
Pure helpers for the dashboard (no Streamlit, no database), so they are easy to test.

All dates are Singapore calendar dates, the same ones the user sees in the sheet.
"""

from datetime import date, datetime, timedelta, timezone
from html import escape
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

SG = ZoneInfo("Asia/Singapore")

# Stage groups, in display order. Keys are JobStatus values.
STAGE_GROUPS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Saved", ("Saved",)),
    ("Applied", ("Applied",)),
    ("In process", ("Screening", "Technical Interview", "Take-Home Task", "Final Round")),
    ("Offer", ("Offer",)),
    ("Closed", ("Rejected", "Withdrawn", "Ghosted")),
]
_GROUP_OF = {s: name for name, members in STAGE_GROUPS for s in members}
GROUP_CLASS = {"Saved": "saved", "Applied": "applied", "In process": "process", "Offer": "offer", "Closed": "closed"}

WHEN_CHOICES = ["All time", "Today", "Last 7 days", "Last 30 days", "Pick dates"]


def esc(value: Any) -> str:
    """HTML-escape anything that came from the sheet or a job posting."""
    return escape("" if value is None else str(value), quote=True)


def sg_date(dt: Optional[datetime]) -> Optional[date]:
    """Singapore calendar date of a stored datetime. Undated (1970) returns None."""
    if dt is None or dt.year <= 1970:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(SG).date()


def today_sg(now: Optional[datetime] = None) -> date:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(SG).date()


def stage_group(status_value: str) -> str:
    return _GROUP_OF.get(status_value, "Closed")


def status_class(status_value: str) -> str:
    return GROUP_CLASS[stage_group(status_value)]


def stage_counts(jobs: Iterable[Any]) -> List[Tuple[str, int]]:
    counts = {name: 0 for name, _ in STAGE_GROUPS}
    for j in jobs:
        counts[stage_group(j.status.value if hasattr(j.status, "value") else j.status)] += 1
    return [(name, counts[name]) for name, _ in STAGE_GROUPS]


def applications_per_day(jobs: Iterable[Any], days: int, today: date) -> List[Tuple[date, int]]:
    """[(date, count)] for the last `days` days, oldest first, ending today."""
    start = today - timedelta(days=days - 1)
    counts: Dict[date, int] = {}
    for j in jobs:
        d = sg_date(j.created_at)
        if d is not None and start <= d <= today:
            counts[d] = counts.get(d, 0) + 1
    return [(start + timedelta(days=i), counts.get(start + timedelta(days=i), 0)) for i in range(days)]


def group_by_day(jobs: Sequence[Any]) -> List[Tuple[Optional[date], List[Any]]]:
    """Jobs grouped by application date, newest day first, undated last."""
    groups: Dict[Optional[date], List[Any]] = {}
    for j in jobs:
        groups.setdefault(sg_date(j.created_at), []).append(j)
    dated = sorted((d for d in groups if d is not None), reverse=True)
    out = [(d, groups[d]) for d in dated]
    if None in groups:
        out.append((None, groups[None]))
    return out


def day_label(d: Optional[date], today: date) -> str:
    if d is None:
        return "No application date"
    if d == today:
        return f"Today, {d.strftime('%a %d %b')}"
    if d == today - timedelta(days=1):
        return f"Yesterday, {d.strftime('%a %d %b')}"
    year = f" {d.year}" if d.year != today.year else ""
    return f"{d.strftime('%a %d %b')}{year}"


def when_range(choice: str, today: date) -> Optional[Tuple[date, date]]:
    """Map the 'When' filter to an inclusive (from, to) range, or None for all time."""
    if choice == "Today":
        return today, today
    if choice == "Last 7 days":
        return today - timedelta(days=6), today
    if choice == "Last 30 days":
        return today - timedelta(days=29), today
    return None


def upcoming_items(jobs: Sequence[Any], events: Sequence[Any], today: date, days: int = 14) -> List[Dict[str, Any]]:
    """
    Job deadlines and event next-action deadlines falling in [today, today+days],
    soonest first. Each item: {"job", "date", "what"}.
    """
    by_id = {j.id: j for j in jobs}
    end = today + timedelta(days=days)
    items: List[Dict[str, Any]] = []
    for j in jobs:
        d = sg_date(j.deadline) if getattr(j, "deadline", None) else None
        if d and today <= d <= end:
            items.append({"job": j, "date": d, "what": "Application deadline"})
    for e in events:
        d = sg_date(e.action_deadline) if getattr(e, "action_deadline", None) else None
        job = by_id.get(e.job_id)
        if job and d and today <= d <= end:
            items.append({"job": job, "date": d, "what": e.next_action or e.title})
    items.sort(key=lambda i: i["date"])
    return items


DATABASE_TOOLS = {"list_applications", "get_stagnant_applications", "get_funnel_analytics", "get_job_timeline", "get_personal_profile"}
SEARCH_TOOLS = {"temporal_rag_search", "query_personal_profile"}


def source_tag(tool_results: Sequence[Dict[str, Any]], rag_chunks: Sequence[Any]) -> Tuple[str, str]:
    """
    (label, kind) describing where an answer came from, so the user can tell an exact
    database answer from a fuzzy search answer. kind: 'db' | 'search' | 'action' | ''.
    """
    names = [r.get("tool_name") for r in (tool_results or []) if r.get("tool_name")]
    if any(n in DATABASE_TOOLS for n in names):
        return "From your database", "db"
    if any(n in SEARCH_TOOLS for n in names):
        return "From search", "search"
    if names:
        return "Updated your tracker", "action"
    if rag_chunks:
        return "From search", "search"
    return "", ""
