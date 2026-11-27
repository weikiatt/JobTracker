"""
The one implementation of "list my applications".

Both the MCP tool (JSON for the router and external MCP clients) and the agent tool
(markdown for the reply step and offline mode) call `query_applications`, so a new
filter or a validation rule only has to be added here. The two callers differ only in
how they print the result.
"""

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

from src.storage.database import Database
from src.models import Job, JobStatus, fmt_date, to_sg

SORT_NEWEST = "newest"
SORT_OLDEST = "oldest"


@dataclass
class ApplicationResult:
    jobs: List[Job] = field(default_factory=list)
    filters: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    valid_statuses: Optional[List[str]] = None


def parse_status(value: str) -> Optional[JobStatus]:
    """Match a status by display value or enum name, ignoring case. None if unknown."""
    v = (value or "").strip().lower()
    for s in JobStatus:
        if s.value.lower() == v or s.name.lower() == v:
            return s
    return None


def parse_day(value: str) -> Tuple[Optional[date], Optional[str]]:
    """'YYYY-MM-DD' -> (date, None); blank -> (None, None); bad -> (None, message)."""
    if not value or not value.strip():
        return None, None
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date(), None
    except ValueError:
        return None, f"'{value}' is not a valid date; use YYYY-MM-DD."


def query_applications(
    db: Database,
    status: str = "",
    search: str = "",
    limit: int = 0,
    date_from: str = "",
    date_to: str = "",
    company: str = "",
    title: str = "",
    sort: str = "",
) -> ApplicationResult:
    """
    Validate the filters and query the database. Never guesses: an unknown status,
    a malformed date or an impossible date range returns an error instead of being
    ignored, so a filter can't silently turn into "return everything".
    """
    filters = {
        "status": status, "search": search, "company": company, "title": title,
        "date_from": date_from, "date_to": date_to, "sort": sort or SORT_NEWEST,
        "limit": limit,
    }
    result = ApplicationResult(filters=filters)

    job_status = None
    if status:
        job_status = parse_status(status)
        if job_status is None:
            result.error = f"Unknown status '{status}'."
            result.valid_statuses = [s.value for s in JobStatus]
            return result

    d_from, err_from = parse_day(date_from)
    d_to, err_to = parse_day(date_to)
    if err_from or err_to:
        result.error = err_from or err_to
        return result
    if d_from and d_to and d_from > d_to:
        result.error = f"date_from ({d_from}) is after date_to ({d_to})."
        return result

    sort_key = (sort or SORT_NEWEST).strip().lower()
    if sort_key not in (SORT_NEWEST, SORT_OLDEST):
        result.error = f"Unknown sort '{sort}'. Use '{SORT_NEWEST}' or '{SORT_OLDEST}'."
        return result

    try:
        limit_n = max(0, int(limit or 0))
    except (TypeError, ValueError):
        result.error = f"limit must be a whole number, got '{limit}'."
        return result

    result.jobs = db.list_jobs(
        status=job_status,
        search=search or None,
        limit=limit_n or None,
        date_from=d_from,
        date_to=d_to,
        company=company or None,
        title=title or None,
        oldest_first=(sort_key == SORT_OLDEST),
    )
    return result


def _applied_date(job: Job) -> str:
    return "undated" if job.created_at.year <= 1970 else to_sg(job.created_at).date().isoformat()


def to_json(result: ApplicationResult) -> str:
    """Structured output for the MCP tool."""
    if result.error:
        payload: Dict[str, Any] = {"status": "error", "message": result.error}
        if result.valid_statuses:
            payload["valid_statuses"] = result.valid_statuses
        return json.dumps(payload)
    return json.dumps({
        "source": "database",
        "filters": result.filters,
        "count": len(result.jobs),
        "jobs": [dict(j.to_dict(), applied_date=_applied_date(j)) for j in result.jobs],
    }, indent=2)


def to_markdown(result: ApplicationResult) -> str:
    """Readable output for the chat reply and offline mode."""
    if result.error:
        hint = f" Valid statuses: {', '.join(result.valid_statuses)}." if result.valid_statuses else ""
        return f"Error: {result.error}{hint}"
    if not result.jobs:
        return "No jobs found in the database matching your criteria."

    order = "oldest first" if result.filters.get("sort") == SORT_OLDEST else "newest first"
    lines = [f"Found {len(result.jobs)} job application(s) in the database, {order}:"]
    for j in result.jobs:
        applied = "undated" if j.created_at.year <= 1970 else fmt_date(j.created_at)
        deadline = f" | Deadline: {fmt_date(j.deadline)}" if j.deadline else ""
        lines.append(
            f"- **{j.company}** - {j.title} [`{j.status.value}`] "
            f"(Applied: {applied}, Salary: {j.salary_range}{deadline}) [ID: `{j.id}`]"
        )
    return "\n".join(lines)
