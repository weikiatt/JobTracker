"""
Text for the terminal (main.py and the interactive CLI).

Two kinds of helper live here:
  * tool_message(): turn the JSON text an MCP tool returns into one readable line.
  * *_markdown(): read-only views (funnel, stagnant, profile, list) printed by CLI commands.
    They only format data from the database; they never change anything.
"""

import json
from datetime import datetime

from src.agent import application_query
from src.models import ProfileCategory, fmt_date
from src.storage.database import Database


def tool_message(tool_output: str) -> str:
    """One readable line from an MCP tool's JSON output. Plain text passes through unchanged."""
    try:
        data = json.loads(tool_output)
    except (TypeError, ValueError):
        return str(tool_output)
    if not isinstance(data, dict):
        return str(tool_output)
    if data.get("status") == "error":
        return f"Error: {data.get('message', 'the tool reported an error')}"
    if data.get("google_calendar_url"):
        return (
            f"Calendar event created. Add it to Google Calendar: {data['google_calendar_url']} "
            f"(file: {data.get('ics_file_path', 'n/a')})"
        )
    return data.get("message") or str(tool_output)


def is_error(tool_output: str) -> bool:
    """True when an MCP tool reported an error or was not executed."""
    if str(tool_output).startswith(("NOT EXECUTED", "Error")):
        return True
    try:
        data = json.loads(tool_output)
    except (TypeError, ValueError):
        return False
    return isinstance(data, dict) and data.get("status") == "error"


def list_applications_markdown(db: Database, **filters) -> str:
    return application_query.to_markdown(application_query.query_applications(db, **filters))


def stagnant_markdown(db: Database, threshold_days: int = 14) -> str:
    stagnant = db.get_stagnant_jobs(threshold_days=threshold_days)
    if not stagnant:
        return f"No active applications have been stagnant for more than {threshold_days} days."
    lines = [f"**{len(stagnant)} application(s) needing attention (>{threshold_days} days inactive):**"]
    for item in stagnant:
        lines.append(
            f"- **{item['company']}** ({item['title']}) - Current Status: `{item['status']}`\n"
            f"  Last Activity: {fmt_date(datetime.fromisoformat(item['last_event_time']))} ({item['last_event_title']})"
        )
    return "\n".join(lines)


def funnel_markdown(db: Database) -> str:
    metrics = db.get_application_funnel()
    lines = [
        "**Job Application Funnel and Velocity Metrics:**",
        f"- **Total Jobs Tracked:** {metrics['total_jobs']}",
        f"- **Applied / Active:** {metrics['applied_count']}",
        f"- **Reached Interview Stages:** {metrics['interviews_count']} ({metrics['interview_conversion_pct']}% of applied)",
        f"- **Offers Received:** {metrics['offers_count']} ({metrics['offer_conversion_pct']}% of interviews)",
        "\n**Current Stage Breakdown:**",
    ]
    for stage, count in metrics["stage_distribution"].items():
        if count > 0:
            lines.append(f"  • {stage}: {count}")
    return "\n".join(lines)


def profile_markdown(db: Database, category: str = "") -> str:
    cat = None
    if category:
        for c in ProfileCategory:
            if c.value.lower() == category.lower() or c.name.lower() == category.lower():
                cat = c
                break
    entries = db.list_profile_entries(category=cat)
    if not entries:
        return "No personal profile information recorded yet. You can add facts anytime!"
    lines = [f"### Candidate Profile ({len(entries)} entries):"]
    for e in entries:
        tags_str = f" [Tags: {', '.join(e.tags)}]" if e.tags else ""
        lines.append(f"- **[{e.category.value}] {e.title}**{tags_str}:\n  {e.content}")
    return "\n".join(lines)
