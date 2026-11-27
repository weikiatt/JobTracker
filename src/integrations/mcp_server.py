"""
Google Model Context Protocol (MCP) Server for Personal Job Application Agent.
Allows any MCP Client (Antigravity IDE, Cursor, Claude, Google Cloud Agents)
to interact with the job tracker and Time-Series RAG engine via standard JSON-RPC.
"""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datetime import datetime, timezone
from typing import Optional
import json

from mcp.server.mcpserver import MCPServer
from src.agent import application_query
from src.storage.database import Database
from src.models import (
    Job, TimelineEvent, JobStatus, EventType, get_current_utc,
    ProfileCategory
)
from src.rag.temporal_rag import TemporalRAGEngine
from src.rag.personal_rag import PersonalRAGEngine
from src.integrations.google_tools import GoogleToolsBridge
from src.integrations.sheets_sync import GoogleSheetsSyncEngine


def _match_enum(enum_cls, value: str):
    """Match an enum member by display value or name (case-insensitive), or None."""
    v = (value or "").strip().lower()
    for member in enum_cls:
        if member.value.lower() == v or member.name.lower() == v:
            return member
    return None


def _parse_iso_dt(value: str, field: str) -> tuple[Optional[datetime], Optional[str]]:
    """Parse an optional ISO-8601 date/datetime string; blank -> (None, None), bad -> (None, error)."""
    if not value or not value.strip():
        return None, None
    try:
        dt = datetime.fromisoformat(value.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt, None
    except ValueError:
        return None, f"Invalid {field} '{value}'; use ISO format (e.g. YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ)."


def create_job_mcp_server(db: Optional[Database] = None) -> MCPServer:
    server = MCPServer("personal-job-agent-mcp")
    db = db or Database()
    rag = TemporalRAGEngine(db=db)
    personal_rag = PersonalRAGEngine(db=db)
    sheets_sync = GoogleSheetsSyncEngine(db=db)

    def _reindex(job_id: str) -> None:
        """Mirror one job into the search index. An index error never fails the save."""
        try:
            rag.reindex([job_id])
        except Exception:
            logging.getLogger(__name__).exception("Index update failed for job %s", job_id)

    @server.tool(
        name="save_job",
        description="Save or update a job application listing (company, title, salary, location, description, skills, url, deadline)."
    )
    def save_job(
        title: str,
        company: str,
        location: str = "Remote",
        salary_range: str = "Not specified",
        description: str = "",
        skills: str = "",
        job_url: str = "",
        deadline: str = ""
    ) -> str:
        deadline_dt, err = _parse_iso_dt(deadline, "deadline")
        if err:
            return json.dumps({"status": "error", "message": err})

        skills_list = [s.strip() for s in skills.split(",") if s.strip()] if skills else []

        enrichment_source = "manual"
        if not description.strip():
            from src.integrations.job_enricher import enrich_job
            enriched = enrich_job(
                company=company,
                title=title,
                location=location,
                job_url=job_url,
                existing_description=description,
                existing_salary=salary_range,
                existing_skills=skills_list,
            )
            description = enriched["description"] or description
            salary_range = enriched["salary_range"] or salary_range
            skills_list = enriched["skills"] or skills_list
            location = enriched["location"] or location
            enrichment_source = enriched.get("source", "none")

        job = Job(
            title=title,
            company=company,
            location=location,
            salary_range=salary_range,
            description=description,
            skills=skills_list,
            job_url=job_url or None,
            deadline=deadline_dt,
            status=JobStatus.SAVED
        )
        saved = db.save_job(job)

        # Log creation event
        evt = TimelineEvent(
            job_id=saved.id,
            event_type=EventType.JOB_SAVED,
            title=f"Saved job: {title} at {company}",
            notes=f"Initial record saved. Salary: {salary_range}, Location: {location}."
        )
        db.add_event(evt)
        _reindex(saved.id)

        # Push to Google Sheets (if configured)
        sheets_res = sheets_sync.push_new_job(company=company, title=title, status="Saved", job_url=job_url)

        return json.dumps({
            "status": "success",
            "message": f"Saved job {title} at {company}",
            "enrichment_source": enrichment_source,
            "job": saved.to_dict(),
            "google_sheets_sync": sheets_res
        }, indent=2)

    @server.tool(
        name="update_job_status",
        description="Update the status of a job (e.g. Applied, Screening, Technical Interview, Offer, Rejected)."
    )
    def update_job_status(job_id_or_company: str, new_status: str, reason: str = "") -> str:
        job = db.find_job(job_id_or_company)
        if not job:
            return json.dumps({"status": "error", "message": f"Job '{job_id_or_company}' not found."})

        target_status = _match_enum(JobStatus, new_status)
        if not target_status:
            valid_statuses = [s.value for s in JobStatus]
            return json.dumps({
                "status": "error",
                "message": f"Invalid status '{new_status}'. Valid choices: {valid_statuses}"
            })

        updated = db.update_job_status(job.id, target_status, reason=reason)
        _reindex(job.id)

        # Push status update to Google Sheets
        sheets_res = sheets_sync.push_status_update(
            company=job.company, new_status=target_status.value, notes=reason, title=job.title
        )

        return json.dumps({
            "status": "success",
            "message": f"Updated status to {target_status.value} for {job.company}",
            "job": updated.to_dict() if updated else None,
            "google_sheets_sync": sheets_res
        }, indent=2)

    @server.tool(
        name="log_timeline_event",
        description="Log a time-series event (screening, interview notes, email update, offer, rejection, follow-up)."
    )
    def log_timeline_event(
        job_id_or_company: str,
        event_type: str,
        title: str,
        notes: str = "",
        event_time_iso: str = "",
        next_action: str = "",
        action_deadline_iso: str = "",
        sentiment_score: float = 0.0
    ) -> str:
        job = db.find_job(job_id_or_company)
        if not job:
            return json.dumps({"status": "error", "message": f"Job '{job_id_or_company}' not found."})

        evt_time, err = _parse_iso_dt(event_time_iso, "event_time_iso")
        if err:
            return json.dumps({"status": "error", "message": err})
        action_deadline_dt, err = _parse_iso_dt(action_deadline_iso, "action_deadline_iso")
        if err:
            return json.dumps({"status": "error", "message": err})
        evt_time = evt_time or get_current_utc()

        if event_type and event_type.strip():
            matched_evt_type = _match_enum(EventType, event_type)
            if not matched_evt_type:
                return json.dumps({
                    "status": "error",
                    "message": f"Invalid event_type '{event_type}'. Valid choices: {[e.value for e in EventType]}"
                })
        else:
            matched_evt_type = EventType.NOTE_LOGGED

        evt = TimelineEvent(
            job_id=job.id,
            event_time=evt_time,
            event_type=matched_evt_type,
            title=title,
            notes=notes,
            next_action=next_action or None,
            action_deadline=action_deadline_dt,
            sentiment_score=sentiment_score if sentiment_score > 0 else None
        )
        saved_evt = db.add_event(evt)
        _reindex(job.id)
        return json.dumps({
            "status": "success",
            "message": f"Logged timeline event for {job.company}",
            "event": saved_evt.to_dict()
        }, indent=2)

    @server.tool(
        name="temporal_rag_search",
        description="Semantic (fuzzy) search over job text and timeline notes with optional metadata filters (skills, location, status, min_salary). NEVER use it for lists, counts, dates or statuses: use list_applications for those."
    )
    def temporal_rag_search(
        query: str,
        job_id_or_company: str = "",
        top_k: int = 8,
        recency_weight: float = 0.35,
        skills: str = "",
        location: str = "",
        status: str = "",
        min_salary: int = 0,
    ) -> str:
        target_job_id = None
        if job_id_or_company:
            job = db.find_job(job_id_or_company)
            if job:
                target_job_id = job.id

        skills_list = [s.strip() for s in skills.split(",") if s.strip()] if skills else None
        chunks = rag.retrieve(
            query=query,
            job_id=target_job_id,
            top_k=top_k,
            recency_weight=recency_weight,
            skills=skills_list,
            location=location or None,
            status=status or None,
            min_salary=min_salary if min_salary and min_salary > 0 else None,
        )
        results = [
            {
                "chunk_id": c.chunk_id,
                "company": c.company,
                "job_title": c.job_title,
                "event_type": c.event_type,
                "timestamp": c.timestamp.isoformat(),
                "relative_time": c.relative_time_str,
                "score": c.score,
                "semantic_score": c.semantic_score,
                "temporal_score": c.temporal_score,
                "text": c.text
            }
            for c in chunks
        ]
        context_str = rag.format_temporal_context(chunks)
        status = getattr(rag, "last_status", {}) or {}
        note = None
        if not chunks:
            note = "No matches in the search index. This does not mean there are no records; use list_applications."
        elif status.get("stale"):
            note = "Search index differs from the database and may be out of date; use list_applications for exact results."
        return json.dumps({
            "query": query,
            "index_status": status,
            "note": note,
            "retrieved_count": len(chunks),
            "chunks": results,
            "formatted_context": context_str
        }, indent=2)

    @server.tool(
        name="get_job_timeline",
        description="Retrieve the complete chronological event timeline for a specific job."
    )
    def get_job_timeline(job_id_or_company: str) -> str:
        job = db.find_job(job_id_or_company)
        if not job:
            return json.dumps({"status": "error", "message": f"Job '{job_id_or_company}' not found."})

        events = db.get_events_for_job(job.id, reverse_chrono=False)
        return json.dumps({
            "job": job.to_dict(),
            "timeline_events": [e.to_dict() for e in events]
        }, indent=2)

    @server.tool(
        name="list_applications",
        description=(
            "EXACT database query for lists, counts, dates and statuses of job applications. "
            "Filters (all optional, combine freely): "
            "date_from/date_to = inclusive YYYY-MM-DD in Singapore time ('applied on 13 Nov' means both set to that day; "
            "'last week' or 'this month' means a range); "
            "status = Saved, Applied, Screening, Technical Interview, Take-Home Task, Final Round, Offer, Rejected, Withdrawn or Ghosted; "
            "company and title = name contains; search = free text over title, company and notes; "
            "sort = 'newest' (default) or 'oldest'; limit = max rows ('my 10 latest' means limit 10). "
            "The result has a count, so use it for 'how many' questions. "
            "Only a zero-row result here means there are no matching applications."
        )
    )
    def list_applications(
        status: str = "", search: str = "", limit: int = 0,
        date_from: str = "", date_to: str = "", company: str = "",
        title: str = "", sort: str = ""
    ) -> str:
        return application_query.to_json(application_query.query_applications(
            db, status=status, search=search, limit=limit, date_from=date_from,
            date_to=date_to, company=company, title=title, sort=sort,
        ))

    @server.tool(
        name="get_stagnant_applications",
        description="Find active job applications that have had no events or updates in the last N days."
    )
    def get_stagnant_applications(threshold_days: int = 14) -> str:
        stagnant = db.get_stagnant_jobs(threshold_days=threshold_days)
        return json.dumps({
            "threshold_days": threshold_days,
            "count": len(stagnant),
            "stagnant_jobs": stagnant
        }, indent=2)

    @server.tool(
        name="get_funnel_analytics",
        description="Get application funnel conversion statistics (total jobs, stage distribution, conversion rates)."
    )
    def get_funnel_analytics() -> str:
        funnel = db.get_application_funnel()
        return json.dumps(funnel, indent=2)

    @server.tool(
        name="sync_calendar_reminder",
        description="Generate a Google Calendar compatible invite and reminder (.ics) for an upcoming interview or deadline."
    )
    def sync_calendar_reminder(
        summary: str,
        start_time_iso: str,
        duration_minutes: int = 60,
        location: str = "Google Meet",
        description: str = ""
    ) -> str:
        start_dt, err = _parse_iso_dt(start_time_iso, "start_time_iso")
        if err or start_dt is None:
            return json.dumps({"status": "error", "message": err or "start_time_iso is required."})

        res = GoogleToolsBridge.generate_calendar_invite(
            summary=summary,
            start_time=start_dt,
            duration_minutes=duration_minutes,
            description=description,
            location=location
        )
        return json.dumps(res, indent=2)

    @server.tool(
        name="save_personal_fact",
        description="Save personal background information (Bio, Work Experience, Skills, Education, Projects, Preferences, STAR Stories) to the personal RAG database."
    )
    def save_personal_fact(
        category: str,
        title: str,
        content: str,
        tags: str = ""
    ) -> str:
        cat = _match_enum(ProfileCategory, category)
        if not cat:
            return json.dumps({
                "status": "error",
                "message": f"Invalid category '{category}'. Valid choices: {[c.value for c in ProfileCategory]}"
            })
        tags_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
        saved = personal_rag.add_fact(category=cat, title=title, content=content, tags=tags_list)
        return json.dumps({
            "status": "success",
            "message": f"Saved personal background info: {title}",
            "entry": saved.to_dict()
        }, indent=2)

    @server.tool(
        name="query_personal_profile",
        description="Search personal candidate profile facts and background using semantic retrieval."
    )
    def query_personal_profile(query: str, top_k: int = 4) -> str:
        retrieved = personal_rag.retrieve(query=query, top_k=top_k)
        items = [
            {
                "id": entry.id,
                "category": entry.category.value,
                "title": entry.title,
                "content": entry.content,
                "tags": entry.tags,
                "relevance_score": score
            }
            for entry, score in retrieved
        ]
        return json.dumps({
            "query": query,
            "retrieved_count": len(items),
            "results": items,
            "formatted_context": personal_rag.format_profile_context(retrieved)
        }, indent=2)

    @server.tool(
        name="get_personal_profile",
        description="Retrieve all personal profile entries and candidate facts."
    )
    def get_personal_profile(category: str = "") -> str:
        cat = None
        if category and category.strip():
            cat = _match_enum(ProfileCategory, category)
            if not cat:
                return json.dumps({
                    "status": "error",
                    "message": f"Invalid category '{category}'. Valid choices: {[c.value for c in ProfileCategory]}"
                })
        entries = db.list_profile_entries(category=cat)
        return json.dumps({
            "count": len(entries),
            "entries": [e.to_dict() for e in entries]
        }, indent=2)

    @server.tool(
        name="sync_google_sheets",
        description="Trigger live synchronization with Google Sheets to pull latest applications or update pipeline."
    )
    def sync_google_sheets() -> str:
        res = sheets_sync.pull_sync()
        return json.dumps(res, indent=2)

    return server


if __name__ == "__main__":
    server = create_job_mcp_server()
    print("Starting Personal Job Agent MCP Server over stdio...")
    server.run(transport="stdio")

