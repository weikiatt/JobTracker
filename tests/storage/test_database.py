import pytest
from datetime import datetime, timezone, timedelta
from pathlib import Path
import tempfile

from src.storage.database import Database
from src.models import Job, TimelineEvent, JobStatus, EventType, get_current_utc


@pytest.fixture
def temp_db(tmp_path):
    db_file = tmp_path / "test_jobs.db"
    return Database(db_path=db_file)


def test_job_crud(temp_db):
    job = Job(
        title="MLOps Architect",
        company="Anthropic",
        salary_range="$220k - $300k",
        skills=["Kubernetes", "Ray", "Python"]
    )
    saved = temp_db.save_job(job)
    assert saved.id == job.id

    # Retrieve
    retrieved = temp_db.get_job(job.id)
    assert retrieved is not None
    assert retrieved.company == "Anthropic"
    assert retrieved.title == "MLOps Architect"
    assert retrieved.status == JobStatus.SAVED

    # Find by name
    found = temp_db.find_job("Anthropic")
    assert found is not None
    assert found.id == job.id

    # Update status
    updated = temp_db.update_job_status(job.id, JobStatus.SCREENING, reason="Recruiter scheduled call")
    assert updated.status == JobStatus.SCREENING

    # Verify event was automatically logged
    events = temp_db.get_events_for_job(job.id)
    assert len(events) >= 1
    assert events[0].event_type == EventType.STATUS_UPDATE


def test_timeline_events(temp_db):
    job = Job(title="Backend Lead", company="Stripe")
    temp_db.save_job(job)

    now = get_current_utc()
    evt1 = TimelineEvent(
        job_id=job.id,
        event_time=now - timedelta(days=5),
        event_type=EventType.APPLICATION_SUBMITTED,
        title="Applied on company careers portal"
    )
    evt2 = TimelineEvent(
        job_id=job.id,
        event_time=now - timedelta(days=2),
        event_type=EventType.SCREENING_CALL,
        title="Phone screen with Recruiter Sarah",
        notes="Discussed compensation and team fit"
    )
    temp_db.add_event(evt1)
    temp_db.add_event(evt2)

    events = temp_db.get_events_for_job(job.id, reverse_chrono=False)
    assert len(events) == 2
    assert events[0].title == "Applied on company careers portal"
    assert events[1].title == "Phone screen with Recruiter Sarah"


def test_stagnant_jobs_detection(temp_db):
    now = get_current_utc()
    
    # Active job with old activity (20 days ago)
    old_job = Job(
        title="Data Engineer",
        company="Snowflake",
        status=JobStatus.APPLIED
    )
    temp_db.save_job(old_job)
    temp_db.add_event(TimelineEvent(
        job_id=old_job.id,
        event_time=now - timedelta(days=20),
        event_type=EventType.APPLICATION_SUBMITTED,
        title="Applied"
    ))

    # Active job with recent activity (2 days ago)
    recent_job = Job(
        title="Frontend Engineer",
        company="Vercel",
        status=JobStatus.APPLIED
    )
    temp_db.save_job(recent_job)
    temp_db.add_event(TimelineEvent(
        job_id=recent_job.id,
        event_time=now - timedelta(days=2),
        event_type=EventType.APPLICATION_SUBMITTED,
        title="Applied"
    ))

    stagnant = temp_db.get_stagnant_jobs(threshold_days=10)
    assert len(stagnant) == 1
    assert stagnant[0]["company"] == "Snowflake"
    assert stagnant[0]["days_inactive"] >= 19.9


def test_upcoming_action_events_filters_null_deadlines(temp_db):
    now = get_current_utc()
    job = Job(title="ML Engineer", company="Databricks", status=JobStatus.APPLIED)
    temp_db.save_job(job)

    temp_db.add_event(TimelineEvent(
        job_id=job.id,
        event_time=now,
        event_type=EventType.NOTE_LOGGED,
        title="No deadline note",
    ))
    temp_db.add_event(TimelineEvent(
        job_id=job.id,
        event_time=now,
        event_type=EventType.DEADLINE_REMINDER,
        title="Take-home due",
        action_deadline=now + timedelta(days=3),
    ))

    upcoming = temp_db.get_upcoming_action_events()
    assert len(upcoming) == 1
    assert upcoming[0].title == "Take-home due"


def test_funnel_metrics(temp_db):
    temp_db.save_job(Job(title="J1", company="C1", status=JobStatus.SAVED))
    temp_db.save_job(Job(title="J2", company="C2", status=JobStatus.APPLIED))
    temp_db.save_job(Job(title="J3", company="C3", status=JobStatus.TECHNICAL_INTERVIEW))
    temp_db.save_job(Job(title="J4", company="C4", status=JobStatus.OFFER))

    funnel = temp_db.get_application_funnel()
    assert funnel["total_jobs"] == 4
    assert funnel["applied_count"] == 3
    assert funnel["interviews_count"] == 2
    assert funnel["offers_count"] == 1
    assert funnel["offer_conversion_pct"] == 50.0


def test_langgraph_trace_persistence(temp_db):
    tid = temp_db.save_langgraph_trace(
        query="Summarize deadlines",
        final_answer="No imminent deadlines.",
        total_duration_ms=250.4,
        trace_steps=[
            {"step_id": 1, "node_name": "retrieve_context", "duration_ms": 50.0},
            {"step_id": 2, "node_name": "synthesize_answer", "duration_ms": 200.4}
        ],
        rag_chunks=[{"company": "Netflix", "score": 0.75}],
        session_id="test_trace_session"
    )
    assert tid is not None

    trace = temp_db.get_langgraph_trace(tid)
    assert trace is not None
    assert trace["query"] == "Summarize deadlines"
    assert trace["total_duration_ms"] == 250.4
    assert len(trace["trace_steps"]) == 2
    assert trace["trace_steps"][0]["node_name"] == "retrieve_context"

    traces = temp_db.get_langgraph_traces(session_id="test_trace_session")
    assert len(traces) == 1
    assert traces[0]["id"] == tid

