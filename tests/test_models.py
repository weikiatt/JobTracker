import pytest
from datetime import datetime, timezone
from src.models import Job, TimelineEvent, JobStatus, EventType, get_current_utc


def test_job_model_creation():
    job = Job(
        title="Senior AI Engineer",
        company="Google",
        location="Mountain View, CA",
        salary_range="$180,000 - $240,000",
        skills=["Python", "TensorFlow", "RAG"],
        status=JobStatus.SAVED
    )
    assert job.id.startswith("job_")
    assert job.title == "Senior AI Engineer"
    assert job.company == "Google"
    assert job.status == JobStatus.SAVED
    assert len(job.skills) == 3

    d = job.to_dict()
    assert d["company"] == "Google"
    assert d["status"] == "Saved"
    assert "Python" in d["skills"]


def test_timeline_event_creation():
    now = get_current_utc()
    evt = TimelineEvent(
        job_id="job_123",
        event_time=now,
        event_type=EventType.TECHNICAL_INTERVIEW,
        title="Coding round with Senior Engineer",
        notes="Solved LeetCode Hard graph problem with BFS",
        next_action="Review System Design for Round 2",
        sentiment_score=4.5
    )
    assert evt.id.startswith("evt_")
    assert evt.job_id == "job_123"
    assert evt.event_type == EventType.TECHNICAL_INTERVIEW
    assert evt.sentiment_score == 4.5

