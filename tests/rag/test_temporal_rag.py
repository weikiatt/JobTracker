import pytest
from datetime import datetime, timezone, timedelta
from src.storage.database import Database
from src.models import Job, TimelineEvent, JobStatus, EventType, get_current_utc
from src.rag.temporal_rag import TemporalRAGEngine


@pytest.fixture
def rag_with_data(tmp_path, fake_embeddings):
    db_file = tmp_path / "rag_test.db"
    db = Database(db_path=db_file)
    rag = TemporalRAGEngine(db=db)

    now = get_current_utc()

    # Job 1: Google
    job1 = Job(
        title="Staff Software Engineer",
        company="Google",
        location="Remote",
        salary_range="$250,000 - $320,000",
        skills=["Distributed Systems", "Go", "C++"]
    )
    db.save_job(job1)

    # Old event for Google (45 days ago)
    db.add_event(TimelineEvent(
        job_id=job1.id,
        event_time=now - timedelta(days=45),
        event_type=EventType.SCREENING_CALL,
        title="Google Initial Screening",
        notes="HR phone call about salary expectations."
    ))

    # Recent event for Google (1 day ago)
    db.add_event(TimelineEvent(
        job_id=job1.id,
        event_time=now - timedelta(days=1),
        event_type=EventType.TECHNICAL_INTERVIEW,
        title="Google System Design Final Round",
        notes="Designed globally distributed rate limiter. Great feedback from Principal Engineer."
    ))

    # Job 2: Stripe
    job2 = Job(
        title="AI Research Lead",
        company="Stripe",
        salary_range="$220,000",
        skills=["Python", "LLMs", "RAG"]
    )
    db.save_job(job2)
    db.add_event(TimelineEvent(
        job_id=job2.id,
        event_time=now - timedelta(days=7),
        event_type=EventType.APPLICATION_SUBMITTED,
        title="Applied to Stripe AI Lead",
        notes="Submitted resume with cover letter."
    ))

    return rag, db, job1, job2


def test_recency_decay_scoring(rag_with_data):
    rag, db, job1, job2 = rag_with_data

    # Query asking for "latest status or update on Google"
    results = rag.retrieve(query="latest update on Google interview", job_id=job1.id, top_k=5)
    assert len(results) >= 2

    # The recent system design round (1 day ago) must rank ABOVE the old screening (45 days ago)
    top_chunk = results[0]
    assert "System Design" in top_chunk.text
    assert top_chunk.temporal_score > results[-1].temporal_score


def test_time_window_filtering(rag_with_data):
    rag, db, job1, job2 = rag_with_data

    # Query with "this week" intent
    results = rag.retrieve(query="interviews this week", top_k=5)
    assert len(results) > 0

    # Chunks from within the week should have high temporal scores.
    # Labels are absolute Singapore dates (dd/mm/yyyy), not relative words.
    import re
    assert all(re.match(r"\d{2}/\d{2}/\d{4}", c.relative_time_str) for c in results)
    recent_chunks = [c for c in results if c.temporal_score >= 0.5]
    assert len(recent_chunks) > 0


def test_format_temporal_context(rag_with_data):
    rag, db, job1, job2 = rag_with_data
    results = rag.retrieve(query="Google", top_k=3)
    formatted = rag.format_temporal_context(results)

    assert "RELEVANT APPLICATION TIMELINE CONTEXT" in formatted
    assert "Google" in formatted
    assert "Timestamp:" in formatted


def test_month_intent_ignores_modal_may_and_uses_sg_tz(tmp_path):
    from src.models import SG_TZ
    rag = TemporalRAGEngine(db=Database(db_path=tmp_path / "intent.db"))

    # Modal verb "may" and substring "maybe" must not trigger a May date window
    assert rag._detect_temporal_intent("Which jobs may need a follow-up?")["start_date"] is None
    assert rag._detect_temporal_intent("Maybe Stripe replied")["start_date"] is None

    # Actual month references must set a Singapore-time [May 1, Jun 1) window in UTC
    for q in ("jobs I applied to in may 2026", "May 2026 interviews", "applications in October 2026"):
        intent = rag._detect_temporal_intent(q)
        assert intent["start_date"] is not None
        assert intent["end_date"] > intent["start_date"]
        assert intent["start_date"].astimezone(SG_TZ).day == 1
        assert intent["start_date"].astimezone(SG_TZ).hour == 0


def test_metadata_filtering_by_skills_salary_and_location(rag_with_data):
    from src.rag.temporal_rag import parse_salary_bounds
    rag, db, job1, job2 = rag_with_data

    assert parse_salary_bounds("$180k - $240k") == (180000, 240000)
    assert parse_salary_bounds("SGD 6,300 - 8,000 Monthly") == (75600, 96000)
    assert parse_salary_bounds("Not specified") == (0, 0)

    # Filter by skill "RAG" -> only Stripe (job2) has RAG
    rag_hits = rag.retrieve(query="engineer", skills=["RAG"], top_k=5)
    assert rag_hits and all(c.company == "Stripe" for c in rag_hits)

    # Filter by min_salary=300000 -> only Google ($250k - $320k) qualifies
    sal_hits = rag.retrieve(query="engineer", min_salary=300000, top_k=5)
    assert sal_hits and all(c.company == "Google" for c in sal_hits)

    # Filter by location="Remote" -> matches Remote jobs; "Singapore" -> empty
    loc_hits = rag.retrieve(query="engineer", location="Remote", top_k=5)
    assert loc_hits
    assert rag.retrieve(query="engineer", location="Singapore", top_k=5) == []

