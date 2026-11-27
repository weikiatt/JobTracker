"""Deterministic, isolated golden dataset and seeded workspace for evaluations."""

from datetime import timedelta
from pathlib import Path
from typing import Tuple, Dict, Any

from src.models import (
    Job, TimelineEvent, JobStatus, EventType,
    ProfileEntry, ProfileCategory, get_current_utc,
)
from src.storage.database import Database
from src.rag.temporal_rag import TemporalRAGEngine
from src.rag.personal_rag import PersonalRAGEngine


def seed_eval_workspace(tmp_dir: Path) -> Tuple[Database, TemporalRAGEngine, PersonalRAGEngine, Dict[str, Any]]:
    """
    Create an isolated SQLite DB + Chroma indexes in `tmp_dir` with deterministic
    jobs, timeline events, and profile facts. Never touches the user's live DB.
    """
    db = Database(db_path=tmp_dir / "eval_tracker.db")
    temporal_rag = TemporalRAGEngine(db=db)
    personal_rag = PersonalRAGEngine(db=db)
    now = get_current_utc()

    # 1. Multi-event job: old screening (45d ago) + recent final round (1d ago)
    google = Job(
        title="Staff AI Engineer",
        company="Google",
        location="Singapore",
        salary_range="SGD 180k - 240k",
        skills=["Python", "Distributed Systems", "LLM Agents"],
        status=JobStatus.FINAL_ROUND,
        description="Build multi-agent evaluation and retrieval pipelines at scale.",
        created_at=now - timedelta(days=50),
        updated_at=now - timedelta(days=1),
    )
    db.save_job(google)
    db.add_event(TimelineEvent(
        job_id=google.id,
        event_time=now - timedelta(days=45),
        event_type=EventType.SCREENING_CALL,
        title="Google Initial Recruiter Screen",
        notes="Discussed compensation band and relocation timeline.",
    ))
    db.add_event(TimelineEvent(
        job_id=google.id,
        event_time=now - timedelta(days=1),
        event_type=EventType.TECHNICAL_INTERVIEW,
        title="Google System Design Final Round",
        notes="Designed distributed rate limiter and RAG eval pipeline. Strong feedback.",
        next_action="Send thank-you note to hiring manager",
        action_deadline=now + timedelta(days=2),
    ))

    # 2. Stagnant job (> 20 days without activity)
    stripe = Job(
        title="Applied AI Lead",
        company="Stripe",
        location="Remote",
        salary_range="$220k",
        skills=["Python", "RAG", "LangGraph"],
        status=JobStatus.APPLIED,
        description="Productionize LLM workflows for payments risk.",
        created_at=now - timedelta(days=25),
        updated_at=now - timedelta(days=22),
    )
    db.save_job(stripe)
    db.add_event(TimelineEvent(
        job_id=stripe.id,
        event_time=now - timedelta(days=22),
        event_type=EventType.APPLICATION_SUBMITTED,
        title="Submitted Stripe Application",
        notes="Referred by former colleague.",
    ))

    # 3. Multi-role company (two distinct roles at Acme Corp)
    acme_ml = Job(
        title="ML Platform Engineer",
        company="Acme Corp",
        location="Singapore",
        skills=["Kubernetes", "PyTorch", "vLLM"],
        status=JobStatus.OFFER,
        created_at=now - timedelta(days=14),
        updated_at=now - timedelta(days=2),
    )
    acme_fe = Job(
        title="Frontend Engineer",
        company="Acme Corp",
        location="Singapore",
        skills=["TypeScript", "React"],
        status=JobStatus.SAVED,
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
    )
    db.save_job(acme_ml)
    db.save_job(acme_fe)
    db.add_event(TimelineEvent(
        job_id=acme_ml.id,
        event_time=now - timedelta(days=2),
        event_type=EventType.OFFER_RECEIVED,
        title="Acme ML Platform Offer",
        notes="Received verbal offer for ML Platform Engineer role.",
    ))

    # 4. Personal profile facts (saved to DB directly, then indexed once)
    for cat, title, content, tags in [
        (
            ProfileCategory.EXPERIENCE,
            "Built Production RAG & Eval Platform",
            "Led architecture of a hybrid BM25+dense RAG system with automated Hit@K and faithfulness evals.",
            ["rag", "evals", "python"],
        ),
        (
            ProfileCategory.SKILL,
            "Core AI Engineering Stack",
            "Python, LangGraph, Gemini, Anthropic Claude, ChromaDB, SQLite, Pytest.",
            ["skills", "ai"],
        ),
        (
            ProfileCategory.STAR_STORY,
            "Latency Reduction STAR Story",
            "Cut p95 RAG retrieval latency by 60% by replacing per-query reindexing with hash-based reconciliation.",
            ["star", "performance"],
        ),
        (
            ProfileCategory.PREFERENCE,
            "Target Roles & Location",
            "Targeting Senior/Staff AI Engineer roles in Singapore or remote.",
            ["preference"],
        ),
    ]:
        db.save_profile_entry(ProfileEntry(category=cat, title=title, content=content, tags=tags))

    temporal_rag.reindex()
    personal_rag.reindex()

    ids = {
        "google_id": google.id,
        "stripe_id": stripe.id,
        "acme_ml_id": acme_ml.id,
        "acme_fe_id": acme_fe.id,
    }
    return db, temporal_rag, personal_rag, ids


RETRIEVAL_CASES = [
    {
        "id": "ret_latest_google",
        "engine": "temporal",
        "query": "latest update on Google interview",
        "expected_substrings": ["System Design", "Google"],
        "must_rank_first": "System Design",
        "description": "Recency decay ranks 1-day-old final round above 45-day-old screening.",
    },
    {
        "id": "ret_may_word_boundary",
        "engine": "temporal",
        "query": "which jobs may need a follow-up?",
        "expected_substrings": ["Google", "Stripe"],
        "description": "Word 'may' must not trigger a May calendar month filter.",
    },
    {
        "id": "ret_this_week",
        "engine": "temporal",
        "query": "interviews or offers this week",
        "expected_substrings": ["Google", "Acme"],
        "description": "Time-window intent surfaces events from the past 7 days.",
    },
    {
        "id": "ret_semantic_agents",
        "engine": "temporal",
        "query": "roles mentioning LLM agents or LangGraph",
        "expected_substrings": ["Google", "Stripe"],
        "description": "Semantic search matches job skills and descriptions.",
    },
    {
        "id": "ret_profile_rag_evals",
        "engine": "personal",
        "query": "RAG evaluation and retrieval experience",
        "expected_substrings": ["RAG", "Hit@K"],
        "description": "Personal RAG retrieves matching experience block.",
    },
    {
        "id": "ret_profile_star_latency",
        "engine": "personal",
        "query": "STAR story about reducing latency",
        "expected_substrings": ["60%", "latency"],
        "description": "Personal RAG retrieves STAR performance story.",
    },
]

ROUTING_CASES = [
    {
        "id": "route_list_applied",
        "query": "List all my Applied jobs",
        "expected_tools": ["list_applications"],
        "expected_retrieval": [],
        "description": "Exact status list uses SQL list_applications, not RAG.",
    },
    {
        "id": "route_stagnant",
        "query": "Which applications have gone stale with no activity?",
        "expected_tools": ["get_stagnant_applications"],
        "expected_retrieval": [],
        "description": "Stale job check routes to get_stagnant_applications.",
    },
    {
        "id": "route_funnel",
        "query": "Show my application funnel conversion rates",
        "expected_tools": ["get_funnel_analytics"],
        "expected_retrieval": [],
        "description": "Funnel metrics route to get_funnel_analytics.",
    },
    {
        "id": "route_timeline_rag",
        "query": "What happened in my latest Google system design interview?",
        "expected_tools": [],
        "expected_retrieval": ["timeline"],
        "description": "Fuzzy/recency interview question routes to timeline RAG.",
    },
    {
        "id": "route_profile_fit",
        "query": "Which of my skills and STAR stories fit an AI Engineer role?",
        "expected_tools": [],
        "expected_retrieval": ["profile"],
        "description": "Candidate background question routes to profile RAG.",
    },
]

E2E_CASES = [
    {
        "id": "e2e_google_latest",
        "query": "What is the latest update on my Google application?",
        "expected_substrings": ["Google", "System Design"],
        "forbidden_substrings": ["OpenAI", "Meta"],
        "description": "Synthesizes latest Google interview accurately without fabricating companies.",
    },
    {
        "id": "e2e_stagnant_stripe",
        "query": "Which applications are stagnant for more than 14 days?",
        "expected_substrings": ["Stripe"],
        "forbidden_substrings": ["Google"],
        "description": "Identifies Stripe (22d old) as stagnant and excludes active Google (1d old).",
    },
    {
        "id": "e2e_profile_story",
        "query": "Summarize my STAR story about reducing latency.",
        "expected_substrings": ["60%"],
        "forbidden_substrings": ["Google"],
        "description": "Answers groundedly from Personal RAG without mixing unrelated jobs.",
    },
]
