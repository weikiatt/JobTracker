import pytest
from src.storage.database import Database
from src.models import ProfileCategory, ProfileEntry
from src.rag.personal_rag import PersonalRAGEngine
from src.agent.agent import JobAgent


@pytest.fixture
def personal_rag_fixture(tmp_path, fake_embeddings):
    db_file = tmp_path / "test_personal.db"
    db = Database(db_path=db_file)
    rag = PersonalRAGEngine(db=db)
    return rag, db


def test_add_and_list_profile_facts(personal_rag_fixture):
    rag, db = personal_rag_fixture

    fact1 = rag.add_fact(
        category=ProfileCategory.BIO,
        title="Senior AI Engineer Summary",
        content="AI Engineer with 7 years of experience specializing in Agentic workflows, LLMs, and RAG systems.",
        tags=["ai", "bio", "llm"]
    )
    assert fact1.id.startswith("prof_")
    assert fact1.title == "Senior AI Engineer Summary"

    fact2 = rag.add_fact(
        category=ProfileCategory.SKILL,
        title="Core Tech Stack",
        content="Proficient in Python, PyTorch, LangChain, PostgreSQL, FastMCP, and Docker.",
        tags=["python", "skills"]
    )
    assert fact2.id.startswith("prof_")

    entries = db.list_profile_entries()
    assert len(entries) == 2


def test_personal_rag_semantic_retrieval(personal_rag_fixture):
    rag, db = personal_rag_fixture

    # Add Kubernetes experience
    rag.add_fact(
        category=ProfileCategory.EXPERIENCE,
        title="Cloud Infrastructure at TechCorp",
        content="Architected multi-region Kubernetes clusters handling 50k requests per second with Helm and ArgoCD.",
        tags=["k8s", "infra"]
    )

    # Add Frontend project
    rag.add_fact(
        category=ProfileCategory.PROJECT,
        title="React Mobile App",
        content="Built a mobile-first dashboard with React Native and Tailwind CSS for 100k active users.",
        tags=["react", "frontend"]
    )

    # Query for Kubernetes
    results = rag.retrieve(query="Kubernetes cluster architecture", top_k=2)
    assert len(results) > 0
    top_entry, top_score = results[0]
    assert "Kubernetes" in top_entry.content
    assert top_score > 0.5


def test_resume_import_auto_chunking(personal_rag_fixture):
    rag, db = personal_rag_fixture

    resume_text = """
    Professional Summary
    Senior Software Engineer with deep expertise in backend systems and real-time data pipelines.

    Technical Skills & Languages
    Languages: Python, Go, SQL. Frameworks: FastAPI, Docker, Kubernetes, Apache Kafka.

    Work Experience
    Lead Backend Engineer at FinTech Global: Designed high-frequency ledger processing engine with sub-10ms latency.
    """
    count = rag.import_resume_text(resume_text)
    assert count >= 3

    entries = db.list_profile_entries()
    assert len(entries) >= 3


def test_agent_with_personal_context(tmp_path):
    db_file = tmp_path / "test_agent_personal.db"
    db = Database(db_path=db_file)
    agent = JobAgent(db=db)

    # Save a personal preference
    agent.run_tool(
        "save_personal_fact",
        category="Preferences & Goals",
        title="Compensation & Remote Preference",
        content="Targeting Staff or Principal level roles with minimum total compensation of $220,000, 100% remote.",
        tags="salary,remote"
    )

    # The saved fact is retrievable as context for the reply step (no API call needed)
    results = agent.personal_rag.retrieve(query="What is my target salary and remote preference?", top_k=3)
    context = agent.personal_rag.format_profile_context(results)
    assert "220,000" in context or "remote" in context.lower()


def test_retrieve_does_not_reindex_every_query(personal_rag_fixture, monkeypatch):
    rag, _ = personal_rag_fixture
    rag.add_fact(ProfileCategory.SKILL, "Python", "10 years Python experience")
    rag._reconciled = False  # simulate fresh instance before first query

    calls = 0
    orig_reindex = rag.reindex

    def counted_reindex():
        nonlocal calls
        calls += 1
        return orig_reindex()

    monkeypatch.setattr(rag, "reindex", counted_reindex)
    rag.retrieve("Python")
    rag.retrieve("Python")
    rag.retrieve("Python")
    assert calls == 1

