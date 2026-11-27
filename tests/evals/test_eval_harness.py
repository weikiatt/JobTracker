"""Unit tests for the automated RAG & Agent evaluation harness."""

from pathlib import Path

from src.agent.langgraph_agent import LangGraphJobAgent
from src.evals.fixtures import seed_eval_workspace
from src.evals.harness import (
    run_e2e_eval,
    run_evals,
    run_retrieval_eval,
    run_routing_eval,
)
from src.storage.database import Database


def test_seed_eval_workspace_is_isolated(tmp_path: Path):
    db, t_rag, p_rag, ids = seed_eval_workspace(tmp_path)
    assert db.db_path.parent == tmp_path
    assert len(db.list_jobs()) == 4
    assert len(db.list_profile_entries()) == 4
    assert "google_id" in ids


def test_retrieval_eval_runs_offline(tmp_path: Path):
    res = run_retrieval_eval(tmp_dir=tmp_path, k=5)
    assert res["suite"] == "retrieval"
    assert res["metrics"]["total_cases"] >= 5
    assert 0.0 <= res["metrics"]["hit_at_k"] <= 1.0
    assert 0.0 <= res["metrics"]["mrr"] <= 1.0
    assert res["metrics"]["p95_ms"] >= res["metrics"]["p50_ms"] >= 0.0


def test_routing_eval_fails_loudly_without_api_key(tmp_path: Path):
    db = Database(db_path=tmp_path / "no_key.db")
    agent = LangGraphJobAgent(db=db)
    agent.base_agent.ai_config_error = lambda: "No API key configured"

    res = run_routing_eval(agent=agent)
    assert res["suite"] == "routing"
    assert res["pass_rate"] == 0.0
    assert res["error"] == "No API key configured"
    assert all(not c["passed"] for c in res["cases"])


def test_routing_eval_with_mocked_router(tmp_path: Path):
    db, t_rag, p_rag, _ = seed_eval_workspace(tmp_path)
    agent = LangGraphJobAgent(db=db)
    agent.rag = t_rag
    agent.personal_rag = p_rag
    agent.base_agent.rag = t_rag
    agent.base_agent.personal_rag = p_rag
    agent.base_agent.ai_config_error = lambda: None

    def fake_route(query: str, history):
        q = query.lower()
        if "applied" in q:
            return [{"name": "list_applications", "arguments": {"status": "Applied"}}]
        if "stale" in q:
            return [{"name": "get_stagnant_applications", "arguments": {}}]
        if "funnel" in q:
            return [{"name": "get_funnel_analytics", "arguments": {}}]
        if "google" in q:
            return [{"name": "search_timeline", "arguments": {}}]
        return [{"name": "search_profile", "arguments": {}}]

    agent._llm_route = fake_route
    res = run_routing_eval(agent=agent)
    assert res["pass_rate"] == 1.0
    assert res["metrics"]["routing_accuracy"] == 1.0


def test_e2e_eval_with_mocked_agent(tmp_path: Path):
    db, t_rag, p_rag, _ = seed_eval_workspace(tmp_path)
    agent = LangGraphJobAgent(db=db)
    agent.rag = t_rag
    agent.personal_rag = p_rag
    agent.base_agent.rag = t_rag
    agent.base_agent.personal_rag = p_rag
    agent.base_agent.ai_config_error = lambda: None
    agent._llm_route = lambda q, h: []

    def fake_ask(query: str, context: str = "", **kwargs):
        q = query.lower()
        if "google" in q:
            return "Your latest Google update is the System Design Final Round."
        if "stagnant" in q:
            return "Stripe has been stagnant for more than 14 days."
        return "Reduced RAG p95 retrieval latency by 60%."

    agent.base_agent.ask = fake_ask
    res = run_e2e_eval(agent=agent, use_llm_judge=False)
    assert res["pass_rate"] == 1.0
    assert res["metrics"]["groundedness_rate"] == 1.0


def test_eval_history_persistence_and_delta(tmp_path: Path):
    history_db = Database(db_path=tmp_path / "history.db")
    first = run_evals(suite="retrieval", db_for_history=history_db, save=True)
    assert first["run_id"] != ""
    assert first["delta_pass_rate"] is None

    second = run_evals(suite="retrieval", db_for_history=history_db, save=True)
    assert second["delta_pass_rate"] == 0.0

    runs = history_db.get_eval_runs(limit=10, suite="retrieval")
    assert len(runs) == 2
