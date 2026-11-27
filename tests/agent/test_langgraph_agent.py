import pytest
from src.storage.database import Database
from src.agent.langgraph_agent import LangGraphJobAgent

@pytest.fixture
def temp_db(tmp_path):
    db_file = tmp_path / "test_langgraph.db"
    return Database(db_path=db_file)

def test_langgraph_agent_build_and_run(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    assert agent.graph is not None

    # No network: the router picks nothing and the reply step returns fixed text
    agent.base_agent.ai_config_error = lambda: None
    agent._llm_route = lambda q, h: []
    agent.base_agent.ask = lambda *a, **k: "stub answer"

    # Run query
    result = agent.run("Show my current application status.")
    assert "final_answer" in result
    assert "trace_steps" in result
    assert len(result["trace_steps"]) >= 2

    # Verify trace steps structure
    step_names = [s["node_name"] for s in result["trace_steps"]]
    # Router runs first; retrieval only appears if the router asked for a search
    assert step_names[0] == "agent_reasoning"
    assert "agent_reasoning" in step_names
    assert "synthesize_answer" in step_names

    for step in result["trace_steps"]:
        assert "duration_ms" in step
        assert "inputs" in step
        assert "outputs" in step
        assert step["duration_ms"] >= 0

    # Verify trace is always saved permanently in SQLite
    assert "trace_id" in result
    assert result["trace_id"] != ""
    saved_trace = temp_db.get_langgraph_trace(result["trace_id"])
    assert saved_trace is not None
    assert saved_trace["query"] == "Show my current application status."
    assert len(saved_trace["trace_steps"]) == len(result["trace_steps"])
    assert saved_trace["total_duration_ms"] > 0


def test_no_search_requested_skips_retrieval(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    calls = []
    agent.rag.retrieve = lambda *a, **k: calls.append("timeline") or []
    agent.personal_rag.retrieve = lambda *a, **k: calls.append("profile") or []

    out = agent._node_retrieve_context({"query": "hi", "retrieval_plan": [], "trace_steps": []})
    assert calls == []
    assert out["temporal_context"] == "" and out["profile_context"] == ""


def test_retrieval_plan_runs_only_requested_searches(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    calls = []
    agent.rag.retrieve = lambda *a, **k: calls.append("timeline") or []
    agent.personal_rag.retrieve = lambda *a, **k: calls.append("profile") or []

    agent._node_retrieve_context({"query": "q", "retrieval_plan": ["profile"], "trace_steps": []})
    assert calls == ["profile"]


def test_router_splits_tools_from_searches(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    agent.base_agent.ai_config_error = lambda: None
    agent._llm_route = lambda q, h: [
        {"name": "get_funnel_analytics", "arguments": {}},
        {"name": "search_timeline", "arguments": {}},
    ]
    out = agent._node_agent_reasoning({"query": "q", "history": [], "trace_steps": []})
    assert [t["name"] for t in out["pending_tools"]] == ["get_funnel_analytics"]
    assert out["retrieval_plan"] == ["timeline"]
    assert out["next_action"] == "execute_tools"
    # tools ran, but the router also asked for a search, so retrieval still follows
    assert agent._route_after_tools(out) == "retrieve_context"


def test_router_with_only_a_tool_skips_retrieval(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    agent.base_agent.ai_config_error = lambda: None
    agent._llm_route = lambda q, h: [{"name": "list_applications", "arguments": {}}]
    out = agent._node_agent_reasoning({"query": "q", "history": [], "trace_steps": []})
    assert out["retrieval_plan"] == []
    assert agent._route_after_tools(out) == "synthesize_answer"


def test_router_choosing_nothing_answers_directly(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    agent.base_agent.ai_config_error = lambda: None
    agent._llm_route = lambda q, h: []
    out = agent._node_agent_reasoning({"query": "thanks", "history": [], "trace_steps": []})
    assert out["next_action"] == "synthesize_answer"


def test_api_failure_is_reported_not_rescued(temp_db):
    """If the AI call fails, nothing runs and the user sees the error."""
    agent = LangGraphJobAgent(db=temp_db)
    agent.base_agent.ai_config_error = lambda: None
    agent.base_agent.is_gemini_active = lambda: True
    agent.base_agent.is_anthropic_active = lambda: False

    def boom(q, h):
        raise RuntimeError("429 quota exceeded")
    agent._llm_route = boom

    out = agent._node_agent_reasoning({"query": "show funnel analytics", "history": [], "trace_steps": []})
    assert out["pending_tools"] == [] and out["next_action"] == "synthesize_answer"
    assert "Gemini request failed" in out["error"] and "429 quota exceeded" in out["error"]

    ans = agent._node_synthesize_answer({"query": "q", "error": out["error"], "trace_steps": []})
    assert ans["final_answer"] == out["error"]  # shown as-is, no model call


def test_no_hardcoded_routing_remains(temp_db):
    """The LLM always decides: there is no keyword router to call."""
    agent = LangGraphJobAgent(db=temp_db)
    assert not hasattr(agent, "_heuristic_select_mcp_tool")
    assert not hasattr(agent, "_llm_select_mcp_tool_json")


def test_unusable_key_says_no_key_configured(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    agent.base_agent.ai_config_error = lambda: "**No working Gemini API key is configured**: bad key."
    out = agent._node_agent_reasoning({"query": "list jobs", "history": [], "trace_steps": []})
    assert "No working Gemini API key" in out["error"]
    assert out["pending_tools"] == []


def test_missing_required_arguments_block_execution(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    state = {
        "pending_tools": [{"name": "save_job", "arguments": {}}],
        "trace_steps": [],
    }
    out = agent._node_execute_tools(state)
    assert out["tool_results"][0]["status"] == "needs_input"
    assert temp_db.list_jobs() == []  # nothing was written


def test_multiple_tool_calls_run_and_unknown_args_dropped(temp_db):
    agent = LangGraphJobAgent(db=temp_db)
    state = {
        "pending_tools": [
            {"name": "get_funnel_analytics", "arguments": {"bogus": 1}},
            {"name": "get_stagnant_applications", "arguments": {"threshold_days": 7}},
            {"name": "does_not_exist", "arguments": {}},
        ],
        "trace_steps": [],
    }
    out = agent._node_execute_tools(state)
    statuses = [r["status"] for r in out["tool_results"]]
    assert statuses == ["success", "success", "not_found"]
    assert out["tool_results"][0]["arguments"] == {}
