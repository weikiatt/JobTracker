"""
The router is the same for every provider: one prompt, one tool list, one history format,
one result format. Only the thin adapters differ. These tests use fake clients (no network).
"""
from types import SimpleNamespace

from src.agent import llm_router
from src.agent.llm_router import (
    build_messages, normalize_calls, router_system_prompt, route,
    RETRIEVAL_TOOLS, RETRIEVAL_TOOL_DESCRIPTIONS, MAX_TOOL_CALLS,
)
from src.agent.tool_registry import ToolRegistry


def _registry():
    def save_job(title, company):
        return "saved"
    tools = [
        SimpleNamespace(
            name="save_job", description="Save a job.", fn=save_job,
            parameters={
                "type": "object",
                "properties": {"title": {"type": "string"}, "company": {"type": "string"}},
                "required": ["title", "company"],
            },
        ),
        SimpleNamespace(name="get_funnel_analytics", description="Funnel.", fn=lambda: "{}",
                        parameters={"type": "object", "properties": {}}),
    ]
    return ToolRegistry(SimpleNamespace(_tool_manager=SimpleNamespace(list_tools=lambda: tools)))


# ---------- history / messages ----------

def test_history_becomes_alternating_messages_ending_with_the_query():
    msgs = build_messages("mark it as Applied", [
        {"role": "user", "content": "save the Stripe job"},
        {"role": "assistant", "content": "Saved."},
    ])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[-1]["content"] == "mark it as Applied"


def test_leading_assistant_welcome_message_is_dropped():
    msgs = build_messages("hello", [{"role": "assistant", "content": "Ask about your applications"}])
    assert msgs == [{"role": "user", "content": "hello"}]


def test_consecutive_same_role_turns_are_merged_and_query_merges_into_trailing_user_turn():
    msgs = build_messages("and Stripe?", [
        {"role": "user", "content": "list jobs"},
        {"role": "user", "content": "from last week"},
    ])
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    assert msgs[0]["content"].endswith("and Stripe?")


def test_history_is_capped():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(40)]
    msgs = build_messages("now", history)
    assert len(msgs) <= llm_router.MAX_HISTORY_MESSAGES + 1


# ---------- result normalisation ----------

def test_unknown_tools_dropped_and_calls_capped():
    raw = [("save_job", {"title": "a"})] * 10 + [("made_up", {})]
    out = normalize_calls(raw, {"save_job"}, "Gemini")
    assert len(out) == MAX_TOOL_CALLS
    assert all(c["name"] == "save_job" for c in out)
    assert normalize_calls([("made_up", {})], {"save_job"}, "Gemini") == []


# ---------- one prompt for everyone ----------

def test_prompt_has_no_provider_specific_wording_and_mentions_searches():
    p = router_system_prompt("Today is X.")
    assert "Today is X." in p and "search_timeline" in p and "search_profile" in p
    assert "JSON" not in p  # no hand-rolled JSON protocol


# ---------- both providers get identical inputs ----------

class FakeGemini:
    def __init__(self):
        self.kwargs = None
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, **kwargs):
        self.kwargs = kwargs
        call = SimpleNamespace(name="save_job", args={"title": "ML Eng", "company": "Stripe"})
        return SimpleNamespace(function_calls=[call])


class FakeAnthropic:
    def __init__(self):
        self.kwargs = None
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.kwargs = kwargs
        block = SimpleNamespace(type="tool_use", name="save_job", input={"title": "ML Eng", "company": "Stripe"})
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ignored"), block])


HISTORY = [{"role": "user", "content": "I like Stripe"}, {"role": "assistant", "content": "Noted."}]


def test_both_providers_return_the_same_decision_shape():
    reg = _registry()
    g = route("gemini", FakeGemini(), "gem-model", reg, "save ML Eng at Stripe", HISTORY, "Today is X.")
    a = route("anthropic", FakeAnthropic(), "claude-model", reg, "save ML Eng at Stripe", HISTORY, "Today is X.")
    strip = lambda calls: [(c["name"], c["arguments"]) for c in calls]
    assert strip(g) == strip(a) == [("save_job", {"title": "ML Eng", "company": "Stripe"})]


def test_both_providers_get_same_prompt_tools_and_history():
    reg = _registry()
    fg, fa = FakeGemini(), FakeAnthropic()
    route("gemini", fg, "gem-model", reg, "hello", HISTORY, "Today is X.")
    route("anthropic", fa, "claude-model", reg, "hello", HISTORY, "Today is X.")

    # same system prompt
    assert fg.kwargs["config"].system_instruction == fa.kwargs["system"] == router_system_prompt("Today is X.")

    # same tool names: MCP tools plus the two search pseudo-tools
    g_names = [d.name for d in fg.kwargs["config"].tools[0].function_declarations]
    a_names = [t["name"] for t in fa.kwargs["tools"]]
    assert g_names == a_names
    assert set(a_names) == {"save_job", "get_funnel_analytics", *RETRIEVAL_TOOLS}

    # same history: both saw the earlier turns and the new query
    assert [m["role"] for m in fa.kwargs["messages"]] == ["user", "assistant", "user"]
    assert [c.role for c in fg.kwargs["contents"]] == ["user", "model", "user"]

    # same decision settings
    assert fa.kwargs["temperature"] == 0.0


def test_unknown_provider_raises():
    import pytest
    with pytest.raises(ValueError):
        route("openai", object(), "m", _registry(), "q", [], "t")


def test_search_pseudo_tools_have_descriptions():
    assert set(RETRIEVAL_TOOL_DESCRIPTIONS) == set(RETRIEVAL_TOOLS)
