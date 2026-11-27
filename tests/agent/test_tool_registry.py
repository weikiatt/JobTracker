from types import SimpleNamespace

from src.agent.tool_registry import ToolRegistry


def _fake_server(calls):
    """Stand-in for the MCP server: only the part ToolRegistry reads."""
    def save_job(title, company, location="Remote"):
        calls.append(("save_job", title, company, location))
        return f"saved {title} at {company}"

    def boom():
        raise RuntimeError("db down")

    def funnel():
        return {"total": 3}  # non-string result

    tools = [
        SimpleNamespace(
            name="save_job", description="Save a job.", fn=save_job,
            parameters={
                "type": "object",
                "properties": {"title": {"type": "string"}, "company": {"type": "string"}, "location": {"type": "string"}},
                "required": ["title", "company"],
            },
        ),
        SimpleNamespace(name="boom", description="Fails.", fn=boom, parameters={"type": "object", "properties": {}}),
        SimpleNamespace(name="funnel", description="", fn=funnel, parameters=None),
    ]
    manager = SimpleNamespace(list_tools=lambda: tools)
    return SimpleNamespace(_tool_manager=manager)


def test_anthropic_format_comes_from_mcp_schema():
    reg = ToolRegistry(_fake_server([]))
    tools = {t["name"]: t for t in reg.anthropic_tools()}
    assert set(tools) == {"save_job", "boom", "funnel"}
    assert tools["save_job"]["input_schema"]["required"] == ["title", "company"]
    assert tools["save_job"]["description"] == "Save a job."
    # a tool with no schema still gets a valid object schema; empty description falls back to the name
    assert tools["funnel"]["input_schema"] == {"type": "object", "properties": {}}
    assert tools["funnel"]["description"] == "funnel"


def test_execute_runs_tool_once_with_clean_arguments():
    calls = []
    reg = ToolRegistry(_fake_server(calls))
    out = reg.execute("save_job", {"title": "ML Eng", "company": "Stripe", "bogus": 1})
    assert out == "saved ML Eng at Stripe"
    assert calls == [("save_job", "ML Eng", "Stripe", "Remote")]  # unknown arg dropped, ran once


def test_missing_required_argument_blocks_execution():
    calls = []
    reg = ToolRegistry(_fake_server(calls))
    out = reg.execute("save_job", {"title": "ML Eng"})
    assert out.startswith("NOT EXECUTED") and "company" in out
    assert calls == []


def test_unknown_tool_and_tool_errors_return_text_not_exceptions():
    reg = ToolRegistry(_fake_server([]))
    assert "not found" in reg.execute("nope", {})
    assert "db down" in reg.execute("boom", {})


def test_non_string_results_are_json_encoded():
    reg = ToolRegistry(_fake_server([]))
    assert reg.execute("funnel", None) == '{"total": 3}'
