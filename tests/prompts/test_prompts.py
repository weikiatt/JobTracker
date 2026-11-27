from src.models import JobStatus
from src.prompts.reply import reply_system_prompt, reply_user_message, tool_results_message
from src.prompts.router import build_router_prompt, RETRIEVAL_TOOL_DESCRIPTIONS

SECTIONS = ["# ROLE", "# TASK", "# CONTEXT", "# RULES", "# OUTPUT FORMAT"]


def test_router_prompt_has_all_sections_and_no_leftover_placeholders():
    p = build_router_prompt("Today is X.", 4)
    for s in SECTIONS + ["# EXAMPLES"]:
        assert s in p
    assert "Today is X." in p and "At most 4" in p
    assert "{" not in p and "}" not in p


def test_reply_prompt_has_all_sections_and_lists_every_status():
    p = reply_system_prompt(allow_tools=False)
    for s in SECTIONS:
        assert s in p
    assert all(s.value in p for s in JobStatus)
    assert "{" not in p and "}" not in p


def test_reply_prompt_tool_rules_only_when_tools_allowed():
    assert "# TOOL USE" in reply_system_prompt(allow_tools=True)
    assert "# TOOL USE" not in reply_system_prompt(allow_tools=False)


def test_reply_prompt_has_no_hardcoded_year():
    assert "2026" not in reply_system_prompt(True)


def test_reply_user_message_skips_empty_context():
    m = reply_user_message("Today is X.", "hello", "", "", allow_tools=False)
    assert m.startswith("Today is X.") and "User Question: hello" in m
    assert "Call tools" not in m
    full = reply_user_message("T", "q", "PROFILE", "TIMELINE", allow_tools=True)
    assert "PROFILE" in full and "TIMELINE" in full and "Call tools" in full


def test_tool_results_message_wraps_results():
    m = tool_results_message("question", ["- Tool 'a': ok", "- Tool 'b': NOT EXECUTED"])
    assert m.startswith("question") and "TOOL EXECUTION RESULT:" in m and "NOT EXECUTED" in m


def test_search_tool_descriptions_cover_both_searches():
    assert set(RETRIEVAL_TOOL_DESCRIPTIONS) == {"search_timeline", "search_profile"}
