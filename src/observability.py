"""
LangSmith observability helpers.

Two kinds of tracing are kept deliberately separate:

1. LangGraph run view  - the graph's node-level runs (project root run "LangGraph").
   This mirrors the local SQLite `langgraph_traces` table.
2. LLM + tool call view - individual model calls (wrapped provider clients) and
   MCP/agent tool calls (@traceable spans), tagged so they can be filtered apart.

Everything here is a no-op unless Config.is_langsmith_enabled() is true, so the
app behaves identically with tracing off.
"""

from typing import Any, Callable, Optional

from src.config import Config

TAG_LLM = "view:llm-call"
TAG_TOOL = "view:tool-call"
TAG_GRAPH = "view:langgraph-run"


def tracing_enabled() -> bool:
    return Config.is_langsmith_enabled()


def wrap_gemini_client(client: Any) -> Any:
    """Trace Gemini model calls (generate_content) when tracing is on."""
    if client is None or not tracing_enabled():
        return client
    try:
        from langsmith.wrappers import wrap_gemini
        return wrap_gemini(client, tracing_extra={"tags": [TAG_LLM], "metadata": {"provider": "gemini"}})
    except Exception:
        return client


def wrap_anthropic_client(client: Any) -> Any:
    """Trace Anthropic model calls (messages.create) when tracing is on."""
    if client is None or not tracing_enabled():
        return client
    try:
        from langsmith.wrappers import wrap_anthropic
        return wrap_anthropic(client, tracing_extra={"tags": [TAG_LLM], "metadata": {"provider": "anthropic"}})
    except Exception:
        return client


def traced_call(fn: Callable, call_kwargs: Optional[dict] = None, *, name: str,
                run_type: str = "tool", tags: Optional[list] = None) -> Any:
    """
    Call fn(**call_kwargs) inside a named span when tracing is on; plain call otherwise.
    Arguments are passed as a dict so tool argument names can't collide with
    this helper's own parameters.
    """
    call_kwargs = call_kwargs or {}
    if not tracing_enabled():
        return fn(**call_kwargs)
    try:
        from langsmith import traceable
        wrapped = traceable(run_type=run_type, name=name, tags=tags or [TAG_TOOL])(fn)
    except Exception:
        return fn(**call_kwargs)
    return wrapped(**call_kwargs)
