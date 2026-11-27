"""
The router: the LLM decides which tools to call (and which searches to run).

Both providers go through the same steps, so behaviour is the same:

    same system prompt  ->  same tool list (from the ToolRegistry)
    same chat history   ->  one native tool-calling request
    same result format  ->  [{"name", "arguments", "reasoning"}, ...]

Only the two small adapters at the bottom know about each provider's API.
There is no keyword matching anywhere: if the model picks no tool, no tool runs.
"""

from typing import Any, Dict, List, Optional

from src.prompts.router import RETRIEVAL_TOOL_DESCRIPTIONS, build_router_prompt

# Safety cap on tool calls taken from a single routing decision
MAX_TOOL_CALLS = 4
# How many previous chat messages the router sees (to resolve "it", "that job", ...)
MAX_HISTORY_MESSAGES = 6
# Longest history message passed to the router, in characters
MAX_HISTORY_CHARS = 1500

# Searches the router may ask for. Each costs one embedding call, so they only run on request.
# Pseudo-tools: declared to the model next to the MCP tools but handled by retrieve_context.
RETRIEVAL_TOOLS = {
    "search_timeline": "timeline",
    "search_profile": "profile",
}


def router_system_prompt(today_line: str) -> str:
    """One routing prompt, used verbatim for every provider (text lives in src/prompts/router.py)."""
    return build_router_prompt(today_line, MAX_TOOL_CALLS)


def build_messages(query: str, history: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    """
    Recent chat turns plus the new query as provider-neutral messages.
    Both providers need user/assistant turns that start with a user message and
    alternate, so this trims, merges consecutive same-role turns and drops a
    leading assistant turn (the dashboard's welcome message).
    """
    messages: List[Dict[str, str]] = []
    for msg in (history or [])[-MAX_HISTORY_MESSAGES:]:
        text = (msg.get("content") or "").strip()
        if not text:
            continue
        role = "user" if msg.get("role") == "user" else "assistant"
        text = text[:MAX_HISTORY_CHARS]
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": role, "content": text})

    while messages and messages[0]["role"] != "user":
        messages.pop(0)

    query = query.strip()
    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"] += "\n\n" + query
    else:
        messages.append({"role": "user", "content": query})
    return messages


def normalize_calls(raw_calls: List[Any], valid_names, provider: str) -> List[Dict[str, Any]]:
    """
    raw_calls: [(tool_name, arguments_dict), ...] as returned by either provider.
    Unknown tool names are dropped; the list is capped at MAX_TOOL_CALLS.
    """
    selected: List[Dict[str, Any]] = []
    for name, args in raw_calls[:MAX_TOOL_CALLS]:
        if name not in valid_names:
            import logging
            logging.getLogger(__name__).warning("%s requested unknown tool %r; ignoring", provider, name)
            continue
        selected.append({
            "name": name,
            "arguments": dict(args or {}),
            "reasoning": f"{provider} selected {name} via native tool calling",
        })
    return selected


# ---------------------------------------------------------------------------
# Provider adapters: the only provider-specific code
# ---------------------------------------------------------------------------

def route_gemini(client, model: str, registry, system: str, messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    from google.genai import types

    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=registry.gemini_declarations(extra=RETRIEVAL_TOOL_DESCRIPTIONS))],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="AUTO")
            ),
            temperature=0.0,
        ),
    )
    raw = [(fc.name, dict(fc.args or {})) for fc in (response.function_calls or [])]
    return normalize_calls(raw, set(registry.names()) | set(RETRIEVAL_TOOLS), "Gemini")


def route_anthropic(client, model: str, registry, system: str, messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system,
        messages=messages,
        tools=registry.anthropic_tools(extra=RETRIEVAL_TOOL_DESCRIPTIONS),
        tool_choice={"type": "auto"},
        temperature=0.0,
    )
    raw = [
        (block.name, dict(block.input or {}))
        for block in response.content
        if getattr(block, "type", None) == "tool_use"
    ]
    return normalize_calls(raw, set(registry.names()) | set(RETRIEVAL_TOOLS), "Anthropic")


def route(provider: str, client, model: str, registry, query: str,
          history: Optional[List[Dict[str, str]]], today_line: str) -> List[Dict[str, Any]]:
    """Ask the LLM which tools to call. Errors propagate: the caller reports them."""
    system = router_system_prompt(today_line)
    messages = build_messages(query, history)
    if provider == "gemini":
        return route_gemini(client, model, registry, system, messages)
    if provider == "anthropic":
        return route_anthropic(client, model, registry, system, messages)
    raise ValueError(f"Unknown AI provider: {provider!r}")
