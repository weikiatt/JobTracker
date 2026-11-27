"""
One source of truth for tool definitions.

The MCP server already holds every tool's name, description, JSON schema and
implementation. This module reads that catalogue once and produces what each
LLM provider needs, so a parameter change is made in one place (the MCP tool)
and every consumer picks it up:

    MCP tool  ->  ToolRegistry  ->  Anthropic tool list
                                ->  Gemini function declarations
                                ->  validate + run (used by every code path)
"""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from src.observability import traced_call, TAG_TOOL

logger = logging.getLogger(__name__)

_EMPTY_SCHEMA: Dict[str, Any] = {"type": "object", "properties": {}}


def _object_schema(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Providers need a top-level object schema; fall back to 'no arguments'."""
    if isinstance(schema, dict) and schema.get("type") == "object":
        return schema
    return dict(_EMPTY_SCHEMA)


class ToolRegistry:
    def __init__(self, mcp_server: Any):
        self._tools: Dict[str, Dict[str, Any]] = {}
        try:
            for t in mcp_server._tool_manager.list_tools():
                self._tools[t.name] = {
                    "description": t.description or t.name,
                    "parameters": _object_schema(getattr(t, "parameters", None)),
                    "fn": t.fn,
                }
        except Exception:
            logger.exception("Could not load MCP tool catalog")

    # ----- catalogue -------------------------------------------------
    def names(self) -> List[str]:
        return list(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    # ----- provider formats ------------------------------------------
    def anthropic_tools(self, extra: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """Anthropic tool list. `extra` adds no-argument pseudo-tools {name: description}."""
        tools = [
            {"name": n, "description": i["description"], "input_schema": i["parameters"]}
            for n, i in self._tools.items()
        ]
        for n, desc in (extra or {}).items():
            tools.append({"name": n, "description": desc, "input_schema": dict(_EMPTY_SCHEMA)})
        return tools

    def gemini_declarations(self, extra: Optional[Dict[str, str]] = None) -> List[Any]:
        """Gemini FunctionDeclarations. `extra` adds no-argument pseudo-tools {name: description}."""
        from google.genai import types

        decls = [
            types.FunctionDeclaration(
                name=n, description=i["description"], parameters_json_schema=i["parameters"]
            )
            for n, i in self._tools.items()
        ]
        for n, desc in (extra or {}).items():
            decls.append(types.FunctionDeclaration(
                name=n, description=desc, parameters_json_schema=dict(_EMPTY_SCHEMA)
            ))
        return decls

    # ----- validation and execution ----------------------------------
    def validate(self, name: str, arguments: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Check model-supplied arguments against the tool's schema.
        Returns (clean_arguments, error). Arguments the tool does not declare are dropped
        (including every argument for a tool that takes none); a missing required
        argument returns an error message instead of guessing a value.
        """
        schema = self._tools.get(name, {}).get("parameters") or {}
        properties = schema.get("properties", {}) or {}
        required = schema.get("required", []) or []
        arguments = dict(arguments or {})

        clean = {k: v for k, v in arguments.items() if k in properties}
        dropped = set(arguments) - set(clean)
        if dropped:
            logger.warning("Tool %s: dropped unknown arguments %s", name, sorted(dropped))

        missing = [r for r in required if clean.get(r) in (None, "")]
        if missing:
            return clean, f"Missing required information for '{name}': {', '.join(missing)}."
        return clean, None

    def run(self, name: Optional[str], arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """
        The one validate-and-run path. Never raises. Returns a dict with `tool_name` and
        `status` ("success", "error", "needs_input" or "not_found"), plus `arguments`
        and `result` (or `error`). The graph records this dict; execute() turns it into text.
        """
        info = self._tools.get(name)
        if not info:
            return {"tool_name": name or "unknown", "status": "not_found",
                    "result": f"Tool '{name}' not found in MCP catalog."}
        clean, problem = self.validate(name, arguments)
        if problem:
            return {"tool_name": name, "status": "needs_input", "arguments": clean,
                    "result": f"NOT EXECUTED. {problem} Ask the user for the missing details."}
        try:
            res = traced_call(info["fn"], clean, name=f"tool:{name}", tags=[TAG_TOOL])
            return {"tool_name": name, "status": "success", "arguments": clean,
                    "result": res if isinstance(res, str) else json.dumps(res, default=str)}
        except Exception as e:
            logger.exception("Tool %s failed with arguments %s", name, clean)
            return {"tool_name": name, "status": "error", "arguments": clean,
                    "error": f"{type(e).__name__}: {e}"}

    def execute(self, name: str, arguments: Optional[Dict[str, Any]]) -> str:
        """run() as text the model (or the UI) can read. Never raises."""
        out = self.run(name, arguments)
        if out["status"] == "not_found":
            return f"Error: Tool '{name}' not found."
        if out["status"] == "error":
            return f"Error executing tool '{name}': {out['error']}"
        return out["result"]
