"""
Every prompt the app sends to an LLM lives in this package.

    router.py  the routing step: which tools / searches to run (system prompt + search tool descriptions)
    reply.py   the reply step: system prompt, user-message template, tool-result wrapper
"""

from src.prompts.router import ROUTER_PROMPT_TEMPLATE, RETRIEVAL_TOOL_DESCRIPTIONS, build_router_prompt
from src.prompts.reply import reply_system_prompt, reply_user_message, tool_results_message

__all__ = [
    "ROUTER_PROMPT_TEMPLATE", "RETRIEVAL_TOOL_DESCRIPTIONS", "build_router_prompt",
    "reply_system_prompt", "reply_user_message", "tool_results_message",
]
