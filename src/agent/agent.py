"""
Personal Job Application Agent supporting Gemini and Anthropic Claude models,
Time-Series RAG, and Google MCP integration.
Handles job management, chronological event logging, temporal queries, and pipeline analytics.
"""

import logging
from typing import Dict, Any, Optional

from src.config import Config
from src.storage.database import Database
from src.models import get_current_utc, to_sg
from src.rag.temporal_rag import TemporalRAGEngine
from src.rag.personal_rag import PersonalRAGEngine
from src.agent.tool_registry import ToolRegistry
from src.prompts.reply import reply_system_prompt, reply_user_message
from src.observability import wrap_gemini_client, wrap_anthropic_client

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

try:
    import anthropic
except ImportError:
    anthropic = None


logger = logging.getLogger(__name__)

# Safety caps for the reply step's tool loop
MAX_TOOL_ROUNDS = 5
MAX_TOOL_CALLS_PER_ROUND = 4

def _today_line() -> str:
    d = to_sg(get_current_utc())
    return f"Today is {d.strftime('%A')} {d.strftime('%d %b %Y')} ({d.date().isoformat()}), Singapore time."


class JobAgent:
    def __init__(self, db: Optional[Database] = None):
        self.db = db or Database()
        self.rag = TemporalRAGEngine(db=self.db)
        self.personal_rag = PersonalRAGEngine(db=self.db)
        self._gemini_client = None
        self._anthropic_client = None
        self._registry: Optional[ToolRegistry] = None
        self._active_provider = "none"
        self._init_error = ""  # why a configured key could not be used (empty when fine)

        self._init_clients()

    def _init_clients(self):
        provider, key = Config.get_provider_and_key()
        self._active_provider = provider
        self._init_error = ""
        self._anthropic_client = None
        self._gemini_client = None

        if provider == "anthropic" and key:
            if anthropic is None:
                self._init_error = "the `anthropic` package is not installed"
            else:
                try:
                    self._anthropic_client = wrap_anthropic_client(anthropic.Anthropic(api_key=key))
                except Exception as e:
                    logger.exception("Failed to initialize Anthropic client")
                    self._init_error = str(e)
        elif provider == "gemini" and key:
            if genai is None:
                self._init_error = "the `google-genai` package is not installed"
            else:
                try:
                    self._gemini_client = wrap_gemini_client(genai.Client(api_key=key))
                except Exception as e:
                    logger.exception("Failed to initialize Gemini client")
                    self._init_error = str(e)

    def ai_config_error(self) -> Optional[str]:
        """
        A message when no usable API key is available, else None.
        The LLM does all the deciding, so without a working key nothing can run.
        """
        if not self.is_ai_active() and Config.is_ai_active():
            self._init_clients()  # the key may have just been saved from the dashboard
        if self.is_ai_active():
            return None
        provider, _ = Config.get_provider_and_key()
        if provider == "none":
            return (
                "**No API key is configured.** Add a Gemini or Anthropic key under AI Settings "
                "(or in `.env`) to use the assistant."
            )
        return (
            f"**No working {provider.title()} API key is configured**: {self._init_error or 'the client could not start'}. "
            "Add a valid key under AI Settings (or in `.env`)."
        )

    @staticmethod
    def ai_failure_message(provider: str, exc: Exception) -> str:
        """Shown when a call to the AI provider fails. There is no fallback to another engine."""
        return (
            f"**The {provider.title()} request failed, so I can't answer right now.** "
            "Check that a valid API key is configured under AI Settings (or in `.env`).\n\n"
            f"Details: `{type(exc).__name__}: {str(exc)[:300]}`"
        )

    def provider_label(self) -> str:
        """'Anthropic' or 'Gemini', for messages."""
        return "Anthropic" if self.is_anthropic_active() else "Gemini"

    def is_ai_active(self) -> bool:
        return self._gemini_client is not None or self._anthropic_client is not None

    def is_gemini_active(self) -> bool:
        return self._gemini_client is not None

    def is_anthropic_active(self) -> bool:
        return self._anthropic_client is not None

    def get_status_label(self) -> str:
        if self.is_anthropic_active():
            return f"Anthropic Active ({Config.ANTHROPIC_MODEL})"
        elif self.is_gemini_active():
            return f"Gemini Active ({Config.GEMINI_MODEL})"
        elif Config.is_ai_active():
            return "No working API key"
        else:
            return "No API key configured"

    # ==========================================
    # Running tools without the LLM (CLI and dashboard buttons)
    # ==========================================

    def run_tool(self, name: str, **arguments: Any) -> str:
        """
        Run one MCP tool directly, with no LLM involved. Same code path as the chatbot, so a
        button, the CLI and the chatbot all behave identically (including the Google Sheets push).
        Returns the tool's JSON text; src/ui/formatters.py turns it into a one-line message.
        """
        return self.registry.execute(name, arguments)

    # ==========================================
    # Tools: one definition (the MCP server), two provider formats
    # ==========================================

    @property
    def registry(self) -> ToolRegistry:
        """Tool catalogue built from the MCP server (lazy, so offline use stays cheap)."""
        if self._registry is None:
            from src.integrations.mcp_server import create_job_mcp_server
            self._registry = ToolRegistry(create_job_mcp_server(db=self.db))
        return self._registry

    # ==========================================
    # Unified Query Pipeline
    # ==========================================

    def ask(self, user_query: str, context: Optional[Dict[str, str]] = None, allow_tools: bool = True) -> str:
        """
        Main query entry point.
        The model (Anthropic or Gemini) answers. With no usable key, or if the request fails,
        a clear message is returned. There is no fallback to another engine.

        `context` optionally supplies pre-computed {"temporal": str, "profile": str}
        blocks (e.g. from the LangGraph retrieve_context node) so retrieval isn't run twice.
        `allow_tools=False` makes the model write a reply only. The LangGraph agent uses this
        after it has already executed tools, so no action can run a second time.
        """
        config_error = self.ai_config_error()
        if config_error:
            return config_error

        if self.is_anthropic_active():
            return self._ask_anthropic(user_query, context, allow_tools)
        return self._ask_gemini(user_query, context, allow_tools)

    def _resolve_context(self, user_query: str, context: Optional[Dict[str, str]]) -> tuple:
        """Use supplied context blocks if given; otherwise run both RAG searches."""
        if context is not None:
            return context.get("temporal", ""), context.get("profile", "")
        retrieved_chunks = self.rag.retrieve(query=user_query)
        temporal_context = self.rag.format_temporal_context(retrieved_chunks)
        retrieved_profile = self.personal_rag.retrieve(query=user_query, top_k=3)
        profile_context = self.personal_rag.format_profile_context(retrieved_profile)
        return temporal_context, profile_context

    def _ask_gemini(self, user_query: str, context: Optional[Dict[str, str]] = None, allow_tools: bool = True) -> str:
        """
        Gemini reply with tool use. We run the tool loop ourselves (automatic function
        calling is disabled) so each tool executes exactly once, through the shared
        validate-and-run path.
        """
        try:
            temporal_context, profile_context = self._resolve_context(user_query, context)

            augmented_prompt = reply_user_message(
                _today_line(), user_query, profile_context, temporal_context, allow_tools=allow_tools
            )

            config_args: Dict[str, Any] = dict(system_instruction=reply_system_prompt(allow_tools), temperature=0.2)
            if allow_tools:
                config_args.update(
                    tools=[types.Tool(function_declarations=self.registry.gemini_declarations())],
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(mode="AUTO")
                    ),
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                )
            config = types.GenerateContentConfig(**config_args)
            contents = [types.Content(role="user", parts=[types.Part(text=augmented_prompt)])]

            # One model only (Config.GEMINI_MODEL). A failure is reported, never retried elsewhere.
            for _ in range(MAX_TOOL_ROUNDS):
                response = self._gemini_client.models.generate_content(
                    model=Config.GEMINI_MODEL, contents=contents, config=config
                )
                calls = (response.function_calls or [])[:MAX_TOOL_CALLS_PER_ROUND]
                if not calls:
                    reply_text = (response.text or "").strip()
                    if reply_text:
                        return reply_text
                    raise Exception("Gemini returned an empty reply")

                contents.append(response.candidates[0].content)
                contents.append(types.Content(role="user", parts=[
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"result": self.registry.execute(fc.name, dict(fc.args or {}))},
                    )
                    for fc in calls
                ]))

            raise Exception("Gemini kept requesting tools without finishing")

        except Exception as e:
            logger.exception("Gemini request failed")
            return self.ai_failure_message("Gemini", e)

    def _ask_anthropic(self, user_query: str, context: Optional[Dict[str, str]] = None, allow_tools: bool = True) -> str:
        """Process query via Anthropic Claude Messages API with tool use loop."""
        try:
            temporal_context, profile_context = self._resolve_context(user_query, context)

            prompt = reply_user_message(
                _today_line(), user_query, profile_context, temporal_context, allow_tools=allow_tools
            )
            system_prompt = reply_system_prompt(allow_tools)

            messages = [{"role": "user", "content": prompt}]
            tool_kwargs = {"tools": self.registry.anthropic_tools()} if allow_tools else {}

            response = self._anthropic_client.messages.create(
                model=Config.ANTHROPIC_MODEL,
                max_tokens=1024,
                system=system_prompt,
                messages=messages,
                **tool_kwargs
            )

            rounds = 0
            while response.stop_reason == "tool_use":
                rounds += 1
                if rounds > MAX_TOOL_ROUNDS:
                    raise Exception("Claude kept requesting tools without finishing")

                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": self.registry.execute(block.name, dict(block.input or {})),
                        })

                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": tool_results})

                response = self._anthropic_client.messages.create(
                    model=Config.ANTHROPIC_MODEL,
                    max_tokens=1024,
                    system=system_prompt,
                    messages=messages,
                    **tool_kwargs
                )

            reply_text = "\n".join(b.text for b in response.content if hasattr(b, "text")).strip()
            if reply_text:
                return reply_text
            raise Exception("Anthropic returned an empty reply")

        except Exception as e:
            logger.exception("Anthropic request failed")
            return self.ai_failure_message("Anthropic", e)
