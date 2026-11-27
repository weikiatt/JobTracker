"""
LangGraph agent with full execution tracing.

Flow for one chat message (the router always runs first):

    START -> agent_reasoning --+--> execute_tools --+--> retrieve_context --> synthesize_answer -> END
              (LLM decides)    |    (if it chose    |    (only if the LLM
                               |     tools)         |     asked for a search)
                               +--> retrieve_context (search only) ------^
                               +--> synthesize_answer (nothing needed, or an error)

1. agent_reasoning: the LLM picks tools and/or searches. Nothing is retrieved before this.
2. execute_tools: validates and runs the chosen MCP tools.
3. retrieve_context: runs only the searches the LLM asked for (timeline RAG, profile RAG).
4. synthesize_answer: writes the reply from tool results and any retrieved context.
"""

import time
import logging
from typing import TypedDict, List, Dict, Any, Optional
from datetime import datetime

from langgraph.graph import StateGraph, START, END

from src.config import Config
from src.storage.database import Database
from src.rag.temporal_rag import TemporalRAGEngine
from src.rag.personal_rag import PersonalRAGEngine
from src.agent.agent import JobAgent, _today_line
from src.observability import TAG_GRAPH
from src.agent import llm_router
from src.prompts.reply import tool_results_message
from src.agent.llm_router import MAX_TOOL_CALLS, RETRIEVAL_TOOLS

logger = logging.getLogger(__name__)


class TraceStep(TypedDict):
    step_id: int
    node_name: str
    timestamp: str
    duration_ms: float
    summary: str
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]


class LangGraphJobState(TypedDict):
    query: str
    history: List[Dict[str, str]]
    temporal_context: str
    profile_context: str
    rag_chunks: List[Dict[str, Any]]
    profile_facts: List[Dict[str, Any]]
    next_action: str
    pending_tools: List[Dict[str, Any]]
    retrieval_plan: List[str]  # subset of RETRIEVAL_SOURCES chosen by the router
    error: str  # set when the AI key is unusable or a call failed; the reply step shows it as-is
    tool_results: List[Dict[str, Any]]
    final_answer: str
    trace_steps: List[TraceStep]


class LangGraphJobAgent:
    """
    Experimental Graph-based Job Agent built on LangGraph.
    Runs as a StateGraph with full observable tracing per node.
    """

    def __init__(self, db: Optional[Database] = None, base_agent: Optional[JobAgent] = None):
        self.base_agent = base_agent or JobAgent(db=db)
        self.db = self.base_agent.db
        self.rag = self.base_agent.rag
        self.personal_rag = self.base_agent.personal_rag
        self.graph = self._build_graph()

    @property
    def registry(self):
        """The one tool catalogue, owned by JobAgent (built from the MCP server)."""
        return self.base_agent.registry

    def _build_graph(self):
        workflow = StateGraph(LangGraphJobState)

        # 1. Register Graph Nodes
        workflow.add_node("agent_reasoning", self._node_agent_reasoning)
        workflow.add_node("retrieve_context", self._node_retrieve_context)
        workflow.add_node("execute_tools", self._node_execute_tools)
        workflow.add_node("synthesize_answer", self._node_synthesize_answer)

        # 2. Define Edges & Flow: the router runs first and decides what is needed.
        workflow.add_edge(START, "agent_reasoning")

        # 3. After routing: run tools, else run requested searches, else answer directly.
        #    (retrieve_context is never first: nothing is searched before the router decides.)
        workflow.add_conditional_edges(
            "agent_reasoning",
            self._route_next_step,
            {
                "execute_tools": "execute_tools",
                "retrieve_context": "retrieve_context",
                "synthesize_answer": "synthesize_answer"
            }
        )

        # After tools: search only if the router also asked for it
        workflow.add_conditional_edges(
            "execute_tools",
            self._route_after_tools,
            {
                "retrieve_context": "retrieve_context",
                "synthesize_answer": "synthesize_answer"
            }
        )
        workflow.add_edge("retrieve_context", "synthesize_answer")
        workflow.add_edge("synthesize_answer", END)

        return workflow.compile()

    # ---------------------------------------------------------
    # Graph Node 1: Agent Reasoning & Routing (the first node; the LLM decides)
    # ---------------------------------------------------------
    def _node_agent_reasoning(self, state: LangGraphJobState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        history = state.get("history", [])

        calls: List[Dict[str, Any]] = []
        reasoning_method = "llm_native_tool_calling"
        error = ""

        # The LLM always decides. No key, a bad key, or a failed call is reported and the run ends.
        config_error = self.base_agent.ai_config_error()
        if config_error:
            reasoning_method = "error"
            error = config_error
        else:
            try:
                calls = self._llm_route(query, history)
            except Exception as e:
                logger.exception("LLM routing failed")
                reasoning_method = "error"
                error = self.base_agent.ai_failure_message(self.base_agent.provider_label(), e)

        # Split the router's choices: real tools vs. search requests (search_timeline / search_profile)
        pending_tools = [c for c in calls if c.get("name") not in RETRIEVAL_TOOLS]
        retrieval_plan: List[str] = []
        for c in calls:
            source = RETRIEVAL_TOOLS.get(c.get("name"))
            if source and source not in retrieval_plan:
                retrieval_plan.append(source)

        # An error ends the run: nothing executes and the reply step just shows the message.
        # Otherwise: tools first, then searches, else answer directly (no search unless asked).
        if error:
            pending_tools, retrieval_plan = [], []
            next_action = "synthesize_answer"
        elif pending_tools:
            next_action = "execute_tools"
        elif retrieval_plan:
            next_action = "retrieve_context"
        else:
            next_action = "synthesize_answer"

        duration = (time.perf_counter() - t0) * 1000
        tool_name = ", ".join(t["name"] for t in pending_tools) if pending_tools else "None"
        search_label = ", ".join(retrieval_plan) if retrieval_plan else "None"
        step_trace: TraceStep = {
            "step_id": len(state.get("trace_steps", [])) + 1,
            "node_name": "agent_reasoning",
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "duration_ms": round(duration, 2),
            "summary": (
                f"[{reasoning_method}] Evaluated MCP catalog: routed to '{next_action}' "
                f"(Selected Tool: {tool_name}; Searches: {search_label})."
            ),
            "inputs": {
                "query": query,
                "reasoning_method": reasoning_method,
                "available_mcp_tools": self.registry.names()
            },
            "outputs": {
                "next_action": next_action,
                "pending_tools": pending_tools,
                "retrieval_plan": retrieval_plan,
                "error": error or None
            }
        }

        trace_steps = list(state.get("trace_steps", []))
        trace_steps.append(step_trace)

        return {
            "next_action": next_action,
            "pending_tools": pending_tools,
            "retrieval_plan": retrieval_plan,
            "error": error,
            "trace_steps": trace_steps
        }

    def _llm_route(self, query: str, history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, Any]]:
        """
        Ask the LLM which tools to call. Same prompt, tools and history for Gemini and
        Anthropic (see llm_router.py). Errors propagate; the caller reports them.
        """
        agent = self.base_agent
        if agent.is_anthropic_active():
            provider, client, model = "anthropic", agent._anthropic_client, Config.ANTHROPIC_MODEL
        else:
            provider, client, model = "gemini", agent._gemini_client, Config.GEMINI_MODEL
        return llm_router.route(
            provider, client, model, agent.registry, query, history, _today_line()
        )

    def _route_next_step(self, state: LangGraphJobState) -> str:
        return state.get("next_action", "synthesize_answer")

    def _route_after_tools(self, state: LangGraphJobState) -> str:
        """After tools: search only if the router also asked for a search."""
        return "retrieve_context" if state.get("retrieval_plan") else "synthesize_answer"

    # ---------------------------------------------------------
    # Graph Node 2: Tool Execution Node (runs the MCP tools the router chose)
    # ---------------------------------------------------------
    def _node_execute_tools(self, state: LangGraphJobState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        pending = state.get("pending_tools") or []
        pending = pending[:MAX_TOOL_CALLS]
        tool_results: List[Dict[str, Any]] = []

        for payload in pending:
            tool_results.append(self.registry.run(payload.get("name"), payload.get("arguments")))

        names = ", ".join(r["tool_name"] for r in tool_results) or "none"
        statuses = ", ".join(r["status"] for r in tool_results) or "none"
        output_str = "\n".join(str(r.get("result", r.get("error", ""))) for r in tool_results)

        duration = (time.perf_counter() - t0) * 1000
        step_trace: TraceStep = {
            "step_id": len(state.get("trace_steps", [])) + 1,
            "node_name": "execute_tools",
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "duration_ms": round(duration, 2),
            "summary": f"Executed {len(tool_results)} MCP tool(s) [{names}] with status [{statuses}].",
            "inputs": {"tools": [{"tool_name": p.get("name"), "arguments": p.get("arguments", {})} for p in pending]},
            "outputs": {
                "results_summary": output_str[:150] + ("..." if len(output_str) > 150 else ""),
                "tool_results": tool_results
            }
        }

        trace_steps = list(state.get("trace_steps", []))
        trace_steps.append(step_trace)

        return {
            "tool_results": tool_results,
            "trace_steps": trace_steps
        }

    # ---------------------------------------------------------
    # Graph Node 3: Context Retrieval (runs only if the router asked for a search,
    # and then only the searches it asked for)
    # ---------------------------------------------------------
    def _node_retrieve_context(self, state: LangGraphJobState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        plan = state.get("retrieval_plan") or []

        # Time-Series RAG
        temporal_chunks = self.rag.retrieve(query=query) if "timeline" in plan else []
        temporal_context = self.rag.format_temporal_context(temporal_chunks) if temporal_chunks else ""
        chunks_info = [
            {
                "company": c.company,
                "job_title": c.job_title,
                "event_type": c.event_type,
                "relative_time": c.relative_time_str,
                "score": round(c.score, 3),
                "semantic": round(c.semantic_score, 3),
                "temporal": round(c.temporal_score, 3)
            }
            for c in temporal_chunks
        ]

        # Personal Candidate Profile RAG
        profile_facts = self.personal_rag.retrieve(query=query, top_k=3) if "profile" in plan else []
        profile_context = self.personal_rag.format_profile_context(profile_facts) if profile_facts else ""
        facts_info = [
            {
                "category": f.category.value,
                "title": f.title,
                "relevance": round(score, 3)
            }
            for f, score in profile_facts
        ]

        duration = (time.perf_counter() - t0) * 1000
        step_trace: TraceStep = {
            "step_id": len(state.get("trace_steps", [])) + 1,
            "node_name": "retrieve_context",
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "duration_ms": round(duration, 2),
            "summary": (
                f"Router requested [{', '.join(plan) or 'none'}]: retrieved {len(chunks_info)} timeline events "
                f"and {len(facts_info)} profile facts."
            ),
            "inputs": {"query": query, "retrieval_plan": plan},
            "outputs": {
                "temporal_events_count": len(chunks_info),
                "profile_facts_count": len(facts_info),
                "top_event": chunks_info[0] if chunks_info else None,
                "top_fact": facts_info[0] if facts_info else None
            }
        }

        trace_steps = list(state.get("trace_steps", []))
        trace_steps.append(step_trace)

        return {
            "temporal_context": temporal_context,
            "profile_context": profile_context,
            "rag_chunks": chunks_info,
            "profile_facts": facts_info,
            "trace_steps": trace_steps
        }

    # ---------------------------------------------------------
    # Graph Node 4: Synthesis & Final Answer Node
    # ---------------------------------------------------------
    def _node_synthesize_answer(self, state: LangGraphJobState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        tool_results = state.get("tool_results", [])
        shared_context = {
            "temporal": state.get("temporal_context", ""),
            "profile": state.get("profile_context", ""),
        }

        if state.get("error"):
            # The router failed (bad key, API error, local error): show that, call nothing else
            answer = state["error"]
        # If tools ran in execute_tools, pass their ground truth output to the synthesizer
        elif tool_results:
            augmented_query = tool_results_message(query, [
                f"- Tool '{r.get('tool_name')}': {r.get('result', r.get('error', ''))}"
                for r in tool_results
            ])
            # allow_tools=False: tools already ran in execute_tools; the reply must not run them again
            answer = self.base_agent.ask(augmented_query, context=shared_context, allow_tools=False)
        else:
            # Context is whatever the router asked for (empty strings when nothing was searched).
            # Passing a dict stops the agent from running its own searches.
            # The router chose no tool, so the reply step is text only as well
            answer = self.base_agent.ask(query, context=shared_context, allow_tools=False)

        duration = (time.perf_counter() - t0) * 1000
        step_trace: TraceStep = {
            "step_id": len(state.get("trace_steps", [])) + 1,
            "node_name": "synthesize_answer",
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "duration_ms": round(duration, 2),
            "summary": f"Generated final answer ({len(answer)} chars) via {self.base_agent.get_status_label()}.",
            "inputs": {"query": query},
            "outputs": {
                "answer_preview": answer[:120] + "...",
                "model_provider": self.base_agent.get_status_label()
            }
        }

        trace_steps = list(state.get("trace_steps", []))
        trace_steps.append(step_trace)

        return {
            "final_answer": answer,
            "trace_steps": trace_steps
        }

    # ---------------------------------------------------------
    # Execution Interface
    # ---------------------------------------------------------
    def run(self, query: str, history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        """
        Execute query through the LangGraph StateGraph.
        `history` is the previous chat as [{"role": "user"|"assistant", "content": str}, ...]
        (excluding the current query) so follow-ups like "mark it as Applied" resolve.
        Returns final answer and the complete trace trajectory,
        and permanently persists the execution trace to SQLite.
        """
        t_start = time.perf_counter()

        initial_state: LangGraphJobState = {
            "query": query,
            "history": list(history or []),
            "pending_tools": [],
            "retrieval_plan": [],
            "error": "",
            "temporal_context": "",
            "profile_context": "",
            "rag_chunks": [],
            "profile_facts": [],
            "next_action": "synthesize_answer",
            "tool_results": [],
            "final_answer": "",
            "trace_steps": []
        }

        final_state = self.graph.invoke(
            initial_state,
            config={"tags": [TAG_GRAPH], "metadata": {"source": "personal-agent"}}
        )
        total_duration_ms = round((time.perf_counter() - t_start) * 1000, 2)

        # Always save the LangGraph trace permanently to SQLite
        try:
            trace_id = self.db.save_langgraph_trace(
                query=query,
                final_answer=final_state.get("final_answer", ""),
                total_duration_ms=total_duration_ms,
                trace_steps=final_state.get("trace_steps", []),
                rag_chunks=final_state.get("rag_chunks", []),
                profile_facts=final_state.get("profile_facts", []),
                tool_results=final_state.get("tool_results", [])
            )
            final_state["trace_id"] = trace_id
        except Exception:
            logger.exception("Failed to persist LangGraph trace")
            final_state["trace_id"] = ""

        final_state["total_duration_ms"] = total_duration_ms
        return final_state

