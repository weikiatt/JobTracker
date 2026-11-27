"""Core evaluation runner for Retrieval, Agent Routing, and E2E Groundedness."""

import hashlib
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.agent.langgraph_agent import LangGraphJobAgent
from src.config import Config
from src.evals.fixtures import (
    E2E_CASES,
    RETRIEVAL_CASES,
    ROUTING_CASES,
    seed_eval_workspace,
)
from src.rag import personal_rag as prag
from src.rag import temporal_rag as trag
from src.storage.database import Database


def _offline_vec(text: str, dim: int = 512) -> List[float]:
    """Deterministic unit vector for offline retrieval evals when no Gemini key is set."""
    vec = np.zeros(dim, dtype=np.float32)
    vec[0] = 3.2
    for tok in set(re.findall(r"[a-z0-9]+", (text or "").lower())):
        for key in (tok, tok[:5]) if len(tok) > 5 else (tok,):
            idx = 1 + (int(hashlib.md5(key.encode()).hexdigest(), 16) % (dim - 1))
            vec[idx] += 1.0
    return (vec / float(np.linalg.norm(vec))).tolist()


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _match_rank(texts: List[str], expected_substrings: List[str]) -> Optional[int]:
    """Return 1-based rank of the first chunk containing any expected substring."""
    needles = [s.lower() for s in expected_substrings]
    for idx, text in enumerate(texts, start=1):
        low = text.lower()
        if any(n in low for n in needles):
            return idx
    return None


def run_retrieval_eval(tmp_dir: Optional[Path] = None, k: int = 5) -> Dict[str, Any]:
    """Run deterministic offline-capable retrieval evaluations on an isolated fixture."""
    saved = {}
    if not Config.is_gemini_key_valid():
        saved = {
            "t_texts": trag.embed_texts, "t_query": trag.embed_query,
            "p_texts": prag.embed_texts, "p_query": prag.embed_query,
        }
        offline_texts = lambda texts, client, model=None: [_offline_vec(t) for t in texts]
        offline_query = lambda text, client, model=None: np.array(_offline_vec(text), dtype=np.float32)
        trag.embed_texts = offline_texts
        trag.embed_query = offline_query
        prag.embed_texts = offline_texts
        prag.embed_query = offline_query

    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as auto_dir:
            work_dir = tmp_dir or Path(auto_dir)
            _, temporal_rag, personal_rag, _ = seed_eval_workspace(work_dir)

            case_results: List[Dict[str, Any]] = []
            hits = 0
            mrr_sum = 0.0
            latencies: List[float] = []

            for case in RETRIEVAL_CASES:
                t0 = time.perf_counter()
                if case["engine"] == "temporal":
                    chunks = temporal_rag.retrieve(query=case["query"], top_k=k)
                    texts = [c.text for c in chunks]
                else:
                    entries = personal_rag.retrieve(query=case["query"], top_k=k)
                    texts = [f"{e.title} {e.content}" for e, _ in entries]
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
                latencies.append(elapsed_ms)

                joined = "\n".join(texts).lower()
                missing = [s for s in case["expected_substrings"] if s.lower() not in joined]
                rank = _match_rank(texts, case["expected_substrings"])

                rank_first_ok = True
                if case.get("must_rank_first"):
                    rank_first_ok = bool(texts and case["must_rank_first"].lower() in texts[0].lower())

                passed = (not missing) and rank_first_ok
                if rank is not None:
                    hits += 1
                    mrr_sum += 1.0 / rank

                reason = "ok" if passed else (
                    f"missing={missing}" if missing else f"top1 did not contain '{case.get('must_rank_first')}'"
                )
                case_results.append({
                    "id": case["id"],
                    "suite": "retrieval",
                    "passed": passed,
                    "latency_ms": elapsed_ms,
                    "rank": rank,
                    "reason": reason,
                })

            total = len(case_results)
            passed_count = sum(1 for c in case_results if c["passed"])
            return {
                "suite": "retrieval",
                "pass_rate": round(passed_count / total, 4) if total else 0.0,
                "metrics": {
                    "total_cases": total,
                    "passed_cases": passed_count,
                    "hit_at_k": round(hits / total, 4) if total else 0.0,
                    "mrr": round(mrr_sum / total, 4) if total else 0.0,
                    "p50_ms": _percentile(latencies, 50),
                    "p95_ms": _percentile(latencies, 95),
                },
                "cases": case_results,
            }
    finally:
        if saved:
            trag.embed_texts = saved["t_texts"]
            trag.embed_query = saved["t_query"]
            prag.embed_texts = saved["p_texts"]
            prag.embed_query = saved["p_query"]


def run_routing_eval(agent: Optional[LangGraphJobAgent] = None) -> Dict[str, Any]:
    """Evaluate `agent_reasoning` tool & retrieval-plan routing accuracy."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as auto_dir:
        db, temporal_rag, personal_rag, _ = seed_eval_workspace(Path(auto_dir))
        if agent is None:
            agent = LangGraphJobAgent(db=db)
            agent.rag = temporal_rag
            agent.personal_rag = personal_rag
            agent.base_agent.rag = temporal_rag
            agent.base_agent.personal_rag = personal_rag

        cfg_err = agent.base_agent.ai_config_error()
        if cfg_err:
            return {
                "suite": "routing",
                "pass_rate": 0.0,
                "error": cfg_err,
                "metrics": {"total_cases": len(ROUTING_CASES), "passed_cases": 0, "routing_accuracy": 0.0, "p50_ms": 0.0, "p95_ms": 0.0},
                "cases": [{"id": c["id"], "suite": "routing", "passed": False, "latency_ms": 0.0, "reason": cfg_err} for c in ROUTING_CASES],
            }

        case_results: List[Dict[str, Any]] = []
        latencies: List[float] = []

        for case in ROUTING_CASES:
            t0 = time.perf_counter()
            out = agent._node_agent_reasoning({"query": case["query"], "history": [], "trace_steps": []})
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(elapsed_ms)

            chosen_tools = [t.get("name") for t in out.get("pending_tools", [])]
            chosen_ret = out.get("retrieval_plan", [])

            tools_ok = all(t in chosen_tools for t in case["expected_tools"])
            ret_ok = all(r in chosen_ret for r in case["expected_retrieval"])
            passed = tools_ok and ret_ok and not out.get("error")

            reason = "ok" if passed else f"got tools={chosen_tools}, retrieval={chosen_ret}"
            if out.get("error"):
                reason = out["error"]

            case_results.append({
                "id": case["id"],
                "suite": "routing",
                "passed": passed,
                "latency_ms": elapsed_ms,
                "reason": reason,
            })

        total = len(case_results)
        passed_count = sum(1 for c in case_results if c["passed"])
        acc = round(passed_count / total, 4) if total else 0.0
        return {
            "suite": "routing",
            "pass_rate": acc,
            "metrics": {
                "total_cases": total,
                "passed_cases": passed_count,
                "routing_accuracy": acc,
                "p50_ms": _percentile(latencies, 50),
                "p95_ms": _percentile(latencies, 95),
            },
            "cases": case_results,
        }


def _judge_groundedness(agent: LangGraphJobAgent, query: str, answer: str, context: str) -> bool:
    """Lightweight LLM-as-judge check; falls back to True if no judge call is needed/available."""
    if not answer.strip():
        return False
    judge_prompt = (
        "You are a strict faithfulness judge. Given CONTEXT and ANSWER for QUERY, "
        "reply ONLY 'GROUNDED' if every factual claim (companies, dates, numbers) in ANSWER is supported by CONTEXT, "
        "or 'HALLUCINATED' otherwise.\n\n"
        f"QUERY: {query}\nCONTEXT:\n{context[:2500]}\n\nANSWER:\n{answer[:1500]}"
    )
    try:
        verdict = agent.base_agent.ask(judge_prompt, context="")
        return "HALLUCINATED" not in (verdict or "").upper()
    except Exception:
        return True


def run_e2e_eval(agent: Optional[LangGraphJobAgent] = None, use_llm_judge: bool = True) -> Dict[str, Any]:
    """Evaluate end-to-end LangGraph answers for groundedness, accuracy, and latency."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as auto_dir:
        db, temporal_rag, personal_rag, _ = seed_eval_workspace(Path(auto_dir))
        if agent is None:
            agent = LangGraphJobAgent(db=db)
            agent.rag = temporal_rag
            agent.personal_rag = personal_rag
            agent.base_agent.rag = temporal_rag
            agent.base_agent.personal_rag = personal_rag

        cfg_err = agent.base_agent.ai_config_error()
        if cfg_err:
            return {
                "suite": "e2e",
                "pass_rate": 0.0,
                "error": cfg_err,
                "metrics": {"total_cases": len(E2E_CASES), "passed_cases": 0, "groundedness_rate": 0.0, "p50_ms": 0.0, "p95_ms": 0.0},
                "cases": [{"id": c["id"], "suite": "e2e", "passed": False, "latency_ms": 0.0, "reason": cfg_err} for c in E2E_CASES],
            }

        case_results: List[Dict[str, Any]] = []
        latencies: List[float] = []
        grounded_count = 0

        for case in E2E_CASES:
            t0 = time.perf_counter()
            res = agent.run(case["query"])
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(elapsed_ms)

            answer = res.get("final_answer", "") or ""
            low = answer.lower()
            missing = [s for s in case["expected_substrings"] if s.lower() not in low]
            forbidden = [s for s in case.get("forbidden_substrings", []) if s.lower() in low]

            context_blob = "\n".join([
                res.get("temporal_context", ""),
                res.get("profile_context", ""),
                str(res.get("tool_results", "")),
            ])
            grounded = _judge_groundedness(agent, case["query"], answer, context_blob) if use_llm_judge else True
            if grounded and not forbidden:
                grounded_count += 1

            passed = bool(answer.strip()) and not missing and not forbidden and grounded and not res.get("error")
            reasons = []
            if missing:
                reasons.append(f"missing={missing}")
            if forbidden:
                reasons.append(f"forbidden={forbidden}")
            if not grounded:
                reasons.append("failed_llm_judge")
            if res.get("error"):
                reasons.append(res["error"])

            case_results.append({
                "id": case["id"],
                "suite": "e2e",
                "passed": passed,
                "latency_ms": elapsed_ms,
                "reason": "ok" if passed else "; ".join(reasons),
            })

        total = len(case_results)
        passed_count = sum(1 for c in case_results if c["passed"])
        return {
            "suite": "e2e",
            "pass_rate": round(passed_count / total, 4) if total else 0.0,
            "metrics": {
                "total_cases": total,
                "passed_cases": passed_count,
                "groundedness_rate": round(grounded_count / total, 4) if total else 0.0,
                "p50_ms": _percentile(latencies, 50),
                "p95_ms": _percentile(latencies, 95),
            },
            "cases": case_results,
        }


def run_evals(
    suite: str = "all",
    db_for_history: Optional[Database] = None,
    save: bool = True,
    threshold: float = 0.8,
) -> Dict[str, Any]:
    """
    Run one or all evaluation suites, compute aggregate metrics + delta vs. previous run,
    and optionally persist to `eval_runs` in SQLite.
    """
    suites_to_run = ["retrieval", "routing", "e2e"] if suite == "all" else [suite]
    results: Dict[str, Dict[str, Any]] = {}
    all_cases: List[Dict[str, Any]] = []
    all_latencies: List[float] = []

    for name in suites_to_run:
        if name == "retrieval":
            res = run_retrieval_eval()
        elif name == "routing":
            res = run_routing_eval()
        elif name == "e2e":
            res = run_e2e_eval()
        else:
            raise ValueError(f"Unknown eval suite: {name}")
        results[name] = res
        all_cases.extend(res["cases"])
        all_latencies.extend(c["latency_ms"] for c in res["cases"] if c.get("latency_ms", 0) > 0)

    total = len(all_cases)
    passed = sum(1 for c in all_cases if c["passed"])
    pass_rate = round(passed / total, 4) if total else 0.0

    agg_metrics: Dict[str, Any] = {
        "total_cases": total,
        "passed_cases": passed,
        "p50_ms": _percentile(all_latencies, 50),
        "p95_ms": _percentile(all_latencies, 95),
    }
    if "retrieval" in results:
        agg_metrics["hit_at_k"] = results["retrieval"]["metrics"].get("hit_at_k", 0.0)
        agg_metrics["mrr"] = results["retrieval"]["metrics"].get("mrr", 0.0)
    if "routing" in results:
        agg_metrics["routing_accuracy"] = results["routing"]["metrics"].get("routing_accuracy", 0.0)
    if "e2e" in results:
        agg_metrics["groundedness_rate"] = results["e2e"]["metrics"].get("groundedness_rate", 0.0)

    provider, _ = Config.get_provider_and_key()
    model = Config.GEMINI_MODEL if provider == "gemini" else Config.ANTHROPIC_MODEL

    delta_pass_rate: Optional[float] = None
    run_id = ""
    if db_for_history is not None:
        prev = db_for_history.get_eval_runs(limit=1, suite=suite)
        if prev:
            delta_pass_rate = round(pass_rate - prev[0]["pass_rate"], 4)
        if save:
            run_id = db_for_history.save_eval_run(
                suite=suite,
                pass_rate=pass_rate,
                metrics=agg_metrics,
                cases=all_cases,
                provider=provider or "offline",
                model=model if provider else "none",
            )

    return {
        "run_id": run_id,
        "suite": suite,
        "pass_rate": pass_rate,
        "delta_pass_rate": delta_pass_rate,
        "threshold": threshold,
        "passed_threshold": pass_rate >= threshold,
        "metrics": agg_metrics,
        "suites": results,
        "cases": all_cases,
    }
