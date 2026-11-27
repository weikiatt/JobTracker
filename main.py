#!/usr/bin/env python3
"""
Personal Job Application Agent
Main CLI and Entrypoint.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import subprocess

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from rich.console import Console
from rich.markdown import Markdown

from src.agent.agent import JobAgent
from src.ui import formatters as fmt
from src.ui.cli import run_interactive, cmd_show_timeline
from src.integrations.mcp_server import create_job_mcp_server

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Personal Job Application Agent with Time-Series RAG and Google MCP."
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # interactive mode
    subparsers.add_parser("interactive", help="Start interactive CLI session")

    # ask query
    ask_parser = subparsers.add_parser("ask", help="Ask a natural language query about your jobs")
    ask_parser.add_argument("query", type=str, help="Question to ask (e.g. 'What is the status of my Stripe job?')")

    # ask-graph query (LangGraph with live trace)
    graph_parser = subparsers.add_parser("ask-graph", help="Ask via LangGraph StateGraph with live node execution tracing")
    graph_parser.add_argument("query", type=str, help="Question to ask via LangGraph")

    # list jobs
    list_parser = subparsers.add_parser("list", help="List all tracked job applications")
    list_parser.add_argument("--status", type=str, default="", help="Filter by status (Saved, Applied, Interviewing, Offer)")

    # timeline
    tl_parser = subparsers.add_parser("timeline", help="Display chronological event timeline for a job")
    tl_parser.add_argument("company", type=str, help="Company or job identifier")

    # metrics
    subparsers.add_parser("metrics", help="Display application funnel conversion rates & analytics")

    # stagnant
    stagnant_parser = subparsers.add_parser("stagnant", help="Identify stagnant jobs needing follow-up")
    stagnant_parser.add_argument("--days", type=int, default=14, help="Threshold inactivity days (default 14)")

    # profile
    subparsers.add_parser("profile", help="Display candidate personal profile and background context")

    # mcp server
    mcp_parser = subparsers.add_parser("serve-mcp", help="Run the Model Context Protocol (MCP) server over stdio")
    subparsers.add_parser("mcp", help="Alias for serve-mcp")

    # dashboard UI
    subparsers.add_parser("ui", help="Launch the interactive Streamlit web dashboard")

    # enrich missing job descriptions
    subparsers.add_parser("enrich", help="Search online to backfill missing job descriptions, salaries, and skills")

    # evaluations
    eval_parser = subparsers.add_parser("eval", help="Run automated RAG & Agent evaluation suites")
    eval_parser.add_argument(
        "--suite",
        choices=["all", "retrieval", "routing", "e2e"],
        default="retrieval",
        help="Evaluation suite to run (default: retrieval, offline-capable)",
    )
    eval_parser.add_argument("--no-save", action="store_true", help="Do not persist eval run to SQLite history")
    eval_parser.add_argument("--threshold", type=float, default=0.8, help="Minimum pass rate (0-1) for exit code 0")

    args = parser.parse_args()

    agent = JobAgent()

    if args.command in [None, "interactive"]:
        run_interactive(agent)

    elif args.command == "ask":
        response = agent.ask(args.query)
        console.print(Markdown(response))

    elif args.command == "ask-graph":
        from src.agent.langgraph_agent import LangGraphJobAgent
        lg = LangGraphJobAgent()
        console.print("[bold cyan]Executing LangGraph StateGraph with live trace...[/bold cyan]")
        res = lg.run(args.query)
        console.print(Markdown(res.get("final_answer", "")))
        console.print("\n[bold green]═══ Execution Trace Waterfall ═══[/bold green]")
        for step in res.get("trace_steps", []):
            console.print(f"[bold yellow]Step {step['step_id']}:[/bold yellow] `{step['node_name']}` [dim]({step['duration_ms']:.1f}ms)[/dim] - {step['summary']}")

    elif args.command == "list":
        console.print(Markdown(fmt.list_applications_markdown(agent.db, status=args.status or "")))

    elif args.command == "timeline":
        cmd_show_timeline(agent, args.company)

    elif args.command == "metrics":
        console.print(Markdown(fmt.funnel_markdown(agent.db)))

    elif args.command == "stagnant":
        console.print(Markdown(fmt.stagnant_markdown(agent.db, threshold_days=args.days)))

    elif args.command == "profile":
        console.print(Markdown(fmt.profile_markdown(agent.db)))

    elif args.command in ["serve-mcp", "mcp"]:
        print("Starting Personal Job Agent MCP Server over stdio...")
        server = create_job_mcp_server()
        server.run(transport="stdio")

    elif args.command == "ui":
        dashboard_script = PROJECT_ROOT / "src" / "ui" / "dashboard.py"
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_script)])

    elif args.command == "enrich":
        from src.integrations.job_enricher import enrich_job
        updated = 0
        for job in agent.db.list_jobs():
            if not (job.description or "").strip() or job.description.startswith("Stage:"):
                enr = enrich_job(
                    company=job.company, title=job.title, location=job.location or "",
                    job_url=job.job_url or "", existing_salary=job.salary_range or "", existing_skills=job.skills,
                )
                if enr["description"] or enr["skills"] or (enr["salary_range"] != "Not specified"):
                    job.description = f"{enr['description']}\n\n{job.description}".strip() if job.description else enr["description"]
                    job.salary_range = enr["salary_range"] or job.salary_range
                    job.skills = enr["skills"] or job.skills
                    job.location = enr["location"] or job.location
                    agent.db.save_job(job)
                    agent.rag.reindex([job.id])
                    updated += 1
                    console.print(f"[green]Enriched[/green] {job.company} — {job.title} ({enr['source']})")
        console.print(f"Done. Enriched {updated} job(s).")

    elif args.command == "eval":
        from rich.table import Table
        from src.evals.harness import run_evals

        console.print(f"[bold cyan]Running '{args.suite}' evaluation suite on isolated fixture...[/bold cyan]")
        report = run_evals(
            suite=args.suite,
            db_for_history=agent.db,
            save=not args.no_save,
            threshold=args.threshold,
        )
        m = report["metrics"]
        delta_str = ""
        if report["delta_pass_rate"] is not None:
            sign = "+" if report["delta_pass_rate"] >= 0 else ""
            delta_str = f" ({sign}{report['delta_pass_rate'] * 100:.1f}% vs prev)"

        table = Table(title=f"Eval Summary — {args.suite}{delta_str}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="bold")
        table.add_row("Pass Rate", f"{report['pass_rate'] * 100:.1f}% ({m['passed_cases']}/{m['total_cases']})")
        if "hit_at_k" in m:
            table.add_row("Retrieval Hit@K / MRR", f"{m['hit_at_k']:.2f} / {m['mrr']:.2f}")
        if "routing_accuracy" in m:
            table.add_row("Routing Accuracy", f"{m['routing_accuracy'] * 100:.1f}%")
        if "groundedness_rate" in m:
            table.add_row("Groundedness Rate", f"{m['groundedness_rate'] * 100:.1f}%")
        table.add_row("Latency p50 / p95", f"{m['p50_ms']:.1f} ms / {m['p95_ms']:.1f} ms")
        console.print(table)

        failures = [c for c in report["cases"] if not c["passed"]]
        if failures:
            console.print("\n[bold red]Failing Cases:[/bold red]")
            for c in failures:
                console.print(f"  • [{c['suite']}] {c['id']}: {c['reason']}")

        if not report["passed_threshold"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
