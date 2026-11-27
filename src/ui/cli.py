import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import subprocess
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown

from src.config import Config
from src.models import JobStatus, get_current_utc, fmt_date, fmt_datetime
from src.agent.agent import JobAgent
from src.ui import formatters as fmt

console = Console()


def display_banner(agent: JobAgent):
    status_label = agent.get_status_label()
    if agent.is_ai_active():
        engine_status = f"[bold green]{status_label}[/bold green]"
    elif Config.is_ai_active():
        engine_status = "[bold red]No working API key[/bold red] - check ANTHROPIC_API_KEY or GEMINI_API_KEY"
    else:
        engine_status = "[bold red]No API key configured[/bold red] - add ANTHROPIC_API_KEY or GEMINI_API_KEY to .env"

    banner_text = f"""
[bold cyan]╔════════════════════════════════════════════════════════════════════════╗
║             PERSONAL JOB APPLICATION AGENT                            ║
║    Time-Series RAG • Google MCP Integration • AI Career Assistant      ║
╚════════════════════════════════════════════════════════════════════════╝[/bold cyan]
Engine Status: {engine_status}
Database: [dim]{Config.DB_PATH}[/dim]
Type [bold white]/help[/bold white] for command shortcuts or ask any natural language question!
"""
    console.print(banner_text)


def show_help():
    table = Table(title="Available Shortcuts & Commands", header_style="bold magenta")
    table.add_column("Command", style="cyan", width=24)
    table.add_column("Description", style="white")

    table.add_row("/save", "Interactively add a new job listing")
    table.add_row("/log", "Log an interview, note, recruiter email, or timeline event")
    table.add_row("/status", "Update job application status (Applied, Interviewing, Offer, etc.)")
    table.add_row("/list", "Show all saved job applications")
    table.add_row("/timeline <company>", "View chronological time-series history of a job")
    table.add_row("/profile", "View your personal profile & background context")
    table.add_row("/add-bio", "Add or update a personal fact, skill, or experience")
    table.add_row("/stagnant", "Find applications with no updates in >10 days")
    table.add_row("/metrics", "View application funnel and conversion velocity")
    table.add_row("/mcp", "Start the Google MCP Server over stdio")
    table.add_row("/ui", "Launch the Streamlit interactive dashboard")
    table.add_row("/help", "Show this help screen")
    table.add_row("/exit or exit", "Exit the agent")
    console.print(table)


def _print_result(tool_output: str):
    """Print a tool's result as one line: green on success, red on error."""
    colour = "red" if fmt.is_error(tool_output) else "green"
    console.print(f"\n[{colour}]{fmt.tool_message(tool_output)}[/{colour}]\n")


def cmd_save_job(agent: JobAgent):
    console.print("\n[bold cyan]── Save a New Job Opportunity ──[/bold cyan]")
    title = console.input("[bold yellow]Job Title[/bold yellow] (e.g. Staff AI Engineer): ").strip()
    if not title:
        console.print("[red]Job title is required.[/red]")
        return
    company = console.input("[bold yellow]Company Name[/bold yellow] (e.g. Stripe, Google): ").strip()
    if not company:
        console.print("[red]Company is required.[/red]")
        return
    location = console.input("Location [Remote]: ").strip() or "Remote"
    salary = console.input("Salary Range [Not specified]: ").strip() or "Not specified"
    skills = console.input("Key Skills (comma separated): ").strip()
    deadline = console.input("Application Deadline (YYYY-MM-DD or empty): ").strip()
    desc = console.input("Brief Description / Notes: ").strip()

    result = agent.run_tool(
        "save_job",
        title=title,
        company=company,
        location=location,
        salary_range=salary,
        description=desc,
        skills=skills,
        deadline=deadline
    )
    _print_result(result)


def cmd_log_event(agent: JobAgent):
    console.print("\n[bold cyan]── Log Chronological Application Event ──[/bold cyan]")
    company = console.input("[bold yellow]Company or Job Identifier[/bold yellow]: ").strip()
    if not company:
        return

    console.print("[dim]Event Types: Screening Call, Technical Interview, System Design Interview, Behavioral Interview, Take-Home Assignment, Final Round, Offer Received, Rejection Received, Note Logged[/dim]")
    event_type = console.input("Event Type [Technical Interview]: ").strip() or "Technical Interview"
    title = console.input("Event Headline (e.g. Completed System Design round): ").strip() or f"{event_type} completed"
    notes = console.input("Detailed Notes / Recruiter feedback / Questions asked: ").strip()
    next_action = console.input("Next Action (e.g. Send thank you email / prep for final round): ").strip()
    deadline = console.input("Action Deadline (YYYY-MM-DD or empty): ").strip()

    result = agent.run_tool(
        "log_timeline_event",
        job_id_or_company=company,
        event_type=event_type,
        title=title,
        notes=notes,
        next_action=next_action,
        action_deadline_iso=deadline
    )
    _print_result(result)


def cmd_update_status(agent: JobAgent):
    console.print("\n[bold cyan]── Update Job Status ──[/bold cyan]")
    company = console.input("[bold yellow]Company or Job Identifier[/bold yellow]: ").strip()
    if not company:
        return

    statuses = [s.value for s in JobStatus]
    console.print(f"[dim]Valid statuses: {', '.join(statuses)}[/dim]")
    new_status = console.input("New Status: ").strip()
    reason = console.input("Reason / Notes (optional): ").strip()

    result = agent.run_tool("update_job_status", job_id_or_company=company, new_status=new_status, reason=reason)
    _print_result(result)


def cmd_add_personal_fact(agent: JobAgent):
    console.print("\n[bold cyan]── Add Personal Background / Fact ──[/bold cyan]")
    from src.models import ProfileCategory
    categories = [c.value for c in ProfileCategory]
    console.print(f"[dim]Categories: {', '.join(categories)}[/dim]")
    cat = console.input("Category [Bio & Contact]: ").strip() or "Bio & Contact"
    title = console.input("[bold yellow]Headline / Title[/bold yellow]: ").strip()
    if not title:
        console.print("[red]Title is required.[/red]")
        return
    content = console.input("Details / Experience / Skill description: ").strip()
    if not content:
        console.print("[red]Content is required.[/red]")
        return
    tags = console.input("Tags (comma separated): ").strip()
    result = agent.run_tool("save_personal_fact", category=cat, title=title, content=content, tags=tags)
    _print_result(result)


def cmd_show_timeline(agent: JobAgent, identifier: str):
    job = agent.db.find_job(identifier)
    if not job:
        console.print(f"[red]Could not find job matching '{identifier}'.[/red]")
        return

    events = agent.db.get_events_for_job(job.id, reverse_chrono=False)
    now = get_current_utc()

    table = Table(title=f"Application Timeline: {job.company} - {job.title} [{job.status.value}]", header_style="bold blue")
    table.add_column("Date / Time (SGT)", style="cyan", width=20)
    table.add_column("Event Type", style="magenta", width=22)
    table.add_column("Headline & Details", style="white")
    table.add_column("Next Action", style="yellow", width=24)

    for evt in events:
        action_str = evt.next_action or "-"
        if evt.action_deadline:
            action_str += f"\n(Due: {fmt_date(evt.action_deadline)})"

        detail_str = f"[bold]{evt.title}[/bold]"
        if evt.notes:
            detail_str += f"\n{evt.notes}"

        table.add_row(
            fmt_datetime(evt.event_time),
            evt.event_type.value,
            detail_str,
            action_str
        )

    console.print(table)


def run_interactive(agent: Optional[JobAgent] = None):
    agent = agent or JobAgent()
    display_banner(agent)

    while True:
        try:
            user_input = console.input("[bold cyan]JobAgent>[/bold cyan] ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["/exit", "exit", "quit", ":q"]:
                console.print("[dim]Goodbye! Happy job hunting![/dim]")
                break

            elif user_input.lower() in ["/help", "help"]:
                show_help()

            elif user_input.lower() == "/save":
                cmd_save_job(agent)

            elif user_input.lower() == "/log":
                cmd_log_event(agent)

            elif user_input.lower() == "/status":
                cmd_update_status(agent)

            elif user_input.lower() == "/list":
                console.print(Markdown(fmt.list_applications_markdown(agent.db)))

            elif user_input.lower().startswith("/timeline"):
                parts = user_input.split(maxsplit=1)
                ident = parts[1] if len(parts) > 1 else console.input("Company Name: ").strip()
                if ident:
                    cmd_show_timeline(agent, ident)

            elif user_input.lower() == "/profile":
                console.print(Markdown(fmt.profile_markdown(agent.db)))

            elif user_input.lower() == "/add-bio":
                cmd_add_personal_fact(agent)

            elif user_input.lower() == "/stagnant":
                console.print(Markdown(fmt.stagnant_markdown(agent.db, threshold_days=10)))

            elif user_input.lower() == "/metrics":
                console.print(Markdown(fmt.funnel_markdown(agent.db)))

            elif user_input.lower() == "/mcp":
                console.print("[green]Starting MCP Server over stdio... Press Ctrl+C to stop.[/green]")
                from src.integrations.mcp_server import create_job_mcp_server
                server = create_job_mcp_server()
                server.run(transport="stdio")

            elif user_input.lower() == "/ui":
                console.print("[green]Launching Streamlit dashboard...[/green]")
                dashboard_path = PROJECT_ROOT / "src" / "ui" / "dashboard.py"
                subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(dashboard_path)])

            else:
                # Natural language query via Gemini & Time-Series RAG
                with console.status("[bold green]Thinking & retrieving timeline...[/bold green]"):
                    answer = agent.ask(user_input)
                console.print(Panel(Markdown(answer), title="[bold cyan]Agent Response[/bold cyan]", border_style="cyan"))

        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted. Type /exit to quit.[/dim]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

