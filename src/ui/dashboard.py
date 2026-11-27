import sys
from pathlib import Path
import textwrap

# Ensure project root is in sys.path when executed via streamlit
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import json
import re
import time
from datetime import datetime, timezone, timedelta

from src.config import Config, check_api_key
# Pick up .env / saved-key changes in place (reloading the module would orphan other modules' Config)
Config.reload()
from src.storage.database import Database
from src.models import (
    JobStatus, EventType, fmt_date, fmt_datetime, ProfileCategory
)
from src.agent.agent import JobAgent
from src.agent.langgraph_agent import LangGraphJobAgent
from src.integrations.google_tools import GoogleToolsBridge
from src.integrations.sheets_sync import GoogleSheetsSyncEngine
from src.ui import formatters as fmt


def render_html(html_code: str):
    """Safely render HTML without markdown 4-space indentation / code-block interference."""
    dedented = textwrap.dedent(html_code).strip()
    if hasattr(st, "html"):
        st.html(dedented)
    else:
        st.markdown(dedented, unsafe_allow_html=True)


# -------------------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------------------
st.set_page_config(
    page_title="Job tracker",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------
# Theme: light, one blue accent, status colours carry meaning (src/ui/theme.css)
# -------------------------------------------------------------
_css = (Path(__file__).resolve().parent / "theme.css").read_text(encoding="utf-8")
render_html(f"<style>{_css}</style>")

db = Database()

@st.cache_resource
def get_agent(_db_ref):
    return JobAgent(db=_db_ref)


@st.cache_resource
def get_langgraph_agent(_agent_ref):
    return LangGraphJobAgent(base_agent=_agent_ref)


agent = get_agent(db)
lg_agent = get_langgraph_agent(agent)
sheets_syncer = GoogleSheetsSyncEngine(db=db)
rag = agent.rag
personal_rag = agent.personal_rag


from src.ui import ui_helpers as ui
from src.ui.ui_helpers import esc

TODAY = ui.today_sg()
STATUS_VALUES = [s.value for s in JobStatus]
STATUS_BY_VALUE = {s.value: s for s in JobStatus}


def chip(status_value: str) -> str:
    return f'<span class="chip {ui.status_class(status_value)}">{esc(status_value)}</span>'


def index_health():
    """Database vs search index counts, or None if the index cannot be read."""
    try:
        return rag.index_status()
    except Exception:
        return None


def run_sync():
    with st.spinner("Syncing from Google Sheets..."):
        res = sheets_syncer.pull_sync()
    if res.get("status") == "success":
        st.session_state["last_sync_at"] = datetime.now(ui.SG).strftime("%d %b, %I:%M %p")
        st.session_state["flash"] = ("ok", f"Synced: {res['created']} new, {res['updated']} updated.")
    else:
        st.session_state["flash"] = ("err", f"Sync failed: {res.get('message')}")
    st.rerun()


# -------------------------------------------------------------
# Job detail (dialog where Streamlit supports it, inline panel otherwise)
# -------------------------------------------------------------
def job_detail(job_id: str):
    job = db.get_job(job_id)
    if job is None:
        st.info("This application no longer exists.")
        return
    applied = ui.sg_date(job.created_at)
    applied_txt = applied.strftime("%a %d %b %Y") if applied else "No application date"
    render_html(f"""
    <div style="font-size: 22px; font-weight: 650; letter-spacing: -0.02em;">{esc(job.company)}</div>
    <div class="row-sub" style="margin-bottom: 8px;">{esc(job.title)}</div>
    <div>{chip(job.status.value)} <span class="row-sub" style="margin-left: 8px;">Applied {esc(applied_txt)}</span></div>
    """)

    facts = [f for f in (job.location, job.salary_range if job.salary_range != "Not specified" else "") if f]
    if job.deadline:
        facts.append(f"Deadline {fmt_date(job.deadline)}")
    if facts:
        st.caption(". ".join(facts))
    if job.job_url:
        st.markdown(f"[Open job posting]({job.job_url})")
    if job.skills:
        render_html("<div>" + "".join(f'<span class="job-tag">{esc(s)}</span>' for s in job.skills) + "</div>")

    cur = job.status.value
    new_stat = st.selectbox("Stage", STATUS_VALUES, index=STATUS_VALUES.index(cur), key=f"detail_stage_{job.id}")
    if new_stat != cur:
        out = agent.run_tool("update_job_status", job_id_or_company=job.id, new_status=new_stat)
        if fmt.is_error(out):
            st.session_state["flash"] = ("err", fmt.tool_message(out))
        else:
            st.session_state["flash"] = ("ok", f"Moved {job.company} to {new_stat}.")
        st.rerun()

    if job.description:
        with st.expander("Notes and description", expanded=True):
            # Render ## headings as compact bold section titles so they don't overpower the modal
            formatted_jd = re.sub(r"^##\s+(.+)$", r"**\1**", job.description.strip(), flags=re.MULTILINE)
            st.markdown(formatted_jd)

    render_html('<div class="sec-title" style="margin-top: 14px;">Timeline</div>')
    events = db.get_events_for_job(job.id, reverse_chrono=False)
    if not events:
        st.caption("No events yet. Log one below.")
    else:
        items = []
        for evt in events:
            action = ""
            if evt.next_action:
                due = f" (due {fmt_date(evt.action_deadline)})" if evt.action_deadline else ""
                action = f'<div class="timeline-action">Next: {esc(evt.next_action)}{esc(due)}</div>'
            notes = f'<div class="timeline-notes">{esc(evt.notes)}</div>' if evt.notes else ""
            items.append(f"""
            <div class="timeline-item"><span class="timeline-dot"></span>
                <div class="timeline-heading"><span>{esc(evt.title)}</span>
                    <span class="timeline-badge">{esc(evt.event_type.value)}</span>
                    <span class="timeline-time">{esc(fmt_datetime(evt.event_time))}</span></div>
                {notes}{action}
            </div>""")
        render_html(f'<div class="timeline-container">{"".join(items)}</div>')

    with st.expander("Log an event"):
        with st.form(f"detail_event_form_{job.id}", clear_on_submit=True):
            event_types = [e.value for e in EventType]
            ev_type = st.selectbox("Type", event_types)
            ev_title = st.text_input("Headline", placeholder="Passed the system design round")
            ev_notes = st.text_area("Notes", height=70)
            ev_next = st.text_input("Next step", placeholder="Send a thank-you note")
            ev_due = st.date_input("Due date", value=None)
            if st.form_submit_button("Save event", type="primary"):
                if not ev_title.strip():
                    st.error("Add a headline to save the event.")
                else:
                    out = agent.run_tool(
                        "log_timeline_event",
                        job_id_or_company=job.id, event_type=ev_type, title=ev_title, notes=ev_notes,
                        next_action=ev_next, action_deadline_iso=ev_due.isoformat() if ev_due else "",
                    )
                    if fmt.is_error(out):
                        st.session_state["flash"] = ("err", fmt.tool_message(out))
                    else:
                        st.session_state["flash"] = ("ok", "Event saved.")
                    st.rerun()


_dialog = getattr(st, "dialog", None) or getattr(st, "experimental_dialog", None)
if _dialog:
    @_dialog("Application", width="large")
    def _job_dialog(job_id: str):
        job_detail(job_id)

    def open_job(job_id: str):
        _job_dialog(job_id)
else:
    def open_job(job_id: str):
        st.session_state["open_job_id"] = job_id
        st.rerun()


# -------------------------------------------------------------
# Header: title, data health, sync
# -------------------------------------------------------------
ai_active = agent.is_ai_active()
all_jobs = db.list_jobs()
health = index_health()

if health is None:
    index_pill = '<span class="pill warn"><i></i>Search index unavailable</span>'
elif health["stale"]:
    index_pill = f'<span class="pill warn"><i></i>Search index has {health["index_jobs"]} of {health["db_jobs"]} jobs</span>'
else:
    index_pill = '<span class="pill ok"><i></i>Search index up to date</span>'
ai_pill = (
    f'<span class="pill ok"><i></i>{esc(agent.get_status_label())}</span>' if ai_active
    else f'<span class="pill warn"><i></i>{esc(agent.get_status_label())}</span>'
)
last_sync = st.session_state.get("last_sync_at")
meta = f"{len(all_jobs)} applications." + (f" Last synced {last_sync}." if last_sync else " Not synced this session.")

head_l, head_m, head_r = st.columns([3.4, 4.2, 1.4])
with head_l:
    render_html(f'<div class="app-head"><span class="app-name">Job tracker</span></div><div class="app-meta">{esc(meta)}</div>')
with head_m:
    render_html(f'<div style="display:flex; gap:8px; flex-wrap:wrap; padding-top:4px;">{index_pill}{ai_pill}</div>')
with head_r:
    if st.button("Sync sheet", key="btn_sync_sheets", type="primary", use_container_width=True,
                 disabled=not sheets_syncer.spreadsheet_id,
                 help="Pull the latest rows from Google Sheets and refresh the search index."):
        run_sync()

flash = st.session_state.pop("flash", None)
if flash:
    (st.success if flash[0] == "ok" else st.error)(flash[1])
if health and health["stale"]:
    st.caption("The search index is behind the database. Lists and counts are still exact. Sync the sheet, or use Rebuild search index in the sidebar.")

# -------------------------------------------------------------
# Sidebar: settings and quick add
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("### Settings and quick add")

    # Unified settings: AI keys, Google Sheets, LangSmith (UI overrides .env)
    with st.expander("Settings", expanded=not ai_active):
        active_provider, _active_key = Config.get_provider_and_key()
        if active_provider == "none":
            st.warning("No API key configured. The chat assistant needs a Gemini or Anthropic key.")
        else:
            st.caption(
                f"Active: **{active_provider.title()}** "
                f"(`{Config.mask_key(_active_key)}`, from {Config.key_source(active_provider)})"
            )

        provider_label = st.selectbox(
            "Provider", ["Gemini", "Anthropic"],
            index=1 if active_provider == "anthropic" else 0, key="settings_provider",
        )
        provider_id = provider_label.lower()
        new_key = st.text_input(
            f"{provider_label} API key", type="password", key=f"settings_key_{provider_id}",
            placeholder="Paste key here",
            help="Saved on this computer in data/user_settings.json, which git ignores. It overrides .env.",
        )

        col_save, col_test = st.columns(2)
        if col_save.button("Save", key="btn_save_key", use_container_width=True, disabled=not new_key.strip()):
            Config.save_user_settings({
                "GEMINI_API_KEY" if provider_id == "gemini" else "ANTHROPIC_API_KEY": new_key,
                "AI_PROVIDER": provider_id,
            })
            st.cache_resource.clear()  # rebuild the agents with the new key
            st.rerun()
        if col_test.button("Test", key="btn_test_key", use_container_width=True, disabled=not new_key.strip()):
            with st.spinner("Checking key..."):
                ok, msg = check_api_key(provider_id, new_key)
            (st.success if ok else st.error)(msg)

        if Config.key_source(provider_id) == "dashboard":
            if st.button(f"Remove saved {provider_label} key", key="btn_clear_key", use_container_width=True):
                Config.save_user_settings({
                    "GEMINI_API_KEY" if provider_id == "gemini" else "ANTHROPIC_API_KEY": None,
                })
                st.cache_resource.clear()
                st.rerun()

        st.divider()
        st.caption("**Google Sheets** (optional)")
        sheet_url_in = st.text_input(
            "Sheet URL", value=Config.GOOGLE_SHEET_URL, key="settings_sheet_url",
            placeholder="https://docs.google.com/spreadsheets/d/...",
        )
        c_sh_save, c_sh_clear = st.columns(2)
        if c_sh_save.button("Save URL", key="btn_save_sheet", use_container_width=True):
            Config.save_user_settings({"GOOGLE_SHEET_URL": sheet_url_in.strip() or None})
            st.rerun()
        if c_sh_clear.button("Clear URL", key="btn_clear_sheet", use_container_width=True, disabled=not Config.GOOGLE_SHEET_URL):
            Config.save_user_settings({"GOOGLE_SHEET_URL": None})
            st.rerun()

        sa_file = st.file_uploader(
            f"Service account JSON ({'loaded' if Config.service_account_path().exists() else 'optional, for write sync'})",
            type=["json"], key="settings_sa_upload",
        )
        if sa_file is not None and st.button("Save credentials.json", key="btn_save_sa", use_container_width=True):
            ok, msg = Config.save_service_account_json(sa_file.getvalue().decode("utf-8", errors="replace"))
            if ok:
                st.session_state["flash"] = ("ok", msg)
                st.rerun()
            else:
                st.error(msg)

        st.divider()
        st.caption("**LangSmith tracing** (optional)")
        ls_on = st.checkbox("Enable tracing", value=Config.LANGSMITH_TRACING, key="settings_ls_on")
        ls_key = st.text_input(
            "LangSmith API key", type="password", key="settings_ls_key",
            placeholder="Saved" if Config.LANGSMITH_API_KEY else "Paste key here",
        )
        ls_proj = st.text_input("LangSmith project", value=Config.LANGSMITH_PROJECT, key="settings_ls_proj")
        if st.button("Save LangSmith", key="btn_save_ls", use_container_width=True):
            updates = {
                "LANGSMITH_TRACING": "true" if ls_on else "false",
                "LANGSMITH_PROJECT": ls_proj.strip() or "personal-job-agent",
            }
            if ls_key.strip():
                updates["LANGSMITH_API_KEY"] = ls_key.strip()
            Config.save_user_settings(updates)
            st.cache_resource.clear()
            st.rerun()
        st.caption("Settings are stored locally in `data/user_settings.json` and `credentials.json` (git-ignored) and override `.env`.")

    with st.expander("Maintenance"):
        mode = "Two-way sync" if sheets_syncer.is_write_enabled() else "Read-only sync"
        st.caption(f"Google Sheets: {mode}.")
        if st.button("Rebuild search index", key="btn_rebuild_index", use_container_width=True):
            with st.spinner("Rebuilding..."):
                try:
                    stats = rag.reindex(None)
                    st.session_state["flash"] = ("ok", f"Search index rebuilt: {stats['added']} added, {stats['updated']} updated, {stats['removed']} removed.")
                except Exception as e:
                    st.session_state["flash"] = ("err", f"Could not rebuild the index: {e}")
            st.rerun()
        if st.button("Enrich missing JDs from web", key="btn_enrich_jds", use_container_width=True):
            from src.integrations.job_enricher import enrich_job
            with st.spinner("Searching online for missing job descriptions..."):
                updated_n = 0
                for j in db.list_jobs():
                    if not (j.description or "").strip() or j.description.startswith("Stage:"):
                        enr = enrich_job(j.company, j.title, j.location or "", j.job_url or "",
                                         existing_salary=j.salary_range or "", existing_skills=j.skills)
                        if enr["description"] or enr["skills"] or (enr["salary_range"] != "Not specified"):
                            j.description = f"{enr['description']}\n\n{j.description}".strip() if j.description else enr["description"]
                            j.salary_range = enr["salary_range"] or j.salary_range
                            j.skills = enr["skills"] or j.skills
                            j.location = enr["location"] or j.location
                            db.save_job(j)
                            rag.reindex([j.id])
                            updated_n += 1
                st.session_state["flash"] = ("ok", f"Enriched {updated_n} job(s) from web.")
            st.rerun()

    with st.expander("Add a job", expanded=False):
        with st.form("quick_add_job_form", clear_on_submit=True):
            new_title = st.text_input("Role title*", placeholder="Staff Software Engineer")
            new_company = st.text_input("Company*", placeholder="Anthropic, Google, Stripe")
            new_loc = st.text_input("Location", value="Remote")
            new_salary = st.text_input("Salary range", placeholder="$200k - $250k")
            new_skills = st.text_input("Skills", placeholder="Python, Go, RAG, Kubernetes")
            new_deadline = st.date_input("Deadline", value=None)
            new_desc = st.text_area("Notes", height=70)
            submitted_job = st.form_submit_button("Save job")

            if submitted_job:
                if not new_title or not new_company:
                    st.error("Add a title and a company to save the job.")
                else:
                    deadline_iso = new_deadline.isoformat() if new_deadline else ""
                    out = agent.run_tool(
                        "save_job",
                        title=new_title,
                        company=new_company,
                        location=new_loc,
                        salary_range=new_salary,
                        description=new_desc,
                        skills=new_skills,
                        deadline=deadline_iso
                    )
                    if fmt.is_error(out):
                        st.error(fmt.tool_message(out))
                    else:
                        st.success("Job saved.")
                        st.rerun()

    with st.expander("Log an event", expanded=False):
        if all_jobs:
            job_options = {f"{j.company} - {j.title}": j.id for j in all_jobs}
            with st.form("quick_log_event_form", clear_on_submit=True):
                chosen_job_label = st.selectbox("Application", list(job_options.keys()))
                chosen_job_id = job_options[chosen_job_label]
                event_types = [e.value for e in EventType]
                chosen_type = st.selectbox("Type", event_types, index=event_types.index("Technical Interview") if "Technical Interview" in event_types else 0)
                event_headline = st.text_input("Headline*", placeholder="Passed System Design Round")
                event_notes = st.text_area("Notes", height=70)
                next_action = st.text_input("Next step", placeholder="Send follow-up note")
                action_deadline = st.date_input("Due date", value=None)
                submitted_event = st.form_submit_button("Save event")

                if submitted_event:
                    if not event_headline:
                        st.error("Add a headline to save the event.")
                    else:
                        action_dl_iso = action_deadline.isoformat() if action_deadline else ""
                        out = agent.run_tool(
                            "log_timeline_event",
                            job_id_or_company=chosen_job_id,
                            event_type=chosen_type,
                            title=event_headline,
                            notes=event_notes,
                            next_action=next_action,
                            action_deadline_iso=action_dl_iso
                        )
                        if fmt.is_error(out):
                            st.error(fmt.tool_message(out))
                        else:
                            st.success("Event saved.")
                            st.rerun()
        else:
            st.caption("Save a job first, then you can log events.")

    st.caption(f"Database: `{Path(db.db_path).name}`")

# -------------------------------------------------------------
# Tabs
# -------------------------------------------------------------
tab_home, tab_pipe, tab_chat, tab_profile, tab_dev = st.tabs(["Home", "Applications", "Assistant", "Profile", "Developer"])

# -------------------------------------------------------------
# HOME
# -------------------------------------------------------------
with tab_home:
    last30 = ui.applications_per_day(all_jobs, 30, TODAY)
    week_n = sum(c for _, c in last30[-7:])
    today_n = last30[-1][1]
    latest_dates = [d for d in (ui.sg_date(j.created_at) for j in all_jobs) if d]

    if week_n:
        headline = f"{week_n} application{'s' if week_n != 1 else ''} in the last 7 days"
    elif all_jobs:
        headline = "No applications in the last 7 days"
    else:
        headline = "No applications yet"
    sub_parts = [f"{len(all_jobs)} tracked in total"]
    if today_n:
        sub_parts.append(f"{today_n} added today")
    if latest_dates:
        sub_parts.append(f"latest on {max(latest_dates).strftime('%a %d %b')}")
    render_html(f'<div class="hero-line">{esc(headline)}</div><div class="hero-sub">{esc(", ".join(sub_parts))}.</div>')

    peak = max((c for _, c in last30), default=0) or 1
    bars = "".join(
        f'<div class="bar-col" title="{d.strftime("%d %b")}: {c}"><div class="bar{" today" if d == TODAY else ""}" '
        f'style="height:{max(c / peak * 100, 3 if c == 0 else 6):.0f}%"></div></div>'
        for d, c in last30
    )
    render_html(f"""
    <div class="sec-title" style="margin-top: 4px;">Applications per day, last 30 days</div>
    <div class="strip">{bars}</div>
    <div class="strip-axis"><span>{last30[0][0].strftime('%d %b')}</span><span>Peak {peak} in a day</span><span>Today</span></div>
    """)

    counts = ui.stage_counts(all_jobs)
    total = sum(n for _, n in counts) or 1
    segs = "".join(
        f'<div class="seg {ui.GROUP_CLASS[name]}" style="flex-grow:{n}" title="{name}: {n}"></div>'
        for name, n in counts if n
    )
    legend = "".join(f'<span><i class="{ui.GROUP_CLASS[name]}"></i>{name}<b>{n}</b></span>' for name, n in counts)
    render_html(f"""
    <div class="sec-title">Where applications stand</div>
    <div class="stage-strip">{segs}</div>
    <div class="stage-legend">{legend}</div>
    """)

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        render_html('<div class="sec-title">Needs a follow-up</div>')
        stagnant = db.get_stagnant_jobs(threshold_days=10)[:6]
        if not stagnant:
            render_html('<div class="empty">Nothing is waiting on you. Every active application has had activity in the last 10 days.</div>')
        for item in stagnant:
            r1, r2 = st.columns([4, 1])
            r1.markdown(
                f"**{item['company']}**  \n<span style='color:#5B6778;font-size:13px'>{esc(item['title'])}, quiet for {int(item['days_inactive'])} days</span>",
                unsafe_allow_html=True,
            )
            if r2.button("Open", key=f"home_follow_{item['job_id']}"):
                open_job(item["job_id"])

    with col_b:
        render_html('<div class="sec-title">Coming up in 14 days</div>')
        soon = ui.upcoming_items(all_jobs, db.get_upcoming_action_events(), TODAY, days=14)[:6]
        if not soon:
            render_html('<div class="empty">Nothing due. Add a deadline or a next step when you save a job or log an event.</div>')
        for k, it in enumerate(soon):
            r1, r2 = st.columns([4, 1])
            r1.markdown(
                f"**{it['job'].company}**  \n<span style='color:#5B6778;font-size:13px'>{esc(it['what'])}, {ui.day_label(it['date'], TODAY)}</span>",
                unsafe_allow_html=True,
            )
            if r2.button("Open", key=f"home_soon_{k}_{it['job'].id}"):
                open_job(it["job"].id)

# -------------------------------------------------------------
# PIPELINE
# -------------------------------------------------------------
with tab_pipe:
    if not _dialog and st.session_state.get("open_job_id"):
        with st.container(border=True):
            job_detail(st.session_state["open_job_id"])
            if st.button("Close", key="close_job_panel"):
                st.session_state.pop("open_job_id", None)
                st.rerun()

    f1, f2, f3, f4 = st.columns([3, 1.6, 1.6, 1.8])
    q = f1.text_input("Search", placeholder="Company, role or skill", key="pipe_q")
    stage_f = f2.selectbox("Stage", ["All stages"] + STATUS_VALUES, key="pipe_stage")
    when = f3.selectbox("Applied", ui.WHEN_CHOICES, key="pipe_when")
    details_f = f4.selectbox(
        "Details",
        ["All jobs", "Has job desc", "Missing job desc", "Has salary", "Has skills"],
        key="pipe_details",
    )

    rng = ui.when_range(when, TODAY)
    if when == "Pick dates":
        picked = st.date_input("Dates", value=(TODAY - timedelta(days=7), TODAY), key="pipe_dates")
        if isinstance(picked, (tuple, list)):
            if len(picked) == 2:
                rng = (picked[0], picked[1])
            elif len(picked) == 1:
                rng = (picked[0], picked[0])
        else:
            rng = (picked, picked)

    view = st.radio("View", ["By day", "Board", "Table"], horizontal=True, key="pipe_view", label_visibility="collapsed")

    # Same database filter the assistant uses for "jobs I applied on <date>"
    jobs = db.list_jobs(
        search=q.strip() or None,
        status=STATUS_BY_VALUE.get(stage_f),
        date_from=rng[0] if rng else None,
        date_to=rng[1] if rng else None,
    )
    has_jd = lambda j: bool((j.description or "").strip()) and not j.description.strip().startswith("Stage:")
    if details_f == "Has job desc":
        jobs = [j for j in jobs if has_jd(j)]
    elif details_f == "Missing job desc":
        jobs = [j for j in jobs if not has_jd(j)]
    elif details_f == "Has salary":
        jobs = [j for j in jobs if (j.salary_range or "").strip() and j.salary_range.strip().lower() != "not specified"]
    elif details_f == "Has skills":
        jobs = [j for j in jobs if j.skills]

    st.caption(f"Showing {len(jobs)} of {len(all_jobs)} applications.")

    LIMIT_STEP = 40
    limit = st.session_state.get("pipe_limit", LIMIT_STEP)
    if (q, stage_f, when, details_f) != st.session_state.get("pipe_filters"):
        st.session_state["pipe_filters"] = (q, stage_f, when, details_f)
        limit = LIMIT_STEP
        st.session_state["pipe_limit"] = LIMIT_STEP

    if not jobs:
        render_html('<div class="empty">No applications match these filters. Widen the dates or clear the search.</div>')
    elif view == "Table":
        st.dataframe(
            [
                {
                    "Applied": ui.sg_date(j.created_at),
                    "Company": j.company,
                    "Role": j.title,
                    "Stage": j.status.value,
                    "Location": j.location or "",
                    "Salary": j.salary_range if j.salary_range != "Not specified" else "",
                    "JD": "Yes" if has_jd(j) else "",
                    "Skills": ", ".join(j.skills) if j.skills else "",
                }
                for j in jobs
            ],
            use_container_width=True, hide_index=True,
        )
    else:
        shown = jobs[:limit]

        if view == "By day":
            for d, group in ui.group_by_day(shown):
                left, right = st.columns([1.15, 6])
                with left:
                    if d:
                        rel = "Today" if d == TODAY else "Yesterday" if d == TODAY - timedelta(days=1) else d.strftime("%A")
                        render_html(f"""
                        <div class="day-mark"><div class="day-num">{d.day}</div>
                        <div class="day-mon">{d.strftime('%b %Y')}</div>
                        <div class="day-sub">{rel}, {len(group)} applied</div></div>""")
                    else:
                        render_html(f'<div class="day-mark"><div class="day-mon">No date</div><div class="day-sub">{len(group)} applications</div></div>')
                with right:
                    for j in group:
                        c1, c2, c3, c4 = st.columns([4, 2, 2.4, 0.9])
                        c1.markdown(
                            f"<div class='row-main'>{esc(j.company)}</div><div class='row-sub'>{esc(j.title)}</div>",
                            unsafe_allow_html=True,
                        )
                        c2.markdown(chip(j.status.value), unsafe_allow_html=True)
                        c3.markdown(f"<div class='row-sub'>{esc(j.location or '')}</div>", unsafe_allow_html=True)
                        if c4.button("Open", key=f"day_{j.id}"):
                            open_job(j.id)
                st.markdown('<div class="day-rule"></div>', unsafe_allow_html=True)
        else:
            cols = st.columns(len(ui.STAGE_GROUPS))
            by_group = {name: [] for name, _ in ui.STAGE_GROUPS}
            for j in shown:
                by_group[ui.stage_group(j.status.value)].append(j)
            for col, (name, _) in zip(cols, ui.STAGE_GROUPS):
                with col:
                    render_html(f'<div class="col-head"><span>{name}</span><span>{len(by_group[name])}</span></div>')
                    for j in by_group[name]:
                        with st.container(border=True):
                            d = ui.sg_date(j.created_at)
                            render_html(f"""
                            <div class="card-lite"><div class="row-main">{esc(j.company)}</div>
                            <div class="row-sub">{esc(j.title)}</div>
                            <div class="row-date" style="margin-top:6px;">{d.strftime('%d %b') if d else 'No date'}</div>
                            {'<div style="margin-top:6px;">' + chip(j.status.value) + '</div>' if name in ('In process', 'Closed') else ''}
                            </div>""")
                            if st.button("Open", key=f"board_{j.id}", use_container_width=True):
                                open_job(j.id)

        if len(jobs) > limit:
            if st.button(f"Show {min(LIMIT_STEP, len(jobs) - limit)} more", key="pipe_more"):
                st.session_state["pipe_limit"] = limit + LIMIT_STEP
                st.rerun()

# -------------------------------------------------------------
# ASSISTANT
# -------------------------------------------------------------
def render_message(msg):
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        if role == "assistant" and msg.get("source_label"):
            render_html(f'<span class="src-tag {esc(msg.get("source_kind", ""))}">{esc(msg["source_label"])}</span>')
        st.markdown(msg["content"])

        trace_steps = msg.get("trace_steps", [])
        total_dur = msg.get("total_duration_ms", 0.0) or sum(s.get("duration_ms", 0.0) for s in trace_steps)
        if trace_steps:
            with st.expander(f"How this was answered ({len(trace_steps)} steps, {total_dur:.0f} ms)"):
                for s in trace_steps:
                    render_html(f"""
                    <div class="rag-chip" style="margin-bottom: 6px;">
                        <strong>{esc(s['node_name'])}</strong>, {s['duration_ms']:.0f} ms<br/>{esc(s.get('summary', ''))}
                    </div>""")
                if msg.get("trace_id"):
                    st.caption(f"Trace {msg['trace_id'][:8]} is saved in the database.")

        p_facts = msg.get("profile_facts", [])
        j_chunks = msg.get("rag_chunks", [])
        if p_facts or j_chunks:
            parts = []
            if p_facts:
                parts.append(f"{len(p_facts)} profile fact{'s' if len(p_facts) != 1 else ''}")
            if j_chunks:
                parts.append(f"{len(j_chunks)} search match{'es' if len(j_chunks) != 1 else ''}")
            with st.expander("Search matches considered (" + ", ".join(parts) + ")"):
                for p in p_facts:
                    score_val = p.get("relevance", p.get("score", 0.0))
                    render_html(f"""
                    <div class="rag-chip" style="margin-bottom: 6px;">
                        <span class="profile-cat-badge">{esc(p['category'])}</span> <strong>{esc(p['title'])}</strong>, relevance {score_val:.2f}
                    </div>""")
                for c in j_chunks:
                    render_html(f"""
                    <div class="rag-chip" style="margin-bottom: 6px;">
                        <strong>{esc(c['company'])}</strong>, {esc(c['job_title'])} ({esc(c.get('event_type', ''))}), score {c.get('score', 0.0):.2f}
                    </div>""")


with tab_chat:
    if "chat_messages" not in st.session_state or not st.session_state.chat_messages:
        st.session_state.chat_messages = [{
            "role": "assistant",
            "content": (
                "Ask about your applications, or tell me to save a job or log an update. "
                "For exact questions like \"who did I apply to on 13 Nov?\" I check the database directly."
            ),
            "timestamp": datetime.now().strftime("%I:%M %p"),
            "trace_steps": [], "rag_chunks": [], "profile_facts": [],
        }]

    h1, h2 = st.columns([5, 1])
    with h1:
        render_html('<div class="chat-title">Assistant</div><div class="chat-sub">Answers say whether they came from your database or from search.</div>')
    with h2:
        if st.button("Clear chat", key="btn_clear_chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    if len(st.session_state.chat_messages) <= 1:
        peak_day, peak_n = max(ui.applications_per_day(all_jobs, 30, TODAY), key=lambda x: x[1], default=(None, 0))
        starters = []
        if peak_n:
            starters.append((f"Who did I apply to on {peak_day.strftime('%d %b')}?",
                             f"List all the jobs I applied on {peak_day.day} {peak_day.strftime('%b %Y')}"))
        starters += [
            ("Which applications have gone quiet?", "Which applications have been inactive for more than 10 days?"),
            ("What is coming up soon?", "What are my upcoming interviews and deadlines?"),
            ("Which saved jobs fit my skills?", "How do my skills match my saved jobs?"),
        ]
        s_cols = st.columns(2)
        for i, (label, prompt_text) in enumerate(starters[:4]):
            if s_cols[i % 2].button(label, key=f"starter_{i}", use_container_width=True):
                st.session_state["pending_chat_prompt"] = prompt_text
                st.rerun()

    for msg in st.session_state.chat_messages:
        render_message(msg)

    chat_input_val = st.chat_input("Ask about your applications or log an update")
    active_prompt = chat_input_val or st.session_state.pop("pending_chat_prompt", None)

    if active_prompt:
        chat_history = [
            {"role": m.get("role", "user"), "content": m.get("content", "")}
            for m in st.session_state.chat_messages
        ][-6:]
        st.session_state.chat_messages.append({
            "role": "user", "content": active_prompt,
            "timestamp": datetime.now().strftime("%I:%M %p"),
            "trace_steps": [], "rag_chunks": [], "profile_facts": [],
        })
        with st.chat_message("user"):
            st.markdown(active_prompt)
        with st.chat_message("assistant"):
            with st.spinner("Working on it..."):
                graph_res = lg_agent.run(active_prompt, history=chat_history)

        label, kind = ui.source_tag(graph_res.get("tool_results", []), graph_res.get("rag_chunks", []))
        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": graph_res.get("final_answer", "*No answer generated.*"),
            "timestamp": datetime.now().strftime("%I:%M %p"),
            "trace_id": graph_res.get("trace_id", ""),
            "total_duration_ms": graph_res.get("total_duration_ms", 0.0),
            "trace_steps": graph_res.get("trace_steps", []),
            "rag_chunks": graph_res.get("rag_chunks", []),
            "profile_facts": graph_res.get("profile_facts", []),
            "source_label": label, "source_kind": kind,
        })
        st.rerun()

with tab_dev:
    st.caption("Tools for debugging the agent. You will not need these day to day.")
    tab_langgraph, tab_mcp, tab_evals = st.tabs(["Trace lab", "MCP and calendar", "Evaluations"])

# -------------------------------------------------------------
# TAB 4: Candidate Context & Personal Profile RAG
# -------------------------------------------------------------
with tab_profile:
    profile_entries = db.list_profile_entries()

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    p_col1.metric("Indexed Facts", len(profile_entries))
    p_skills_count = len([e for e in profile_entries if e.category == ProfileCategory.SKILL])
    p_col2.metric("Technical Skills", p_skills_count)
    p_exp_count = len([e for e in profile_entries if e.category == ProfileCategory.EXPERIENCE])
    p_col3.metric("Experience Blocks", p_exp_count)
    p_pref_count = len([e for e in profile_entries if e.category == ProfileCategory.PREFERENCE])
    p_col4.metric("Preferences & Bio", p_pref_count)

    st.markdown("---")

    col_add_fact, col_import_resume = st.columns(2)

    with col_add_fact:
        st.markdown("##### Add Profile Fact")
        with st.form("add_personal_fact_form", clear_on_submit=True):
            cat_options = [c.value for c in ProfileCategory]
            fact_cat = st.selectbox("Category", cat_options)
            fact_title = st.text_input("Headline*", placeholder="Distributed Systems & Kafka Expertise")
            fact_content = st.text_area(
                "Context Details*",
                height=90,
                placeholder="6+ years architecting event-driven microservices handling 50k QPS..."
            )
            fact_tags = st.text_input("Tags (comma separated)", placeholder="kafka, microservices, backend")
            submitted_fact = st.form_submit_button("Index into Personal RAG")

            if submitted_fact:
                if not fact_title or not fact_content:
                    st.error("Title and Content are required.")
                else:
                    out = agent.run_tool(
                        "save_personal_fact",
                        category=fact_cat,
                        title=fact_title,
                        content=fact_content,
                        tags=fact_tags
                    )
                    if fmt.is_error(out):
                        st.error(fmt.tool_message(out))
                    else:
                        st.success("Personal context indexed.")
                        st.rerun()

    with col_import_resume:
        st.markdown("##### Ingest Resume or Bio")
        with st.form("resume_import_form", clear_on_submit=True):
            resume_text = st.text_area(
                "Paste Resume / Bio Markdown or Text",
                height=150,
                placeholder="Paste work experience, STAR achievements, or skill summaries here..."
            )
            submitted_resume = st.form_submit_button("Auto-Chunk & Ingest")

            if submitted_resume:
                if not resume_text or len(resume_text.strip()) < 20:
                    st.error("Please provide at least a couple sentences of text.")
                else:
                    count = personal_rag.import_resume_text(resume_text)
                    st.success(f"Indexed {count} personal background chunks.")
                    st.rerun()

    st.markdown("---")
    st.markdown("##### Semantic Retrieval Test")
    test_query = st.text_input("Test semantic lookup across your profile", placeholder="e.g. What is my background with microservices?", label_visibility="collapsed")
    if test_query:
        retrieved_facts = personal_rag.retrieve(query=test_query, top_k=3)
        if not retrieved_facts:
            st.caption("No matching profile facts found.")
        else:
            for entry, score in retrieved_facts:
                render_html(f"""
                <div class="profile-card">
                    <span class="profile-cat-badge">{esc(entry.category.value)}</span>
                    <span style="font-size: 11px; color: #8A94A3; margin-left: 8px;">Relevance: {score:.3f}</span>
                    <div class="profile-title">{esc(entry.title)}</div>
                    <div class="profile-content">{esc(entry.content)}</div>
                </div>
                """)

    st.markdown("---")
    st.markdown("##### Existing Context Library")
    
    filter_cat = st.selectbox(
        "Category Filter",
        ["All"] + [c.value for c in ProfileCategory],
        key="filter_profile_cat",
        label_visibility="collapsed"
    )

    filtered_entries = profile_entries
    if filter_cat != "All":
        filtered_entries = [e for e in profile_entries if e.category.value == filter_cat]

    if not filtered_entries:
        st.caption("No facts found.")
    else:
        for entry in filtered_entries:
            with st.container():
                col_txt, col_del = st.columns([6, 1])
                with col_txt:
                    tag_str = f" • Tags: {', '.join(entry.tags)}" if entry.tags else ""
                    render_html(f"""
                    <div class="profile-card">
                        <span class="profile-cat-badge">{esc(entry.category.value)}</span>
                        <div class="profile-title">{esc(entry.title)}</div>
                        <div class="profile-content">{esc(entry.content)}</div>
                        <div style="font-size: 11px; color: #8A94A3; margin-top: 6px;">
                            Updated: {entry.updated_at.strftime('%Y-%m-%d')}{esc(tag_str)}
                        </div>
                    </div>
                    """)
                with col_del:
                    if st.button("Delete", key=f"del_fact_{entry.id}"):
                        db.delete_profile_entry(entry.id)
                        personal_rag.reindex()
                        st.rerun()

# -------------------------------------------------------------
# TAB 5: MCP & Integrations
# -------------------------------------------------------------
with tab_mcp:
    st.markdown("##### Model Context Protocol (MCP) Integration")
    st.caption("Standardized tools exposing your career pipeline and candidate memory to AI agents.")

    st.markdown("**1. Launch Local stdio MCP Server**")
    st.code("python main.py serve-mcp", language="bash")

    st.markdown("**2. Configure Claude Desktop or Antigravity IDE (`claude_desktop_config.json`)**")
    mcp_config = {
        "mcpServers": {
            "personal-job-agent": {
                "command": "python",
                "args": [
                    str(Config.BASE_DIR / "main.py"),
                    "serve-mcp"
                ]
            }
        }
    }
    st.code(json.dumps(mcp_config, indent=2), language="json")

    st.markdown("---")
    st.markdown("##### Google Calendar Event Generator")
    with st.form("google_calendar_form"):
        cal_summary = st.text_input("Event Title", placeholder="Technical Interview — Stripe")
        col_d, col_t = st.columns(2)
        with col_d:
            cal_date = st.date_input("Date", value=datetime.now().date() + timedelta(days=2))
        with col_t:
            cal_time = st.time_input("Time (UTC)", value=datetime.strptime("14:00", "%H:%M").time())
        cal_duration = st.number_input("Duration (minutes)", min_value=15, max_value=240, value=60)
        cal_loc = st.text_input("Meeting Link / Location", value="Google Meet")
        cal_desc = st.text_area("Agenda / Notes", value="System design and architecture discussion.")
        btn_create_cal = st.form_submit_button("Generate Calendar Invite")

        if btn_create_cal:
            dt_combined = datetime.combine(cal_date, cal_time).replace(tzinfo=timezone.utc)
            invite_res = GoogleToolsBridge.generate_calendar_invite(
                summary=cal_summary,
                start_time=dt_combined,
                duration_minutes=cal_duration,
                description=cal_desc,
                location=cal_loc
            )
            st.success("Calendar invite prepared.")
            st.markdown(f"👉 **[Add to Google Calendar]({invite_res['google_calendar_url']})**")
            st.caption(f"Saved `.ics` file: `{invite_res['ics_file_path']}`")

# -------------------------------------------------------------
# TAB 6: LangGraph & Live Trace Lab
# -------------------------------------------------------------
with tab_langgraph:
    st.markdown("##### LangGraph StateGraph & Execution Trace Lab")
    st.caption("Experimental stateful agent architecture with real-time observable node tracing, state inspectability, and latency metrics.")

    # Graph Topology Visualizer
    with st.expander("View StateGraph Architecture (Topology & Routing)", expanded=False):
        st.markdown("""
        ```mermaid
        graph LR
            START([START]) --> A[agent_reasoning<br/><i>Intent, Tool & Search Routing</i>]
            A -->|Requires Tool?| T[execute_tools<br/><i>SQLite CRUD & Calendar</i>]
            A -->|Search requested| R[retrieve_context<br/><i>Timeline and/or Profile RAG</i>]
            A -->|Direct Answer| S[synthesize_answer<br/><i>LLM Final Synthesis</i>]
            T -->|Search also requested| R
            T --> S
            R --> S
            S --> END([END])

            classDef node fill:#1e293b,stroke:#3b82f6,stroke-width:1.5px,color:#f8fafc;
            classDef start fill:#047857,stroke:#10b981,color:#fff;
            classDef endNode fill:#b91c1c,stroke:#ef4444,color:#fff;
            class START start;
            class END endNode;
            class R,A,T,S node;
        ```
        """)
        st.caption("Graph defined with `StateGraph(LangGraphJobState)` in `src/langgraph_agent.py`.")

    st.markdown("---")
    st.markdown("##### Run Query Through Graph")

    # Sample Quick Prompts
    col_p1, col_p2, col_p3 = st.columns(3)
    sample_q = ""
    if col_p1.button("🎓 Coursework vs SingHealth Role", use_container_width=True):
        st.session_state["graph_input_query"] = "How does my coursework in machine learning and web data fit the SingHealth Data Engineer role?"
    if col_p2.button("⏱️ Next Deadlines & Follow-ups", use_container_width=True):
        st.session_state["graph_input_query"] = "What upcoming deadlines or next actions do I have across all my applications?"
    if col_p3.button("📊 Application Funnel & Stagnancy", use_container_width=True):
        st.session_state["graph_input_query"] = "Show me my application conversion metrics and any roles that have been stagnant for 10+ days."

    default_val = st.session_state.get("graph_input_query", "How does my machine learning coursework at NUS match my open applications?")
    graph_query = st.text_area("Question / Prompt for LangGraph", value=default_val, height=75)

    btn_run_graph = st.button("🚀 Execute Graph with Full Trace", type="primary")

    if btn_run_graph and graph_query:
        with st.spinner("Traversing LangGraph StateGraph..."):
            t_start = time.perf_counter()
            graph_result = lg_agent.run(graph_query)
            total_duration = (time.perf_counter() - t_start) * 1000

        st.session_state["last_graph_result"] = graph_result
        st.session_state["last_graph_duration"] = total_duration

    if "last_graph_result" in st.session_state:
        res = st.session_state["last_graph_result"]
        dur = st.session_state.get("last_graph_duration", 0.0)
        trace_steps = res.get("trace_steps", [])

        # Trace KPI Metrics Row
        t_col1, t_col2, t_col3, t_col4 = st.columns(4)
        t_col1.metric("Total Graph Latency", f"{dur:.1f} ms")
        t_col2.metric("Nodes Traversed", len(trace_steps))
        t_col3.metric("RAG Chunks Injected", len(res.get("rag_chunks", [])))
        t_col4.metric("Engine Provider", lg_agent.base_agent.get_status_label().split()[0])

        st.markdown("---")
        st.markdown("##### Final Synthesized Output")
        with st.container(border=True):
            st.markdown(res.get("final_answer", "*No output produced.*"))

        st.markdown("---")
        st.markdown("##### ⏱️ Observable Execution Trace Waterfall")
        st.caption("Chronological execution log of state transitions across each individual node.")

        for step in trace_steps:
            with st.container(border=True):
                col_name, col_time = st.columns([4, 1])
                with col_name:
                    st.markdown(f"**Step {step['step_id']}: `{step['node_name']}`**")
                    st.caption(f"{step['summary']}")
                with col_time:
                    render_html(f"""
                    <div style="text-align: right;">
                        <span class="job-tag" style="background: rgba(59, 130, 246, 0.1); color: #2447D6; border: 1px solid rgba(59, 130, 246, 0.25);">
                            {step['duration_ms']:.1f} ms
                        </span>
                        <div style="font-size: 10px; color: #8A94A3; margin-top: 2px;">{step['timestamp']}</div>
                    </div>
                    """)

                with st.expander("🔍 Inspect Node Inputs & State Outputs", expanded=False):
                    c_in, c_out = st.columns(2)
                    with c_in:
                        st.markdown("**Node Inputs:**")
                        st.json(step.get("inputs", {}))
                    with c_out:
                        st.markdown("**Node Outputs:**")
                        st.json(step.get("outputs", {}))

        st.markdown("---")
        with st.expander("☁️ Connect to LangSmith Cloud Dashboard (Remote Tracing)", expanded=False):
            st.markdown("""
            You can automatically beam every graph execution directly to **LangSmith** by adding your LangSmith API key to your `.env` file:
            ```bash
            LANGCHAIN_TRACING_V2=true
            LANGCHAIN_API_KEY=lsv2_pt_your_langsmith_key_here
            LANGCHAIN_PROJECT=personal-job-agent
            ```
            Once configured, all runs, token counts, and interactive traces are viewable at [**smith.langchain.com**](https://smith.langchain.com).
            """)

    # Persistent Traces Database Viewer
    st.markdown("---")
    st.markdown("##### Saved Execution Traces (Permanent SQLite Store)")
    st.caption("All LangGraph runs executed in the Normal Chat and Trace Lab are permanently archived.")

    saved_traces = db.get_langgraph_traces(limit=25)
    if not saved_traces:
        st.info("No saved traces found in database. Run a query above or send a message in the Agent Assistant tab!")
    else:
        st.markdown(f"Found **{len(saved_traces)}** persisted graph traces in `langgraph_traces` table:")
        trace_options = {
            f"{t['created_at'][:19].replace('T', ' ')} — {t['query'][:60]}... ({t['total_duration_ms']:.1f}ms)": t
            for t in saved_traces
        }
        selected_trace_key = st.selectbox("Select historical trace to inspect:", list(trace_options.keys()), key="select_hist_trace")
        if selected_trace_key:
            ht = trace_options[selected_trace_key]
            with st.container(border=True):
                h_c1, h_c2, h_c3 = st.columns([3, 1, 1])
                h_c1.markdown(f"**Query:** *{ht['query']}*")
                h_c2.markdown(f"**Duration:** `{ht['total_duration_ms']:.1f} ms`")
                h_c3.markdown(f"**Trace ID:** `{ht['id'][:8]}...`")

                with st.expander("View Saved Synthesized Answer", expanded=False):
                    st.markdown(ht.get("final_answer", "*No answer*"))

                st.markdown(f"**Traversed Nodes ({len(ht.get('trace_steps', []))} steps):**")
                for s in ht.get("trace_steps", []):
                    render_html(f"""
                    <div class="rag-chip" style="margin-bottom: 6px;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <strong>Step {s['step_id']}: <code>{esc(s['node_name'])}</code></strong>
                            <span style="color: #2447D6; font-weight: 600;">{s['duration_ms']:.1f} ms</span>
                        </div>
                        <div style="color: #5B6778; font-size: 11px; margin-top: 3px;">{esc(s.get('summary', ''))}</div>
                    </div>
                    """)

# -------------------------------------------------------------
# TAB 7: Automated RAG & Agent Evaluations
# -------------------------------------------------------------
with tab_evals:
    from src.evals.harness import run_evals

    st.markdown("##### Automated RAG & Agent Evaluation Harness")
    st.caption("Runs against an isolated, deterministic fixture database — never touches your live job data.")

    ev_col1, ev_col2 = st.columns([2, 1])
    with ev_col1:
        eval_suite = st.selectbox(
            "Suite",
            ["retrieval", "routing", "e2e", "all"],
            help="'retrieval' runs offline; 'routing', 'e2e', and 'all' call your configured LLM.",
            key="eval_suite_select",
        )
    with ev_col2:
        st.write("")
        run_eval_btn = st.button("Run Evaluation", type="primary", key="btn_run_eval")

    if run_eval_btn:
        with st.spinner(f"Running '{eval_suite}' evaluation suite..."):
            report = run_evals(suite=eval_suite, db_for_history=db, save=True)
        st.session_state["last_eval_report"] = report
        if report["passed_threshold"]:
            st.success(f"Eval complete: {report['pass_rate'] * 100:.1f}% pass rate")
        else:
            st.warning(f"Eval below threshold ({report['pass_rate'] * 100:.1f}% < {report['threshold'] * 100:.0f}%)")

    history = db.get_eval_runs(limit=20)
    if history:
        latest = history[0]
        prev = next((r for r in history[1:] if r["suite"] == latest["suite"]), None)
        lm = latest.get("metrics", {})

        k1, k2, k3, k4 = st.columns(4)
        delta_pr = f"{(latest['pass_rate'] - prev['pass_rate']) * 100:+.1f}%" if prev else None
        k1.metric("Latest Pass Rate", f"{latest['pass_rate'] * 100:.1f}%", delta=delta_pr)
        k2.metric("Hit@K / MRR", f"{lm.get('hit_at_k', 0):.2f} / {lm.get('mrr', 0):.2f}" if "hit_at_k" in lm else "—")
        k3.metric("Routing / Grounded", f"{lm.get('routing_accuracy', lm.get('groundedness_rate', 0)) * 100:.0f}%" if ("routing_accuracy" in lm or "groundedness_rate" in lm) else "—")
        k4.metric("p50 / p95 Latency", f"{lm.get('p50_ms', 0):.0f} / {lm.get('p95_ms', 0):.0f} ms")

        failures = [c for c in latest.get("cases", []) if not c.get("passed")]
        if failures:
            with st.expander(f"Failing Cases ({len(failures)})", expanded=True):
                for c in failures:
                    st.markdown(f"- **`[{c.get('suite')}] {c.get('id')}`**: {c.get('reason')}")
        else:
            st.info(f"All {lm.get('total_cases', 0)} cases passed in the latest `{latest['suite']}` run.")

        with st.expander("Eval Run History", expanded=False):
            hist_rows = [
                {
                    "Time": r["created_at"][:19].replace("T", " "),
                    "Suite": r["suite"],
                    "Pass Rate": f"{r['pass_rate'] * 100:.1f}%",
                    "Cases": f"{r['metrics'].get('passed_cases', 0)}/{r['metrics'].get('total_cases', 0)}",
                    "p95 (ms)": r["metrics"].get("p95_ms", 0),
                    "Provider": r["provider"],
                }
                for r in history
            ]
            st.dataframe(hist_rows, use_container_width=True, hide_index=True)
    else:
        st.info("No evaluation runs recorded yet. Click **Run Evaluation** above or run `python main.py eval`.")

