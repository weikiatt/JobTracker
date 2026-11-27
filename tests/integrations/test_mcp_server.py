import pytest
import json
from src.storage.database import Database
from src.integrations.mcp_server import create_job_mcp_server


@pytest.fixture
def mcp_server(tmp_path, fake_embeddings):
    # Use a throwaway database so tests never write to the real job tracker
    return create_job_mcp_server(db=Database(db_path=tmp_path / "test_tracker.db"))


def test_mcp_save_and_retrieve_job(mcp_server):
    # Retrieve the save_job tool
    save_tool = mcp_server._tool_manager.get_tool("save_job")
    assert save_tool is not None

    res_json = save_tool.fn(
        title="Solutions Architect",
        company="Microsoft",
        location="Seattle, WA",
        salary_range="$200,000"
    )
    res = json.loads(res_json)
    assert res["status"] == "success"
    assert res["job"]["company"] == "Microsoft"

    # Now search via temporal_rag_search
    search_tool = mcp_server._tool_manager.get_tool("temporal_rag_search")
    search_res_json = search_tool.fn(query="Microsoft Architect", top_k=3)
    search_res = json.loads(search_res_json)
    assert search_res["retrieved_count"] > 0
    assert any("Microsoft" in c["company"] for c in search_res["chunks"])


def test_mcp_log_event_and_timeline(mcp_server):
    save_tool = mcp_server._tool_manager.get_tool("save_job")
    save_tool.fn(title="Engineering Director", company="Netflix")

    log_tool = mcp_server._tool_manager.get_tool("log_timeline_event")
    log_res_json = log_tool.fn(
        job_id_or_company="Netflix",
        event_type="Screening Call",
        title="Screening with Talent Partner",
        notes="Talked about engineering culture and team scope"
    )
    log_res = json.loads(log_res_json)
    assert log_res["status"] == "success"

    tl_tool = mcp_server._tool_manager.get_tool("get_job_timeline")
    tl_res_json = tl_tool.fn(job_id_or_company="Netflix")
    tl_res = json.loads(tl_res_json)
    assert len(tl_res["timeline_events"]) >= 1


def test_mcp_calendar_sync(mcp_server):
    cal_tool = mcp_server._tool_manager.get_tool("sync_calendar_reminder")
    res_json = cal_tool.fn(
        summary="Final Round with Google VP",
        start_time_iso="2026-11-15T15:00:00Z",
        duration_minutes=45
    )
    res = json.loads(res_json)
    assert res["status"] == "success"
    assert "google_calendar_url" in res
    assert "ics_file_path" in res


def test_mcp_rejects_invalid_dates(mcp_server):
    save_tool = mcp_server._tool_manager.get_tool("save_job")
    bad_job = json.loads(save_tool.fn(title="SWE", company="Acme", deadline="next Friday"))
    assert bad_job["status"] == "error"

    save_tool.fn(title="SWE", company="Acme")
    log_tool = mcp_server._tool_manager.get_tool("log_timeline_event")
    bad_evt = json.loads(log_tool.fn(
        job_id_or_company="Acme", event_type="Note Logged", title="Note", action_deadline_iso="not-a-date"
    ))
    assert bad_evt["status"] == "error"


def test_mcp_rejects_unknown_event_type_and_category(mcp_server):
    mcp_server._tool_manager.get_tool("save_job").fn(title="SWE", company="Acme")

    bad_evt = json.loads(mcp_server._tool_manager.get_tool("log_timeline_event").fn(
        job_id_or_company="Acme", event_type="Coffee Chat", title="Chat"
    ))
    assert bad_evt["status"] == "error"
    assert "Invalid event_type" in bad_evt["message"]

    bad_cat = json.loads(mcp_server._tool_manager.get_tool("save_personal_fact").fn(
        category="Hobbies", title="Chess", content="Play chess"
    ))
    assert bad_cat["status"] == "error"
    assert "Invalid category" in bad_cat["message"]

