import pytest
from src.config import Config
from src.storage.database import Database
from src.agent.agent import JobAgent
from src.ui import formatters as fmt


@pytest.fixture
def agent(tmp_path):
    db_file = tmp_path / "agent_test.db"
    db = Database(db_path=db_file)
    return JobAgent(db=db)


@pytest.fixture
def no_keys(monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(Config, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(Config, "AI_PROVIDER", "")


def test_run_tool_is_the_single_path_for_cli_and_dashboard(agent):
    res = agent.run_tool(
        "save_job",
        title="Staff Prompt Engineer",
        company="OpenAI",
        salary_range="$250,000",
        skills="Python, LLMs, Evaluation"
    )
    assert not fmt.is_error(res)
    assert "OpenAI" in fmt.tool_message(res)
    assert [j.company for j in agent.db.list_jobs()] == ["OpenAI"]

    update_res = agent.run_tool("update_job_status", job_id_or_company="OpenAI",
                                new_status="Screening", reason="Passed resume screen")
    assert "Screening" in fmt.tool_message(update_res)


def test_run_tool_reports_bad_input_instead_of_raising(agent):
    assert fmt.is_error(agent.run_tool("save_job"))  # required title/company missing
    assert fmt.is_error(agent.run_tool("update_job_status", job_id_or_company="Nobody", new_status="Offer"))
    assert agent.db.list_jobs() == []


def test_no_api_key_says_so_and_runs_nothing(agent, no_keys):
    agent._gemini_client = None
    agent._anthropic_client = None
    answer = agent.ask("list my jobs")
    assert "No API key is configured" in answer
    assert agent.db.list_jobs() == []


def test_failed_api_call_reports_error(agent):
    class BrokenGemini:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                raise RuntimeError("API key not valid")

    agent._gemini_client = BrokenGemini()
    agent._anthropic_client = None
    agent.ai_config_error = lambda: None

    answer = agent.ask("list jobs")
    assert "Gemini request failed" in answer
    assert "API key not valid" in answer


def test_unusable_configured_key_says_no_working_key(agent, monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "some-key")
    monkeypatch.setattr(Config, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(Config, "AI_PROVIDER", "")
    agent._gemini_client = None
    agent._anthropic_client = None
    agent._init_clients = lambda: None  # stay unusable
    agent._init_error = "client could not start"

    answer = agent.ask("list jobs")
    assert "No working Gemini API key is configured" in answer


def test_status_label_when_no_key(agent, no_keys):
    agent._gemini_client = None
    agent._anthropic_client = None
    assert agent.get_status_label() == "No API key configured"


def test_agent_calendar_reminder(agent):
    cal_res = agent.run_tool(
        "sync_calendar_reminder",
        summary="Technical Interview at Figma",
        start_time_iso="2026-11-20T10:00:00Z",
        duration_minutes=60
    )
    msg = fmt.tool_message(cal_res)
    assert "Calendar event created" in msg
    assert "Google Calendar" in msg
