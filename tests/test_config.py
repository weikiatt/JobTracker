import json
import pytest

from src.config import Config


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Point Config at a temporary settings file and clean env, then restore."""
    monkeypatch.setattr(Config, "SETTINGS_FILE", tmp_path / "user_settings.json")
    monkeypatch.setattr(Config, "BASE_DIR", tmp_path)
    for name in (
        "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "AI_PROVIDER",
        "GOOGLE_SHEET_URL", "GOOGLE_SERVICE_ACCOUNT_FILE",
        "LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)
    # Stop reload() from re-reading the real .env during the test
    monkeypatch.setattr("src.config.load_dotenv", lambda *a, **k: None)
    Config.reload()
    yield tmp_path / "user_settings.json"
    monkeypatch.undo()
    Config.reload()


def test_no_key_means_local_mode(settings):
    assert Config.get_provider_and_key() == ("none", "")
    assert not Config.is_ai_active()


def test_saved_key_is_used_and_persisted(settings):
    Config.save_user_settings({"GEMINI_API_KEY": "  AIzaSy-test-key-1234  "})
    assert Config.get_provider_and_key() == ("gemini", "AIzaSy-test-key-1234")
    assert json.loads(settings.read_text())["GEMINI_API_KEY"] == "AIzaSy-test-key-1234"
    assert Config.key_source("gemini") == "dashboard"


def test_saved_key_overrides_env(settings, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key-aaaaaaaa")
    Config.reload()
    assert Config.get_provider_and_key()[1] == "env-key-aaaaaaaa"
    Config.save_user_settings({"GEMINI_API_KEY": "dashboard-key-bbbbbbbb"})
    assert Config.get_provider_and_key()[1] == "dashboard-key-bbbbbbbb"


def test_removing_saved_key_falls_back_to_env(settings, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key-aaaaaaaa")
    Config.save_user_settings({"GEMINI_API_KEY": "dashboard-key-bbbbbbbb"})
    Config.save_user_settings({"GEMINI_API_KEY": None})
    assert Config.get_provider_and_key()[1] == "env-key-aaaaaaaa"
    assert Config.key_source("gemini") == ".env"


def test_placeholder_keys_are_ignored(settings, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    Config.reload()
    assert Config.get_provider_and_key() == ("none", "")


def test_provider_preference_when_both_keys_exist(settings):
    Config.save_user_settings({
        "GEMINI_API_KEY": "gem-key-123456789",
        "ANTHROPIC_API_KEY": "sk-ant-key-123456789",
    })
    assert Config.get_provider_and_key()[0] == "anthropic"  # default order
    Config.save_user_settings({"AI_PROVIDER": "gemini"})
    assert Config.get_provider_and_key()[0] == "gemini"


def test_saving_one_key_keeps_the_other(settings):
    Config.save_user_settings({"GEMINI_API_KEY": "gem-key-123456789"})
    Config.save_user_settings({"ANTHROPIC_API_KEY": "sk-ant-key-123456789"})
    data = json.loads(settings.read_text())
    assert set(data) == {"GEMINI_API_KEY", "ANTHROPIC_API_KEY"}


def test_corrupt_settings_file_is_ignored(settings):
    settings.write_text("{not json")
    Config.reload()
    assert Config.get_provider_and_key() == ("none", "")


def test_mask_key_never_reveals_the_middle():
    masked = Config.mask_key("AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert masked == "AIza...WXYZ"
    assert Config.mask_key("short") == "****"
    assert Config.mask_key("") == ""


def test_sheet_url_and_langsmith_override_env(settings, monkeypatch):
    monkeypatch.setenv("GOOGLE_SHEET_URL", "https://docs.google.com/spreadsheets/d/env123")
    Config.reload()
    assert Config.GOOGLE_SHEET_URL == "https://docs.google.com/spreadsheets/d/env123"

    Config.save_user_settings({
        "GOOGLE_SHEET_URL": "https://docs.google.com/spreadsheets/d/ui456",
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "ls-test-key",
        "LANGSMITH_PROJECT": "my-proj",
    })
    assert Config.GOOGLE_SHEET_URL == "https://docs.google.com/spreadsheets/d/ui456"
    assert Config.is_langsmith_enabled() is True
    assert Config.LANGSMITH_PROJECT == "my-proj"


def test_save_service_account_json_validates_and_writes(settings, tmp_path):
    ok, _ = Config.save_service_account_json("{bad json")
    assert not ok

    ok, _ = Config.save_service_account_json('{"type": "other"}')
    assert not ok

    valid = json.dumps({"type": "service_account", "client_email": "bot@proj.iam.gserviceaccount.com"})
    ok, msg = Config.save_service_account_json(valid)
    assert ok
    assert "bot@proj.iam.gserviceaccount.com" in msg
    assert (tmp_path / "credentials.json").exists()
