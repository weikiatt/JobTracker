import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env file
dotenv_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=dotenv_path, override=True)

PLACEHOLDER_KEYS = {"", "your_anthropic_api_key_here", "your_gemini_api_key_here", "your_key_here", "PLACEHOLDER"}


def _clean(value: Optional[str]) -> str:
    return (value or "").strip().strip('"').strip("'")


def _read_settings(path: Path) -> Dict[str, Any]:
    """Settings saved from the dashboard. Missing or unreadable file means no overrides."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class Config:
    BASE_DIR: Path = BASE_DIR

    # Keys saved from the dashboard live here (git-ignored). They override .env.
    SETTINGS_FILE: Path = BASE_DIR / "data" / "user_settings.json"

    # API keys. Precedence: dashboard settings > .env
    GEMINI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    # Optional preference when both providers have a key: "gemini" or "anthropic"
    AI_PROVIDER: str = ""

    # Model configuration
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    ANTHROPIC_MODEL: str = "claude-3-5-sonnet-20241022"
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip()

    # SQLite Database path
    DB_RELATIVE_PATH: str = os.getenv("JOB_AGENT_DB_PATH", "data/job_tracker.db").strip()
    DB_PATH: Path = BASE_DIR / DB_RELATIVE_PATH

    # LangSmith observability (off by default; enable with LANGSMITH_TRACING=true)
    LANGSMITH_TRACING: bool = os.getenv("LANGSMITH_TRACING", "false").strip().lower() == "true"
    LANGSMITH_API_KEY: str = _clean(os.getenv("LANGSMITH_API_KEY"))
    LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "personal-job-agent").strip()
    LANGSMITH_ENDPOINT: str = os.getenv("LANGSMITH_ENDPOINT", "").strip()

    # Google Sheets 2-Way Sync configuration
    GOOGLE_SHEET_URL: str = os.getenv("GOOGLE_SHEET_URL", "").strip()
    GOOGLE_SERVICE_ACCOUNT_FILE: str = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "credentials.json").strip()

    # ---------------- settings: load / save ----------------

    @classmethod
    def reload(cls) -> None:
        """
        Re-read .env and the dashboard settings file, updating this class IN PLACE.
        Every module that imported Config sees the new values (reloading the module
        instead would create a second Config class that other modules never see).
        """
        load_dotenv(dotenv_path=dotenv_path, override=True)
        s = _read_settings(cls.SETTINGS_FILE)

        cls.GEMINI_API_KEY = _clean(s.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY"))
        cls.ANTHROPIC_API_KEY = _clean(s.get("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY"))
        cls.AI_PROVIDER = _clean(s.get("AI_PROVIDER") or os.getenv("AI_PROVIDER")).lower()
        cls.GEMINI_MODEL = _clean(s.get("GEMINI_MODEL") or os.getenv("GEMINI_MODEL")) or "gemini-3.5-flash-lite"
        cls.ANTHROPIC_MODEL = (
            _clean(s.get("ANTHROPIC_MODEL") or os.getenv("ANTHROPIC_MODEL")) or "claude-3-5-sonnet-20241022"
        )
        cls.GOOGLE_SHEET_URL = _clean(s.get("GOOGLE_SHEET_URL") or os.getenv("GOOGLE_SHEET_URL"))
        cls.GOOGLE_SERVICE_ACCOUNT_FILE = (
            _clean(s.get("GOOGLE_SERVICE_ACCOUNT_FILE") or os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")) or "credentials.json"
        )
        tracing_raw = _clean(str(s.get("LANGSMITH_TRACING") if "LANGSMITH_TRACING" in s else os.getenv("LANGSMITH_TRACING", "false")))
        cls.LANGSMITH_TRACING = tracing_raw.lower() == "true"
        cls.LANGSMITH_API_KEY = _clean(s.get("LANGSMITH_API_KEY") or os.getenv("LANGSMITH_API_KEY"))
        cls.LANGSMITH_PROJECT = _clean(s.get("LANGSMITH_PROJECT") or os.getenv("LANGSMITH_PROJECT")) or "personal-job-agent"
        cls.LANGSMITH_ENDPOINT = _clean(s.get("LANGSMITH_ENDPOINT") or os.getenv("LANGSMITH_ENDPOINT"))

        # Bridge LangSmith settings into os.environ so LangChain/LangGraph pick up UI changes immediately.
        if cls.is_langsmith_enabled():
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGSMITH_API_KEY"] = cls.LANGSMITH_API_KEY
            os.environ["LANGSMITH_PROJECT"] = cls.LANGSMITH_PROJECT
            if cls.LANGSMITH_ENDPOINT:
                os.environ["LANGSMITH_ENDPOINT"] = cls.LANGSMITH_ENDPOINT
        else:
            os.environ["LANGSMITH_TRACING"] = "false"

    @classmethod
    def service_account_path(cls) -> Path:
        p = Path(cls.GOOGLE_SERVICE_ACCOUNT_FILE or "credentials.json")
        return p if p.is_absolute() else (cls.BASE_DIR / p)

    @classmethod
    def save_service_account_json(cls, raw_json: str) -> tuple[bool, str]:
        """Validate and save a Google service-account JSON file locally (git-ignored)."""
        try:
            data = json.loads(raw_json)
        except Exception:
            return False, "Invalid JSON file."
        if not isinstance(data, dict) or data.get("type") != "service_account" or not data.get("client_email"):
            return False, "Not a valid Google service-account JSON (missing type/client_email)."
        target = cls.service_account_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
        return True, f"Saved credentials for {data['client_email']}."

    @classmethod
    def save_user_settings(cls, updates: Dict[str, Optional[str]]) -> None:
        """
        Merge `updates` into the settings file and apply them immediately.
        A value of None or "" removes that setting (falling back to .env).
        """
        current = _read_settings(cls.SETTINGS_FILE)
        for key, value in updates.items():
            value = _clean(value) if value is not None else ""
            if value:
                current[key] = value
            else:
                current.pop(key, None)

        cls.SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        cls.SETTINGS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
        try:
            os.chmod(cls.SETTINGS_FILE, 0o600)  # owner-only where the OS supports it
        except OSError:
            pass
        cls.reload()

    @classmethod
    def key_source(cls, provider: str) -> str:
        """Where the active key for a provider comes from: 'dashboard', '.env' or 'none'."""
        name = "GEMINI_API_KEY" if provider == "gemini" else "ANTHROPIC_API_KEY"
        if _clean(_read_settings(cls.SETTINGS_FILE).get(name)):
            return "dashboard"
        if _clean(os.getenv(name)) not in PLACEHOLDER_KEYS:
            return ".env"
        return "none"

    @staticmethod
    def mask_key(key: str) -> str:
        """Show just enough of a key to recognise it."""
        if not key:
            return ""
        return f"{key[:4]}...{key[-4:]}" if len(key) > 10 else "****"

    # ---------------- provider selection ----------------

    @classmethod
    def get_provider_and_key(cls) -> tuple[str, str]:
        """
        Determines the active AI provider ('anthropic' or 'gemini') and key.
        If both have a key, AI_PROVIDER decides; otherwise Anthropic is checked first.
        A Google key pasted into ANTHROPIC_API_KEY (older setups) is treated as Gemini.
        """
        anthropic_key = cls.ANTHROPIC_API_KEY if cls.ANTHROPIC_API_KEY not in PLACEHOLDER_KEYS else ""
        gemini_key = cls.GEMINI_API_KEY if cls.GEMINI_API_KEY not in PLACEHOLDER_KEYS else ""

        if anthropic_key and not anthropic_key.startswith("sk-ant"):
            gemini_key = gemini_key or anthropic_key
            anthropic_key = ""

        keys = {"anthropic": anthropic_key, "gemini": gemini_key}
        order = ["anthropic", "gemini"]
        if cls.AI_PROVIDER in keys:
            order = [cls.AI_PROVIDER] + [p for p in order if p != cls.AI_PROVIDER]

        for provider in order:
            if keys[provider]:
                return (provider, keys[provider])
        return ("none", "")

    @classmethod
    def is_ai_active(cls) -> bool:
        provider, key = cls.get_provider_and_key()
        return provider != "none" and bool(key)

    @classmethod
    def is_gemini_key_valid(cls) -> bool:
        provider, key = cls.get_provider_and_key()
        return provider == "gemini" and bool(key)

    @classmethod
    def is_langsmith_enabled(cls) -> bool:
        """LangSmith tracing is on only when explicitly enabled and a key is present."""
        return cls.LANGSMITH_TRACING and bool(cls.LANGSMITH_API_KEY)

    @classmethod
    def ensure_directories(cls):
        """Ensure necessary storage directories exist."""
        cls.DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def check_api_key(provider: str, key: str) -> tuple[bool, str]:
    """
    Make one tiny request to check that a key works. Returns (ok, message).
    Used by the dashboard's "Test key" button; never raises.
    """
    key = _clean(key)
    if not key:
        return False, "Enter a key first."
    try:
        if provider == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=key)
            client.messages.create(
                model=Config.ANTHROPIC_MODEL, max_tokens=5,
                messages=[{"role": "user", "content": "ping"}],
            )
        else:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=key)
            client.models.generate_content(
                model=Config.GEMINI_MODEL, contents="ping",
                config=types.GenerateContentConfig(max_output_tokens=5),
            )
        return True, "Key works."
    except Exception as e:
        text = str(e)
        lowered = text.lower()
        if any(w in lowered for w in ("api key", "api_key", "401", "403", "permission", "unauthorized", "invalid")):
            return False, "The provider rejected this key. Check that it was copied in full."
        if "429" in text or "quota" in lowered:
            return True, "Key is valid, but the provider reports a quota or rate limit right now."
        return False, f"Could not verify the key: {text[:160]}"


# Apply .env + dashboard settings (also bridges LangSmith env vars)
Config.reload()

# Initialize directories
Config.ensure_directories()
