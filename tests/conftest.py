"""Shared test setup."""
import pytest

from src.integrations.sheets_sync import GoogleSheetsSyncEngine


@pytest.fixture(autouse=True)
def never_write_to_google_sheets(monkeypatch):
    """
    save_job and update_job_status push a row to the user's real Google Sheet when
    credentials.json and GOOGLE_SHEET_URL are present. Tests must never do that.
    With no worksheet, every push returns "skipped".
    """
    monkeypatch.setattr(GoogleSheetsSyncEngine, "_get_gspread_sheet", lambda self: None)
