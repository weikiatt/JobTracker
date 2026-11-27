import pandas as pd
from datetime import datetime, timezone

from src.integrations.sheets_sync import (
    GoogleSheetsSyncEngine, UNDATED, parse_sheet_date, parse_sheet_status
)
from src.models import JobStatus
from src.storage.database import Database


class _FakeSheet:
    def __init__(self, headers, rows):
        self._headers = headers
        self._rows = rows
        self.updates = []

    def row_values(self, row_idx):
        return self._headers if row_idx == 1 else []

    def get_all_records(self):
        return [dict(zip(self._headers, r)) for r in self._rows]

    def update_cell(self, row, col, value):
        self.updates.append((row, col, value))


def test_push_status_update_matches_role_and_header_columns(tmp_path, monkeypatch):
    # Reordered columns: Notes=1, Role=2, Company=3, Status=4 (not the old hardcoded 4 & 9)
    fake_sheet = _FakeSheet(
        headers=["Notes", "Role", "Company", "Status"],
        rows=[
            ["initial", "Software Engineer", "Google", "Applied"],
            ["referral", "Data Engineer", "Google", "Saved"],
        ],
    )
    engine = GoogleSheetsSyncEngine(db=Database(db_path=tmp_path / "sheets.db"))
    monkeypatch.setattr(engine, "_get_gspread_sheet", lambda: fake_sheet)

    res = engine.push_status_update(
        company="Google",
        title="Data Engineer",
        new_status="Interviewing",
        notes="HR screen booked",
    )

    assert res["status"] == "success"
    # Row 3 is Data Engineer (Row 1 = header, Row 2 = Software Engineer); Status=col 4, Notes=col 1
    assert fake_sheet.updates == [
        (3, 4, "Interviewing"),
        (3, 1, "referral; HR screen booked"),
    ]


def test_push_status_update_errors_when_status_column_missing(tmp_path, monkeypatch):
    fake_sheet = _FakeSheet(
        headers=["Company", "Role"],
        rows=[["Google", "Data Engineer"]],
    )
    engine = GoogleSheetsSyncEngine(db=Database(db_path=tmp_path / "sheets.db"))
    monkeypatch.setattr(engine, "_get_gspread_sheet", lambda: fake_sheet)

    res = engine.push_status_update(company="Google", title="Data Engineer", new_status="Applied")
    assert res["status"] == "error"
    assert fake_sheet.updates == []


def test_parse_sheet_date_and_status():
    assert parse_sheet_date("13/11/2026") == datetime(2026, 11, 13, tzinfo=timezone.utc)
    assert parse_sheet_date("2026-11-13") == datetime(2026, 11, 13, tzinfo=timezone.utc)
    assert parse_sheet_date("") == UNDATED
    assert parse_sheet_date(None) == UNDATED

    assert parse_sheet_status("HR Screening") == JobStatus.SCREENING
    assert parse_sheet_status("Technical Round") == JobStatus.TECHNICAL_INTERVIEW
    assert parse_sheet_status("Offer received") == JobStatus.OFFER
    assert parse_sheet_status("") == JobStatus.APPLIED


def test_pull_sync_creates_dedupes_and_updates(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "pull.db")
    engine = GoogleSheetsSyncEngine(db=db, sheet_url="https://docs.google.com/spreadsheets/d/abc123/edit")

    df1 = pd.DataFrame([
        {"Company": "Stripe", "Role": "Backend Eng", "Application Date": "13/11/2026", "Status": "Applied"},
        {"Company": "Stripe", "Role": "", "Application Date": "", "Status": "Saved"},
        {"Company": "", "Role": "Ignored", "Application Date": "", "Status": "Applied"},
    ])
    monkeypatch.setattr(pd, "read_csv", lambda url: df1)

    res1 = engine.pull_sync()
    assert res1["status"] == "success"
    assert res1["created"] == 2
    assert res1["skipped"] == 1
    assert db.count_jobs() == 2

    # Second sync: first row changes status, second row is unchanged
    df2 = pd.DataFrame([
        {"Company": "Stripe", "Role": "Backend Eng", "Application Date": "13/11/2026", "Status": "Screening"},
        {"Company": "Stripe", "Role": "", "Application Date": "", "Status": "Saved"},
    ])
    monkeypatch.setattr(pd, "read_csv", lambda url: df2)

    res2 = engine.pull_sync()
    assert res2["created"] == 0
    assert res2["updated"] == 1
    assert res2["skipped"] == 1
    assert db.count_jobs() == 2


def test_push_surfaces_auth_error_when_credentials_fail(tmp_path, monkeypatch):
    engine = GoogleSheetsSyncEngine(db=Database(db_path=tmp_path / "auth.db"))

    def _fail_auth(self):
        self._last_auth_error = "ValueError: bad service account"
        return None

    monkeypatch.setattr(GoogleSheetsSyncEngine, "_get_gspread_sheet", _fail_auth)
    res = engine.push_new_job(company="Acme", title="SWE")
    assert res["status"] == "error"
    assert "bad service account" in res["message"]
