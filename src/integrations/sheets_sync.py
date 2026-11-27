"""
Google Sheets 2-Way Synchronization Engine.
Supports:
1. Tier 1 (Zero-setup Open Source): Read-sync directly via public/published CSV export URL.
2. Tier 2 (Authenticated 2-Way): Read and live-write back to Google Sheets via gspread + Service Account JSON.
"""

import logging
import os
import re
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

from src.config import Config
from src.storage.database import Database
from src.models import Job, TimelineEvent, JobStatus, EventType, get_current_utc


def extract_spreadsheet_id(url_or_id: str) -> str:
    """Extract standard Google Spreadsheet ID from full URL or return ID if raw."""
    if not url_or_id:
        return ""
    m = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url_or_id)
    if m:
        return m.group(1)
    return url_or_id.strip()


def _find_col(columns: List[str], candidates: List[str]) -> Optional[str]:
    """Return the first column name whose stripped lowercase form is in `candidates`."""
    return next((c for c in columns if c.strip().lower() in candidates), None)


def parse_sheet_status(raw_status: Optional[str]) -> JobStatus:
    """Map flexible free-text status from sheet to JobStatus enum."""
    if not raw_status or pd.isna(raw_status):
        return JobStatus.APPLIED
    s = str(raw_status).strip().lower()

    if any(k in s for k in ["saved", "wishlist", "to apply"]):
        return JobStatus.SAVED
    elif any(k in s for k in ["offer", "accepted"]):
        return JobStatus.OFFER
    elif any(k in s for k in ["reject", "unsuccessful"]):
        return JobStatus.REJECTED
    elif any(k in s for k in ["ghost", "no response", "inactive"]):
        return JobStatus.GHOSTED
    elif any(k in s for k in ["withdrawn", "dropped"]):
        return JobStatus.WITHDRAWN
    elif any(k in s for k in ["screen", "recruiter", "hr"]):
        return JobStatus.SCREENING
    elif any(k in s for k in ["technical", "tech interview", "coding"]):
        return JobStatus.TECHNICAL_INTERVIEW
    elif any(k in s for k in ["take-home", "take home", "assignment", "assessment"]):
        return JobStatus.TAKE_HOME
    elif any(k in s for k in ["final", "manager", "onsite"]):
        return JobStatus.FINAL_ROUND
    elif any(k in s for k in ["applied", "pending", "submitted"]):
        return JobStatus.APPLIED

    return JobStatus.APPLIED


# Stored for jobs with no date on the sheet. Sorts them last and never looks like "today".
UNDATED = datetime(1970, 1, 1, tzinfo=timezone.utc)


def parse_sheet_date(raw_date: Any) -> datetime:
    """
    Parse common Google Sheet date formats like 05/08/2026 (dd/mm), 2026-08-05, etc.
    Blank or unreadable values return UNDATED instead of today's date.
    """
    if raw_date is None or pd.isna(raw_date):
        return UNDATED
    date_str = str(raw_date).strip()
    if not date_str:
        return UNDATED
    for fmt in ["%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d %b %Y"]:
        try:
            dt = datetime.strptime(date_str, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return UNDATED


class GoogleSheetsSyncEngine:
    """
    Manages pulling job listings from Google Sheets into SQLite & Temporal RAG,
    and pushing updates back to Google Sheets.
    """

    def __init__(self, db: Optional[Database] = None, sheet_url: Optional[str] = None):
        self.db = db or Database()
        self.sheet_url = sheet_url or getattr(
            Config,
            "GOOGLE_SHEET_URL",
            os.getenv("GOOGLE_SHEET_URL", "")
        )
        self.spreadsheet_id = extract_spreadsheet_id(self.sheet_url)
        self.credentials_path = self._resolve_credentials_path()
        self._gspread_client = None
        self._sheet_instance = None
        self._last_auth_error: Optional[str] = None

    def _resolve_credentials_path(self) -> Optional[Path]:
        cred_filename = getattr(Config, "GOOGLE_SERVICE_ACCOUNT_FILE", os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "credentials.json"))
        p = Path(cred_filename)
        if not p.is_absolute():
            p = Config.BASE_DIR / cred_filename
        if p.exists() and p.is_file():
            return p
        return None

    def is_write_enabled(self) -> bool:
        """Check if authenticated 2-way write sync is available."""
        return self.credentials_path is not None

    def _get_gspread_sheet(self):
        """Lazy load authenticated gspread worksheet if credentials exist."""
        if not self.is_write_enabled():
            return None
        if self._sheet_instance is not None:
            return self._sheet_instance

        self._last_auth_error = None
        try:
            import gspread
            from google.oauth2.service_account import Credentials
            scopes = [
                "https://www.googleapis.com/auth/spreadsheets",
                "https://www.googleapis.com/auth/drive"
            ]
            creds = Credentials.from_service_account_file(str(self.credentials_path), scopes=scopes)
            client = gspread.authorize(creds)
            spreadsheet = client.open_by_key(self.spreadsheet_id)
            self._sheet_instance = spreadsheet.get_worksheet(0)
            return self._sheet_instance
        except Exception as e:
            logger.exception("Failed to open Google Sheet via gspread")
            self._last_auth_error = f"{type(e).__name__}: {e}"
            return None

    # =========================================================================
    # Direction 1: Pull from Google Sheets into SQLite & Temporal RAG
    # =========================================================================

    def pull_sync(self, enrich: bool = True) -> Dict[str, Any]:
        """
        Pulls all rows from Google Sheets, maps columns, and idempotently upserts
        into the local SQLite database. Works without credentials if sheet is viewable.
        """
        if not self.spreadsheet_id:
            return {"status": "error", "message": "No Spreadsheet ID configured."}

        # 1. Fetch dataframe (either via gspread or public CSV export)
        df = None
        fetch_source = "public_export"

        # Try gspread if configured
        sheet = self._get_gspread_sheet()
        if sheet:
            try:
                records = sheet.get_all_records()
                if records:
                    df = pd.DataFrame(records)
                    fetch_source = "gspread_api"
            except Exception:
                logger.exception("gspread get_all_records failed; falling back to CSV export")

        # Fallback to direct CSV export URL
        if df is None:
            csv_url = f"https://docs.google.com/spreadsheets/d/{self.spreadsheet_id}/export?format=csv&gid=0"
            try:
                df = pd.read_csv(csv_url)
            except Exception as e:
                return {
                    "status": "error",
                    "message": f"Failed to fetch Google Sheet. Check link/sharing permissions: {e}"
                }

        # Clean column names (strip whitespace)
        df.columns = [str(c).strip() for c in df.columns]

        # Ensure required Company column exists
        cols = list(df.columns)
        company_col = _find_col(cols, ["company", "company name", "organization"])
        if not company_col:
            return {
                "status": "error",
                "message": f"Could not find a 'Company' column. Available columns: {cols}"
            }

        title_col = _find_col(cols, ["title", "job title", "role", "position"])
        status_col = _find_col(cols, ["status", "application status", "current status"])
        date_col = _find_col(cols, ["application date", "date applied", "date", "applied date"])
        link_col = _find_col(cols, ["job posting link", "link", "url", "job url"])
        stage_col = _find_col(cols, ["interview stage", "stage", "current stage"])
        notes_col = _find_col(cols, ["notes", "interviewer", "comments", "contact"])

        created_count = 0
        updated_count = 0
        skipped_count = 0
        touched_ids: List[str] = []

        existing_jobs = self.db.list_jobs()
        # Each sheet row is its own application: key by (company, title, application date).
        # Several records may share company+title, so each key maps to a single record.
        job_map = {}
        for j in existing_jobs:
            k = (j.company.lower().strip(), j.title.lower().strip(), j.created_at.date())
            job_map.setdefault(k, j)

        for idx, row in df.iterrows():
            company_raw = row.get(company_col)
            if pd.isna(company_raw) or not str(company_raw).strip():
                skipped_count += 1
                continue

            company = str(company_raw).strip()
            # A blank title is labelled as unknown rather than guessed as a real role
            title = str(row.get(title_col, "")).strip() if title_col and not pd.isna(row.get(title_col)) else ""
            if not title:
                title = "Role not specified"

            raw_status = row.get(status_col) if status_col else ""
            status = parse_sheet_status(raw_status)

            raw_date = row.get(date_col) if date_col else None
            applied_dt = parse_sheet_date(raw_date)

            job_url = str(row.get(link_col, "")).strip() if link_col and not pd.isna(row.get(link_col)) else None
            interview_stage = str(row.get(stage_col, "")).strip() if stage_col and not pd.isna(row.get(stage_col)) else ""
            notes = str(row.get(notes_col, "")).strip() if notes_col and not pd.isna(row.get(notes_col)) else ""

            combined_notes = []
            if interview_stage:
                combined_notes.append(f"Stage: {interview_stage}")
            if notes:
                combined_notes.append(notes)
            description_text = " | ".join(combined_notes)

            key = (company.lower(), title.lower(), applied_dt.date())
            if key in job_map:
                # Update existing job for this exact application
                existing = job_map[key]
                has_changed = False
                if existing.status != status:
                    self.db.update_job_status(existing.id, status, reason=f"Synced from Google Sheet ({raw_status})")
                    has_changed = True
                if job_url and existing.job_url != job_url:
                    existing.job_url = job_url
                    self.db.save_job(existing)
                    has_changed = True
                if has_changed:
                    touched_ids.append(existing.id)
                    updated_count += 1
                else:
                    skipped_count += 1
            else:
                # Insert new job (optionally enrich missing JD/salary/skills from web)
                final_desc = description_text
                final_salary = "Not specified"
                final_skills: List[str] = []
                final_location = "Singapore"
                if enrich:
                    from src.integrations.job_enricher import enrich_job
                    enriched = enrich_job(
                        company=company,
                        title=title,
                        location=final_location,
                        job_url=job_url or "",
                    )
                    if enriched.get("description"):
                        final_desc = (
                            f"{enriched['description']}\n\n{description_text}".strip()
                            if description_text else enriched["description"]
                        )
                    if enriched.get("salary_range") and enriched["salary_range"] != "Not specified":
                        final_salary = enriched["salary_range"]
                    if enriched.get("skills"):
                        final_skills = enriched["skills"]
                    if enriched.get("location"):
                        final_location = enriched["location"]

                    # Write back to Sheet only if those columns already exist in row 1
                    if sheet is not None:
                        headers = list(df.columns)
                        desc_col = _find_col(headers, ["description", "job description", "jd"])
                        sal_col = _find_col(headers, ["salary", "salary range", "compensation"])
                        skills_col = _find_col(headers, ["skills", "required skills", "tech stack"])
                        row_num = int(idx) + 2
                        try:
                            if desc_col and final_desc:
                                sheet.update_cell(row_num, headers.index(desc_col) + 1, final_desc[:2000])
                            if sal_col and final_salary != "Not specified":
                                sheet.update_cell(row_num, headers.index(sal_col) + 1, final_salary)
                            if skills_col and final_skills:
                                sheet.update_cell(row_num, headers.index(skills_col) + 1, ", ".join(final_skills))
                        except Exception:
                            logger.debug("Optional sheet enrichment write-back failed for %s", company)

                new_job = Job(
                    title=title,
                    company=company,
                    location=final_location,
                    salary_range=final_salary,
                    job_url=job_url,
                    description=final_desc,
                    skills=final_skills,
                    status=status,
                    created_at=applied_dt,
                    updated_at=get_current_utc()
                )
                saved = self.db.save_job(new_job)

                # Add initial timeline event reflecting sheet date
                initial_event_type = EventType.APPLICATION_SUBMITTED if status != JobStatus.SAVED else EventType.JOB_SAVED
                evt = TimelineEvent(
                    job_id=saved.id,
                    event_time=applied_dt,
                    event_type=initial_event_type,
                    title=f"Applied for {title} at {company}",
                    notes=f"Synced from Google Sheets tracking. Stage: {interview_stage or status.value}. Notes: {notes}"
                )
                self.db.add_event(evt)
                job_map[key] = saved
                touched_ids.append(saved.id)
                created_count += 1

        # Keep the search index in step with the database. reindex() is idempotent,
        # and the full reconcile also repairs anything missed earlier.
        index_result: Dict[str, Any] = {}
        try:
            from src.rag.temporal_rag import TemporalRAGEngine
            index_result = TemporalRAGEngine(db=self.db).reindex(None)
        except Exception as e:
            index_result = {"error": str(e)}

        return {
            "status": "success",
            "fetch_source": fetch_source,
            "total_sheet_rows": len(df),
            "created": created_count,
            "updated": updated_count,
            "skipped": skipped_count,
            "index": index_result,
            "synced_at": datetime.now().strftime("%I:%M %p")
        }

    # =========================================================================
    # Direction 2: Push new job or status update to Google Sheets
    # =========================================================================

    def _write_unavailable_result(self) -> Dict[str, Any]:
        if self._last_auth_error:
            return {
                "status": "error",
                "message": f"Google Sheets auth failed: {self._last_auth_error}"
            }
        return {
            "status": "skipped",
            "message": "Write sync skipped: No Service Account credentials configured (credentials.json)."
        }

    def push_new_job(self, company: str, title: str, status: str = "Applied", job_url: str = "") -> Dict[str, Any]:
        """Appends a new job row directly to Google Sheets if write-enabled."""
        sheet = self._get_gspread_sheet()
        if not sheet:
            return self._write_unavailable_result()

        try:
            today_str = datetime.now().strftime("%d/%m/%Y")
            # Headers: Company, Title, Application Date, Status, Job Posting Link, Contact, Interview Stage, Interviewer, Notes, Application Week
            new_row = [company, title, today_str, status, job_url, "", status, "", "Added via Personal Agent", ""]
            sheet.append_row(new_row)
            return {
                "status": "success",
                "message": f"Appended {title} at {company} to Google Sheets."
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to push to Google Sheet: {e}"
            }

    def push_status_update(self, company: str, new_status: str, notes: str = "", title: str = "") -> Dict[str, Any]:
        """Updates the status (and optional notes) for a matching job row in Google Sheets."""
        sheet = self._get_gspread_sheet()
        if not sheet:
            return self._write_unavailable_result()

        try:
            records = sheet.get_all_records()
            if not records:
                return {
                    "status": "not_found",
                    "message": f"Company '{company}' not found in Google Sheets to update."
                }

            raw_headers = sheet.row_values(1) if hasattr(sheet, "row_values") else []
            headers = [str(h).strip() for h in raw_headers] if raw_headers else [str(k).strip() for k in records[0].keys()]

            company_col = _find_col(headers, ["company", "company name", "organization"])
            title_col = _find_col(headers, ["title", "job title", "role", "position"])
            status_col = _find_col(headers, ["status", "application status", "current status"])
            notes_col = _find_col(headers, ["notes", "interviewer", "comments", "contact"])

            if not company_col or not status_col:
                return {
                    "status": "error",
                    "message": f"Could not find Company/Status columns in Google Sheets. Headers: {headers}"
                }

            status_idx = headers.index(status_col) + 1
            notes_idx = (headers.index(notes_col) + 1) if notes_col else None

            target_comp = company.strip().lower()
            target_title = title.strip().lower()

            def _cell(rec: Dict[str, Any], col: str) -> str:
                for k, v in rec.items():
                    if str(k).strip() == col:
                        return str(v or "").strip().lower()
                return ""

            # Prefer exact (company, title), then exact company, then substring company.
            match_idx = None
            match_rec = None
            for idx, r in enumerate(records, start=2):  # Row 1 is header
                row_comp = _cell(r, company_col)
                row_title = _cell(r, title_col) if title_col else ""
                if target_title and title_col and row_comp == target_comp and row_title == target_title:
                    match_idx, match_rec = idx, r
                    break
            if match_idx is None:
                for idx, r in enumerate(records, start=2):
                    if _cell(r, company_col) == target_comp:
                        match_idx, match_rec = idx, r
                        break
            if match_idx is None:
                for idx, r in enumerate(records, start=2):
                    if target_comp in _cell(r, company_col):
                        match_idx, match_rec = idx, r
                        break

            if match_idx is not None and match_rec is not None:
                sheet.update_cell(match_idx, status_idx, new_status)
                if notes and notes_idx is not None:
                    curr_notes = str(next((v for k, v in match_rec.items() if str(k).strip() == notes_col), "") or "")
                    updated_notes = f"{curr_notes}; {notes}".strip("; ")
                    sheet.update_cell(match_idx, notes_idx, updated_notes)
                return {
                    "status": "success",
                    "message": f"Updated status to '{new_status}' in Google Sheets (Row {match_idx}) for {company}."
                }

            return {
                "status": "not_found",
                "message": f"Company '{company}' not found in Google Sheets to update."
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error updating Google Sheet row: {e}"
            }

