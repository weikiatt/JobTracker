import sqlite3
import json
import uuid
from datetime import datetime, timezone, date
from typing import List, Optional, Dict, Any
from pathlib import Path

from src.config import Config
from src.models import (
    Job, TimelineEvent, JobStatus, EventType, get_current_utc,
    ProfileEntry, ProfileCategory, to_sg
)


class Database:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or Config.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def init_db(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Jobs table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                location TEXT,
                salary_range TEXT,
                job_url TEXT,
                description TEXT,
                skills TEXT,
                status TEXT NOT NULL,
                deadline TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """)

            # Timeline Events table (Time-series log of events)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS timeline_events (
                id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                event_time TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                title TEXT NOT NULL,
                notes TEXT,
                next_action TEXT,
                action_deadline TEXT,
                sentiment_score REAL,
                FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
            )
            """)

            # Personal Profile Facts table (Dedicated RAG database for user background)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS personal_profile_facts (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """)

            # LangGraph Traces table (Persistent observable execution traces)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS langgraph_traces (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL DEFAULT 'default',
                query TEXT NOT NULL,
                final_answer TEXT,
                total_duration_ms REAL,
                trace_steps_json TEXT,
                rag_chunks_json TEXT,
                profile_facts_json TEXT,
                tool_results_json TEXT,
                created_at TEXT NOT NULL
            )
            """)

            # Eval Runs table (Historical RAG & Agent evaluation results)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS eval_runs (
                id TEXT PRIMARY KEY,
                suite TEXT NOT NULL,
                provider TEXT,
                model TEXT,
                pass_rate REAL NOT NULL,
                metrics_json TEXT,
                cases_json TEXT,
                created_at TEXT NOT NULL
            )
            """)

            # Indexes for time-series and search performance
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_job_id ON timeline_events(job_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_time ON timeline_events(event_time)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_company ON jobs(company)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_profile_cat ON personal_profile_facts(category)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_traces_created ON langgraph_traces(created_at)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_traces_session ON langgraph_traces(session_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_eval_runs_created ON eval_runs(created_at)")
            conn.commit()

    @staticmethod
    def _parse_iso(iso_str: Optional[str]) -> Optional[datetime]:
        if not iso_str:
            return None
        try:
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            return None

    def _row_to_job(self, row: sqlite3.Row) -> Job:
        skills = [s.strip() for s in (row["skills"] or "").split(",") if s.strip()]
        return Job(
            id=row["id"],
            title=row["title"],
            company=row["company"],
            location=row["location"],
            salary_range=row["salary_range"],
            job_url=row["job_url"],
            description=row["description"],
            skills=skills,
            status=JobStatus(row["status"]) if row["status"] in JobStatus._value2member_map_ else JobStatus.SAVED,
            deadline=self._parse_iso(row["deadline"]),
            created_at=self._parse_iso(row["created_at"]) or get_current_utc(),
            updated_at=self._parse_iso(row["updated_at"]) or get_current_utc(),
        )

    def _row_to_event(self, row: sqlite3.Row) -> TimelineEvent:
        return TimelineEvent(
            id=row["id"],
            job_id=row["job_id"],
            event_time=self._parse_iso(row["event_time"]) or get_current_utc(),
            recorded_at=self._parse_iso(row["recorded_at"]) or get_current_utc(),
            event_type=EventType(row["event_type"]) if row["event_type"] in EventType._value2member_map_ else EventType.NOTE_LOGGED,
            title=row["title"],
            notes=row["notes"] or "",
            next_action=row["next_action"],
            action_deadline=self._parse_iso(row["action_deadline"]),
            sentiment_score=row["sentiment_score"],
        )

    def _row_to_profile_entry(self, row: sqlite3.Row) -> ProfileEntry:
        tags = [t.strip() for t in (row["tags"] or "").split(",") if t.strip()]
        cat_val = row["category"]
        cat = ProfileCategory.BIO
        for c in ProfileCategory:
            if c.value.lower() == cat_val.lower() or c.name.lower() == cat_val.lower():
                cat = c
                break
        return ProfileEntry(
            id=row["id"],
            category=cat,
            title=row["title"],
            content=row["content"],
            tags=tags,
            created_at=self._parse_iso(row["created_at"]) or get_current_utc(),
            updated_at=self._parse_iso(row["updated_at"]) or get_current_utc(),
        )

    def save_job(self, job: Job) -> Job:
        """Insert or update a job record."""
        now = get_current_utc()
        job.updated_at = now
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO jobs (id, title, company, location, salary_range, job_url, description, skills, status, deadline, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                company=excluded.company,
                location=excluded.location,
                salary_range=excluded.salary_range,
                job_url=excluded.job_url,
                description=excluded.description,
                skills=excluded.skills,
                status=excluded.status,
                deadline=excluded.deadline,
                updated_at=excluded.updated_at
            """, (
                job.id,
                job.title,
                job.company,
                job.location,
                job.salary_range,
                job.job_url,
                job.description,
                ",".join(job.skills),
                job.status.value,
                job.deadline.isoformat() if job.deadline else None,
                job.created_at.isoformat(),
                job.updated_at.isoformat(),
            ))
            conn.commit()
        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            return self._row_to_job(row) if row else None

    def find_job(self, identifier: str) -> Optional[Job]:
        """Find job by exact ID, company name, or title substring."""
        identifier = identifier.strip()
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Try ID first
            cursor.execute("SELECT * FROM jobs WHERE id = ?", (identifier,))
            row = cursor.fetchone()
            if row:
                return self._row_to_job(row)

            # Try exact company name
            cursor.execute("SELECT * FROM jobs WHERE LOWER(company) = LOWER(?)", (identifier,))
            row = cursor.fetchone()
            if row:
                return self._row_to_job(row)

            # Try partial company or title match
            cursor.execute("""
            SELECT * FROM jobs 
            WHERE LOWER(company) LIKE LOWER(?) OR LOWER(title) LIKE LOWER(?)
            ORDER BY updated_at DESC LIMIT 1
            """, (f"%{identifier}%", f"%{identifier}%"))
            row = cursor.fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, status: Optional[JobStatus] = None, search: Optional[str] = None,
                  limit: Optional[int] = None, fuzzy: bool = True,
                  date_from: Optional[date] = None, date_to: Optional[date] = None,
                  company: Optional[str] = None, title: Optional[str] = None,
                  oldest_first: bool = False) -> List[Job]:
        """
        List jobs newest application first (or oldest first). Sorted by application date
        (created_at), not last edit.

        date_from / date_to are inclusive calendar dates in Singapore time (the same dates
        the user sees). `company` and `title` are case-insensitive substring matches.
        Date filtering runs in Python on the SGT date, so it never depends on how the
        timestamp string was stored.
        """
        query = "SELECT * FROM jobs WHERE 1=1"
        params: List[Any] = []
        if status:
            query += " AND status = ?"
            params.append(status.value if isinstance(status, JobStatus) else status)
        if company:
            query += " AND LOWER(company) LIKE LOWER(?)"
            params.append(f"%{company}%")
        if title:
            query += " AND LOWER(title) LIKE LOWER(?)"
            params.append(f"%{title}%")
        if search:
            query += " AND (LOWER(title) LIKE LOWER(?) OR LOWER(company) LIKE LOWER(?) OR LOWER(description) LIKE LOWER(?))"
            term = f"%{search}%"
            params.extend([term, term, term])
        if oldest_first:
            # Undated jobs (stored as 1970) go last instead of first
            query += " ORDER BY CASE WHEN created_at < '1971' THEN 1 ELSE 0 END, created_at ASC"
        else:
            query += " ORDER BY created_at DESC"
        has_dates = date_from is not None or date_to is not None
        if limit and not has_dates:
            query += " LIMIT ?"
            params.append(int(limit))

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            jobs = [self._row_to_job(r) for r in cursor.fetchall()]

        if has_dates:
            jobs = [
                j for j in jobs
                if (date_from is None or to_sg(j.created_at).date() >= date_from)
                and (date_to is None or to_sg(j.created_at).date() <= date_to)
            ]
            if limit:
                jobs = jobs[:int(limit)]

        # Typo tolerance: if an exact substring search finds nothing, fall back to close matches
        if search and not jobs and fuzzy:
            jobs = self._fuzzy_filter(
                self.list_jobs(status=status, limit=None, fuzzy=False,
                               date_from=date_from, date_to=date_to, company=company,
                               title=title, oldest_first=oldest_first),
                search)
            if limit:
                jobs = jobs[:int(limit)]
        return jobs

    def count_jobs(self) -> int:
        with self.get_connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    def count_events(self) -> int:
        with self.get_connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM timeline_events").fetchone()[0]

    @staticmethod
    def _fuzzy_filter(jobs: List[Job], search: str, cutoff: float = 0.75) -> List[Job]:
        """
        Keep jobs whose company or title is close to `search`, tolerating typos
        (e.g. 'gogle' -> 'Google', 'netflx' -> 'Netflix'). Compares against each
        word of the company and title, so a short query can match one word of a long name.
        """
        import difflib
        needle = search.lower().strip()
        n_words = len(needle.split())
        matches = []
        for job in jobs:
            words = (job.company + " " + job.title).lower().replace(",", " ").replace(".", " ").split()
            # Single words for one-word queries; same-length word windows for multi-word queries
            windows = [" ".join(words[i:i + n_words]) for i in range(max(1, len(words) - n_words + 1))]
            best = max(
                (difflib.SequenceMatcher(None, needle, w).ratio() for w in windows),
                default=0.0,
            )
            if best >= cutoff:
                matches.append((best, job))
        matches.sort(key=lambda x: x[0], reverse=True)
        return [j for _, j in matches]

    def update_job_status(self, job_id: str, new_status: JobStatus, reason: Optional[str] = None) -> Optional[Job]:
        job = self.get_job(job_id)
        if not job:
            return None
        old_status = job.status
        job.status = new_status
        job.updated_at = get_current_utc()
        self.save_job(job)

        # Automatically log a timeline status change event
        event = TimelineEvent(
            job_id=job.id,
            event_time=job.updated_at,
            event_type=EventType.STATUS_UPDATE,
            title=f"Status changed: {old_status.value} ➔ {new_status.value}",
            notes=reason or f"Application status transitioned to {new_status.value}."
        )
        self.add_event(event)
        return job

    def delete_job(self, job_id: str) -> bool:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            conn.commit()
            return cursor.rowcount > 0

    def add_event(self, event: TimelineEvent) -> TimelineEvent:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO timeline_events (id, job_id, event_time, recorded_at, event_type, title, notes, next_action, action_deadline, sentiment_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                event.id,
                event.job_id,
                event.event_time.isoformat(),
                event.recorded_at.isoformat(),
                event.event_type.value,
                event.title,
                event.notes,
                event.next_action,
                event.action_deadline.isoformat() if event.action_deadline else None,
                event.sentiment_score,
            ))
            # Also touch job's updated_at
            cursor.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (event.recorded_at.isoformat(), event.job_id))
            conn.commit()
        return event

    def get_events_for_job(self, job_id: str, reverse_chrono: bool = True) -> List[TimelineEvent]:
        order = "DESC" if reverse_chrono else "ASC"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM timeline_events WHERE job_id = ? ORDER BY event_time {order}", (job_id,))
            return [self._row_to_event(r) for r in cursor.fetchall()]

    def get_all_events(self, start_time: Optional[datetime] = None, end_time: Optional[datetime] = None) -> List[TimelineEvent]:
        query = "SELECT * FROM timeline_events WHERE 1=1"
        params: List[Any] = []
        if start_time:
            query += " AND event_time >= ?"
            params.append(start_time.isoformat())
        if end_time:
            query += " AND event_time <= ?"
            params.append(end_time.isoformat())
        query += " ORDER BY event_time DESC"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [self._row_to_event(r) for r in cursor.fetchall()]

    def get_upcoming_action_events(self) -> List[TimelineEvent]:
        """Return timeline events that have an action_deadline set."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM timeline_events WHERE action_deadline IS NOT NULL AND action_deadline != '' ORDER BY action_deadline ASC"
            )
            return [self._row_to_event(r) for r in cursor.fetchall()]

    def get_stagnant_jobs(self, threshold_days: int = 14) -> List[Dict[str, Any]]:
        """Identify active applications that have had no events in the last N days."""
        now = get_current_utc()
        active_statuses = [
            JobStatus.APPLIED.value,
            JobStatus.SCREENING.value,
            JobStatus.TECHNICAL_INTERVIEW.value,
            JobStatus.TAKE_HOME.value,
            JobStatus.FINAL_ROUND.value,
        ]
        placeholders = ",".join("?" for _ in active_statuses)
        query = f"""
            WITH latest_events AS (
                SELECT job_id, event_time, title,
                       ROW_NUMBER() OVER (PARTITION BY job_id ORDER BY event_time DESC) AS rn
                FROM timeline_events
            )
            SELECT j.id, j.company, j.title, j.status, j.updated_at,
                   le.event_time AS last_event_time, le.title AS last_event_title
            FROM jobs j
            LEFT JOIN latest_events le ON le.job_id = j.id AND le.rn = 1
            WHERE j.status IN ({placeholders})
        """
        results = []
        with self.get_connection() as conn:
            rows = conn.execute(query, active_statuses).fetchall()
        for row in rows:
            latest_time = self._parse_iso(row["last_event_time"]) or self._parse_iso(row["updated_at"])
            if not latest_time:
                continue
            days_inactive = (now - latest_time).total_seconds() / (24 * 3600)
            if days_inactive >= threshold_days:
                results.append({
                    "job_id": row["id"],
                    "company": row["company"],
                    "title": row["title"],
                    "status": row["status"],
                    "days_inactive": round(days_inactive, 1),
                    "last_event_time": latest_time.isoformat(),
                    "last_event_title": row["last_event_title"] or "Created",
                })
        results.sort(key=lambda x: x["days_inactive"], reverse=True)
        return results

    def get_application_funnel(self) -> Dict[str, Any]:
        """Compute time-series application funnel conversion statistics."""
        jobs = self.list_jobs()
        stage_counts: Dict[str, int] = {}
        for s in JobStatus:
            stage_counts[s.value] = 0
        for j in jobs:
            stage_counts[j.status.value] = stage_counts.get(j.status.value, 0) + 1

        total_jobs = len(jobs)
        applied_or_further = sum(
            stage_counts.get(s.value, 0) for s in [
                JobStatus.APPLIED, JobStatus.SCREENING, JobStatus.TECHNICAL_INTERVIEW,
                JobStatus.TAKE_HOME, JobStatus.FINAL_ROUND, JobStatus.OFFER, JobStatus.REJECTED,
                JobStatus.WITHDRAWN, JobStatus.GHOSTED
            ]
        )
        interviews = sum(
            stage_counts.get(s.value, 0) for s in [
                JobStatus.SCREENING, JobStatus.TECHNICAL_INTERVIEW,
                JobStatus.TAKE_HOME, JobStatus.FINAL_ROUND, JobStatus.OFFER
            ]
        )
        offers = stage_counts.get(JobStatus.OFFER.value, 0)

        interview_rate = (interviews / applied_or_further * 100) if applied_or_further > 0 else 0.0
        offer_rate = (offers / interviews * 100) if interviews > 0 else 0.0

        return {
            "total_jobs": total_jobs,
            "stage_distribution": stage_counts,
            "applied_count": applied_or_further,
            "interviews_count": interviews,
            "offers_count": offers,
            "interview_conversion_pct": round(interview_rate, 1),
            "offer_conversion_pct": round(offer_rate, 1)
        }

    # ==========================================
    # Personal Profile & Background Operations
    # ==========================================

    def save_profile_entry(self, entry: ProfileEntry) -> ProfileEntry:
        """Insert or update a personal profile fact / experience chunk."""
        now = get_current_utc()
        entry.updated_at = now
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO personal_profile_facts (id, category, title, content, tags, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                category=excluded.category,
                title=excluded.title,
                content=excluded.content,
                tags=excluded.tags,
                updated_at=excluded.updated_at
            """, (
                entry.id,
                entry.category.value if isinstance(entry.category, ProfileCategory) else str(entry.category),
                entry.title,
                entry.content,
                ",".join(entry.tags) if isinstance(entry.tags, list) else str(entry.tags),
                entry.created_at.isoformat(),
                entry.updated_at.isoformat()
            ))
            conn.commit()
        return entry

    def list_profile_entries(self, category: Optional[ProfileCategory] = None) -> List[ProfileEntry]:
        query = "SELECT * FROM personal_profile_facts WHERE 1=1"
        params: List[Any] = []
        if category:
            cat_val = category.value if isinstance(category, ProfileCategory) else str(category)
            query += " AND category = ?"
            params.append(cat_val)
        query += " ORDER BY updated_at DESC"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [self._row_to_profile_entry(r) for r in cursor.fetchall()]

    def delete_profile_entry(self, entry_id: str) -> bool:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM personal_profile_facts WHERE id = ?", (entry_id,))
            conn.commit()
            return cursor.rowcount > 0

    # ==========================================
    # LangGraph Trace Persistence
    # ==========================================

    def save_langgraph_trace(
        self,
        query: str,
        final_answer: str,
        total_duration_ms: float,
        trace_steps: List[Dict[str, Any]],
        rag_chunks: Optional[List[Dict[str, Any]]] = None,
        profile_facts: Optional[List[Dict[str, Any]]] = None,
        tool_results: Optional[List[Dict[str, Any]]] = None,
        session_id: str = "default",
        trace_id: Optional[str] = None
    ) -> str:
        """Persist a LangGraph observable trace run permanently in SQLite."""
        tid = trace_id or str(uuid.uuid4())
        created_at = get_current_utc().isoformat()
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO langgraph_traces (
                id, session_id, query, final_answer, total_duration_ms,
                trace_steps_json, rag_chunks_json, profile_facts_json, tool_results_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                tid,
                session_id,
                query,
                final_answer,
                total_duration_ms,
                json.dumps(trace_steps, default=str),
                json.dumps(rag_chunks or [], default=str),
                json.dumps(profile_facts or [], default=str),
                json.dumps(tool_results or [], default=str),
                created_at
            ))
            conn.commit()
        return tid

    def get_langgraph_traces(self, limit: int = 50, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve historical LangGraph execution traces in reverse chronological order."""
        query = "SELECT * FROM langgraph_traces WHERE 1=1"
        params: List[Any] = []
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            traces = []
            for r in rows:
                traces.append({
                    "id": r["id"],
                    "session_id": r["session_id"],
                    "query": r["query"],
                    "final_answer": r["final_answer"],
                    "total_duration_ms": r["total_duration_ms"],
                    "trace_steps": json.loads(r["trace_steps_json"]) if r["trace_steps_json"] else [],
                    "rag_chunks": json.loads(r["rag_chunks_json"]) if r["rag_chunks_json"] else [],
                    "profile_facts": json.loads(r["profile_facts_json"]) if r["profile_facts_json"] else [],
                    "tool_results": json.loads(r["tool_results_json"]) if r["tool_results_json"] else [],
                    "created_at": r["created_at"]
                })
            return traces

    def get_langgraph_trace(self, trace_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific LangGraph trace by ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM langgraph_traces WHERE id = ?", (trace_id,))
            r = cursor.fetchone()
            if not r:
                return None
            return {
                "id": r["id"],
                "session_id": r["session_id"],
                "query": r["query"],
                "final_answer": r["final_answer"],
                "total_duration_ms": r["total_duration_ms"],
                "trace_steps": json.loads(r["trace_steps_json"]) if r["trace_steps_json"] else [],
                "rag_chunks": json.loads(r["rag_chunks_json"]) if r["rag_chunks_json"] else [],
                "profile_facts": json.loads(r["profile_facts_json"]) if r["profile_facts_json"] else [],
                "tool_results": json.loads(r["tool_results_json"]) if r["tool_results_json"] else [],
                "created_at": r["created_at"]
            }

    def save_eval_run(
        self,
        suite: str,
        pass_rate: float,
        metrics: Dict[str, Any],
        cases: List[Dict[str, Any]],
        provider: str = "",
        model: str = "",
    ) -> str:
        """Persist an evaluation run summary and per-case results."""
        run_id = str(uuid.uuid4())
        created_at = get_current_utc().isoformat()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (id, suite, provider, model, pass_rate, metrics_json, cases_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, suite, provider, model, float(pass_rate),
                    json.dumps(metrics, default=str),
                    json.dumps(cases, default=str),
                    created_at,
                ),
            )
            conn.commit()
        return run_id

    def get_eval_runs(self, limit: int = 25, suite: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve historical evaluation runs in reverse chronological order."""
        query = "SELECT * FROM eval_runs WHERE 1=1"
        params: List[Any] = []
        if suite:
            query += " AND suite = ?"
            params.append(suite)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [
                {
                    "id": r["id"],
                    "suite": r["suite"],
                    "provider": r["provider"] or "",
                    "model": r["model"] or "",
                    "pass_rate": r["pass_rate"],
                    "metrics": json.loads(r["metrics_json"]) if r["metrics_json"] else {},
                    "cases": json.loads(r["cases_json"]) if r["cases_json"] else [],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

