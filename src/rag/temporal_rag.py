import math
import re
from datetime import datetime, timezone, timedelta
from typing import List, Optional, Dict, Any, Tuple
import numpy as np

from src.config import Config
from src.models import Job, TimelineEvent, TemporalChunk, get_current_utc, fmt_date, fmt_datetime, to_sg, SG_TZ
from src.storage.database import Database
from src.rag.embedding_store import embed_texts, embed_query
from src.rag.vector_store import ChromaStore, content_hash, to_unix

try:
    from google import genai
except ImportError:
    genai = None


def _job_embed_text(job: Job) -> str:
    """Descriptive job text only. Status, dates and ids are metadata, not embedded."""
    skills = ", ".join(job.skills) if job.skills else "Not listed"
    return (
        f"[JOB] Company: {job.company} | Role: {job.title}\n"
        f"Location: {job.location or 'Remote'} | Salary: {job.salary_range or 'Not specified'}\n"
        f"Skills: {skills}\n"
        f"Description: {job.description or 'No description provided.'}"
    )


def _event_embed_text(job: Job, evt: TimelineEvent) -> str:
    """Descriptive event text only. Times and status are metadata, not embedded."""
    action = f"Next Action: {evt.next_action}" if evt.next_action else "Next Action: None"
    sentiment = f"Sentiment Score: {evt.sentiment_score}/5.0" if evt.sentiment_score else ""
    return (
        f"[TIMELINE EVENT] Company: {job.company} | Role: {job.title}\n"
        f"Event Type: {evt.event_type.value} | Title: {evt.title}\n"
        f"Notes: {evt.notes}\n"
        f"{action}\n"
        f"{sentiment}"
    ).strip()


# Chunks scoring below this cosine similarity are dropped for non-time queries.
MIN_SIMILARITY = 0.25
DEFAULT_TOP_K = 8


def _day_fields(dt: Optional[datetime]) -> Dict[str, Any]:
    """Filterable date fields in Singapore time: ISO string plus a YYYYMMDD integer."""
    if dt is None or dt.year <= 1970:
        return {"applied_date": "undated", "applied_day": 0}
    d = to_sg(dt).date()
    return {"applied_date": d.isoformat(), "applied_day": d.year * 10000 + d.month * 100 + d.day}


def _plain_date(dt: Optional[datetime]) -> str:
    """'13 Nov 2026 (2026-11-13)': spelled out so text and metadata agree."""
    if dt is None or dt.year <= 1970:
        return "undated"
    d = to_sg(dt)
    return f"{d.day} {d.strftime('%b %Y')} ({d.date().isoformat()})"


def parse_salary_bounds(salary_range: Optional[str]) -> Tuple[int, int]:
    """Parse numeric (min, max) annual salary bounds; monthly values are annualized (* 12)."""
    if not salary_range or salary_range.strip().lower() == "not specified":
        return 0, 0
    low = salary_range.lower()
    nums: List[int] = []
    for raw, suffix in re.findall(r"(\d[\d,]*)(?:\.\d+)?\s*(k)?", low):
        val = int(raw.replace(",", ""))
        if suffix == "k":
            val *= 1000
        if val >= 1000:
            nums.append(val)
    if not nums:
        return 0, 0
    lo, hi = min(nums), max(nums)
    if "month" in low or "/mo" in low:
        lo, hi = lo * 12, hi * 12
    return lo, hi


def normalize_skills_meta(skills: Optional[List[str]]) -> str:
    """Encode skills as '|python|langgraph|' for reliable metadata filtering."""
    cleaned = [s.strip().lower() for s in (skills or []) if s and s.strip()]
    return f"|{'|'.join(cleaned)}|" if cleaned else ""


def _matches_metadata_filters(
    meta: Dict[str, Any],
    doc_text: str = "",
    skills: Optional[List[str]] = None,
    location: Optional[str] = None,
    status: Optional[str] = None,
    min_salary: Optional[int] = None,
) -> bool:
    """Check optional structured metadata filters against a Chroma chunk's metadata and text."""
    if status and (meta.get("status") or "").lower() != status.strip().lower():
        return False
    if location and location.strip().lower() not in (meta.get("location") or "").lower():
        return False
    if min_salary is not None and int(meta.get("salary_max") or 0) < int(min_salary):
        return False
    if skills:
        skills_norm = (meta.get("skills_norm") or "").lower()
        doc_low = (doc_text or "").lower()
        for req in skills:
            r = req.strip().lower()
            if r and f"|{r}|" not in skills_norm and r not in skills_norm and not re.search(rf"\b{re.escape(r)}\b", doc_low):
                return False
    return True


class TemporalRAGEngine:
    """
    Time-Series / Temporal Retrieval-Augmented Generation Engine for Job Applications.

    Index: Chroma (src/vector_store.py), one record per job profile and per timeline event.
    Embedded text is descriptive only. Times are metadata, used for filtering
    (e.g. "this week") and for recency scoring in code.
    """

    def __init__(self, db: Optional[Database] = None, store: Optional[ChromaStore] = None):
        self.db = db or Database()
        self._store = store
        self._gemini_client = None
        self._reconciled = False
        self.last_status: Dict[str, Any] = {}

        provider, key = Config.get_provider_and_key()
        if provider == "gemini" and key and genai is not None:
            try:
                self._gemini_client = genai.Client(api_key=key)
            except Exception:
                self._gemini_client = None

    @property
    def store(self) -> ChromaStore:
        # The index sits next to the database it mirrors, so a test database
        # never shares (or deletes from) the real index.
        if self._store is None:
            self._store = ChromaStore(path=self.db.db_path.parent / "chroma" / "timeline")
        return self._store

    # ---------- index sync ----------

    def _job_records(self, job: Job) -> List[Dict[str, Any]]:
        """Index records for ONE job: its profile plus each of its events."""
        records: List[Dict[str, Any]] = []
        applied = job.created_at

        job_text = _job_embed_text(job)
        sal_min, sal_max = parse_salary_bounds(job.salary_range)
        shared_job_meta = {
            "location": (job.location or "").strip().lower(),
            "salary_min": sal_min,
            "salary_max": sal_max,
            "skills_norm": normalize_skills_meta(job.skills),
        }
        records.append({
            "id": job.id,
            "embed_text": job_text,
            "document": (
                f"[JOB PROFILE] Company: {job.company} | Title: {job.title} | Status: {job.status.value}\n"
                f"Applied on {_plain_date(applied)} SGT | Last updated: {fmt_date(job.updated_at)} (SGT)\n"
                f"{job_text.split(chr(10), 1)[1] if chr(10) in job_text else ''}"
            ).strip(),
            "metadata": {
                "kind": "job", "job_id": job.id, "company": job.company,
                "title": job.title, "status": job.status.value,
                "event_time": to_unix(applied), "applied_at": to_unix(applied),
                **_day_fields(applied),
                **shared_job_meta,
                "content_hash": content_hash(job_text, self.store.model),
            },
        })

        for evt in self.db.get_events_for_job(job.id, reverse_chrono=False):
            evt_text = _event_embed_text(job, evt)
            records.append({
                "id": evt.id,
                "embed_text": evt_text,
                "document": (
                    f"[TIMELINE EVENT] Company: {job.company} | Role: {job.title} | Status: {job.status.value}\n"
                    f"Event Time: {fmt_datetime(evt.event_time)} ({_plain_date(evt.event_time)})\n"
                    f"{evt_text.split(chr(10), 1)[1] if chr(10) in evt_text else ''}"
                ).strip(),
                "metadata": {
                    "kind": "event", "job_id": job.id, "event_id": evt.id,
                    "company": job.company, "title": job.title,
                    "status": job.status.value, "event_type": evt.event_type.value,
                    "event_time": to_unix(evt.event_time),
                    "applied_at": to_unix(applied),
                    **_day_fields(applied),
                    **shared_job_meta,
                    "event_date": _day_fields(evt.event_time)["applied_date"],
                    "content_hash": content_hash(evt_text, self.store.model),
                },
            })
        for r in records:
            meta = {k: v for k, v in r["metadata"].items() if k != "doc_hash"}
            r["metadata"]["doc_hash"] = content_hash(
                r["document"] + repr(sorted(meta.items())), self.store.model)
        return records

    def reindex(self, job_ids: Optional[List[str]] = None) -> Dict[str, int]:
        """
        Upsert index records so they mirror SQLite. This is the ONE function every
        write path calls (sheet sync, MCP save, chatbot add, quick-add, status edits).

        job_ids=None re-checks every job and removes orphaned chunks (a full reconcile).
        job_ids=[...] re-checks only those jobs. Both are idempotent: running twice
        changes nothing, and only text that actually changed is re-embedded.
        """
        if job_ids is None:
            return self.reconcile()
        total = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0, "failed": 0}
        for jid in dict.fromkeys(job_ids):
            job = self.db.get_job(jid)
            if job is None:
                stale = self.store.ids_for_job(jid)
                self.store.delete(stale)
                total["removed"] += len(stale)
                continue
            records = self._job_records(job)
            wanted = {r["id"] for r in records}
            stale = [i for i in self.store.ids_for_job(jid) if i not in wanted]
            self.store.delete(stale)
            total["removed"] += len(stale)
            for k, v in self._sync_records(records, prune=False).items():
                total[k] += v
        return total

    def reconcile(self) -> Dict[str, int]:
        """
        Safety net: compare SQLite with the index by record id and content hash.
        Missing records are added, changed ones re-embedded (or metadata-refreshed),
        orphans deleted. Cheap, because unchanged records are skipped and only the
        differences are embedded.
        """
        records: List[Dict[str, Any]] = []
        for job in self.db.list_jobs():
            records.extend(self._job_records(job))
        stats = self._sync_records(records, prune=True)
        self._reconciled = True
        return stats

    def index_status(self) -> Dict[str, Any]:
        """
        Database vs index counts. `stale` is True when they differ, so callers can
        warn that a 'no results' answer may just mean the index is behind.
        """
        db_jobs, db_events = self.db.count_jobs(), self.db.count_events()
        kinds = self.store.count_by_kind()
        idx_jobs, idx_events = kinds.get("job", 0), kinds.get("event", 0)
        return {
            "db_jobs": db_jobs, "db_events": db_events,
            "index_jobs": idx_jobs, "index_events": idx_events,
            "stale": (db_jobs != idx_jobs) or (db_events != idx_events),
        }

    def _sync_records(self, records: List[Dict[str, Any]], prune: bool = True) -> Dict[str, int]:
        store = self.store
        stats = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0, "failed": 0}

        if prune:
            wanted = {r["id"] for r in records}
            stale = [i for i in store.all_ids() if i not in wanted]
            store.delete(stale)
            stats["removed"] = len(stale)

        stored = store.existing([r["id"] for r in records])
        changed = []
        for r in records:
            st = stored.get(r["id"])
            if st is None:
                stats["added"] += 1
                changed.append(r)
            elif (st.get("content_hash") != r["metadata"]["content_hash"]
                  or st.get("doc_hash") != r["metadata"]["doc_hash"]):
                stats["updated"] += 1
                changed.append(r)
            else:
                stats["unchanged"] += 1

        needs_embed = [
            r for r in changed
            if stored.get(r["id"], {}).get("content_hash") != r["metadata"]["content_hash"]
        ]
        embeddings: Dict[str, List[float]] = {}
        failed: set = set()
        if needs_embed:
            vectors = embed_texts([r["embed_text"] for r in needs_embed], self._gemini_client, store.model)
            for r, v in zip(needs_embed, vectors):
                if v is None:
                    failed.add(r["id"])  # retried on the next reconcile
                else:
                    embeddings[r["id"]] = v

        stats["failed"] = len(failed)
        store.upsert_chunks([r for r in changed if r["id"] not in failed], embeddings)
        return stats

    # ---------- scoring ----------

    def calculate_temporal_score(
        self,
        event_time: datetime,
        now: datetime,
        time_window_days: Optional[int] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        is_future_query: bool = False
    ) -> float:
        """
        Time-series relevance score based on temporal intent:
        1. Recency decay: exp(-0.035 * days)
        2. Window match: 1.0 within a window, decaying outside
        3. Future proximity: near-term future deadlines score higher
        """
        if event_time.tzinfo is None:
            event_time = event_time.replace(tzinfo=timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        delta_days = (now - event_time).total_seconds() / 86400.0

        if start_date or end_date:
            if start_date and start_date.tzinfo is None:
                start_date = start_date.replace(tzinfo=timezone.utc)
            if end_date and end_date.tzinfo is None:
                end_date = end_date.replace(tzinfo=timezone.utc)

            in_window = True
            distance_from_window = 0.0
            if start_date and event_time < start_date:
                in_window = False
                distance_from_window = (start_date - event_time).total_seconds() / 86400.0
            if end_date and event_time > end_date:
                in_window = False
                distance_from_window = max(distance_from_window, (event_time - end_date).total_seconds() / 86400.0)

            if in_window:
                return 1.0
            return max(0.01, math.exp(-0.2 * distance_from_window))

        if time_window_days is not None:
            if 0 <= delta_days <= time_window_days:
                return 0.8 + 0.2 * (1.0 - (delta_days / max(time_window_days, 1)))
            elif delta_days < 0:
                return 0.5
            overshoot = delta_days - time_window_days
            return max(0.01, math.exp(-0.1 * overshoot))

        if is_future_query:
            if delta_days <= 0:
                return 1.0 / (1.0 + 0.1 * abs(delta_days))
            return max(0.01, math.exp(-0.5 * delta_days))

        if delta_days >= 0:
            return math.exp(-0.035 * delta_days)
        return 1.0 / (1.0 + 0.1 * abs(delta_days))

    def _detect_temporal_intent(self, query: str) -> Dict[str, Any]:
        """Parses a query for time keywords (e.g. 'recent', 'this week', 'october')."""
        q_lower = query.lower()
        now = get_current_utc()
        intent = {
            "time_window_days": None,
            "start_date": None,
            "end_date": None,
            "is_future_query": False,
            "recency_boost": 0.35
        }

        if any(w in q_lower for w in ["upcoming", "deadline", "next", "tomorrow", "scheduled", "future", "due"]):
            intent["is_future_query"] = True
            intent["recency_boost"] = 0.50
        elif "today" in q_lower:
            intent["time_window_days"] = 1
            intent["recency_boost"] = 0.60
        elif "yesterday" in q_lower:
            intent["time_window_days"] = 2
            intent["recency_boost"] = 0.55
        elif "this week" in q_lower or "past week" in q_lower or "last week" in q_lower or "7 days" in q_lower:
            intent["time_window_days"] = 7
            intent["recency_boost"] = 0.50
        elif "this month" in q_lower or "last month" in q_lower or "past month" in q_lower or "30 days" in q_lower:
            intent["time_window_days"] = 30
            intent["recency_boost"] = 0.40
        elif any(w in q_lower for w in ["latest", "recent", "newest", "recently", "current status", "update"]):
            intent["recency_boost"] = 0.65

        explicit_day = self._parse_explicit_day(q_lower, now)
        if explicit_day:
            start_dt, end_dt = explicit_day
            intent["start_date"], intent["end_date"] = start_dt, end_dt
            intent["time_window_days"] = None
            intent["is_future_query"] = False
            intent["recency_boost"] = 0.50
            intent["explicit_day"] = True
            return intent

        month_names = {
            "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
            "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12
        }
        for m_name, m_num in month_names.items():
            if m_name == "may":
                # Avoid matching the modal verb "may" (e.g. "which jobs may need a follow-up").
                matched = bool(
                    re.search(r"\b(?:in|during|from|since|before|after|for|of)\s+may\b|\bmay\s+20\d{2}\b", q_lower)
                    or re.search(r"\bMay\b(?!\s+(?:I|we|you|they|he|she|it|be|have|not)\b)", query)
                )
            else:
                matched = bool(re.search(rf"\b{m_name}\b", q_lower))
            if matched:
                year = to_sg(now).year
                year_match = re.search(r"\b(20\d{2})\b", q_lower)
                if year_match:
                    year = int(year_match.group(1))
                start_local = datetime(year, m_num, 1, tzinfo=SG_TZ)
                end_local = (
                    datetime(year + 1, 1, 1, tzinfo=SG_TZ)
                    if m_num == 12
                    else datetime(year, m_num + 1, 1, tzinfo=SG_TZ)
                )
                intent["start_date"] = start_local.astimezone(timezone.utc)
                intent["end_date"] = end_local.astimezone(timezone.utc)
                intent["recency_boost"] = 0.50
                break

        return intent

    _MONTHS = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    }

    def _month_num(self, word: str) -> int:
        word = re.match(r"[a-z]+", word).group(0)
        return self._MONTHS.get(word[:4]) or self._MONTHS[word[:3]]

    def _parse_explicit_day(self, q: str, now: datetime) -> Optional[Tuple[datetime, datetime]]:
        """'13 nov 2026', 'nov 13', '2026-11-13' -> [start, end) of that Singapore day, in UTC."""
        day = month = year = None
        m = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", q)
        if m:
            year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        else:
            names = "|".join(sorted(self._MONTHS, key=len, reverse=True))
            full = r"(?:" + names + r")[a-z]*"
            m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + full + r")\b(?:,?\s+(20\d{2}))?", q)
            if m:
                day, month = int(m.group(1)), self._month_num(m.group(2))
                year = int(m.group(3)) if m.group(3) else None
            else:
                m = re.search(r"\b(" + full + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(20\d{2}))?", q)
                if m:
                    month = self._month_num(m.group(1))
                    day = int(m.group(2))
                    year = int(m.group(3)) if m.group(3) else None
        if not (day and month):
            return None
        year = year or to_sg(now).year
        try:
            start_local = datetime(year, month, day, tzinfo=SG_TZ)
        except ValueError:
            return None
        start = start_local.astimezone(timezone.utc)
        return start, start + timedelta(days=1)

    # ---------- retrieval ----------

    def _window_where(self, intent: Dict[str, Any], now: datetime) -> Optional[Dict[str, Any]]:
        """
        Metadata filter for explicit time windows. Only hard windows are filtered in
        Chroma (e.g. 'this week', 'October'). Looser intents are scored in code.
        """
        start = intent["start_date"]
        end = intent["end_date"]
        if start is None and intent["time_window_days"] is not None and not intent["is_future_query"]:
            start = now - timedelta(days=intent["time_window_days"])
        if start is None and end is None:
            return None
        clauses = []
        if start is not None:
            clauses.append({"event_time": {"$gte": to_unix(start)}})
        if end is not None:
            clauses.append({"event_time": {"$lt": to_unix(end)}})
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def retrieve(
        self,
        query: str,
        job_id: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
        recency_weight: Optional[float] = None,
        skills: Optional[List[str]] = None,
        location: Optional[str] = None,
        status: Optional[str] = None,
        min_salary: Optional[int] = None,
    ) -> List[TemporalChunk]:
        """
        Retrieve timeline chunks for a query.
        1. Vector search in Chroma, filtered by job and time window where requested.
        2. Re-rank with recency scoring in code.
        The index is kept current by reindex() on each write. The first retrieve of
        each engine instance also runs reconcile() as a safety net, which catches
        anything a write path missed. self.last_status records whether the index
        still differs from the database (e.g. embeddings failed), so callers can say so.
        """
        if not self._reconciled:
            try:
                self.reconcile()
            except Exception:
                self._reconciled = True  # do not retry on every question
        try:
            self.last_status = self.index_status()
        except Exception:
            self.last_status = {}

        now = get_current_utc()
        intent = self._detect_temporal_intent(query)
        effective_recency_weight = recency_weight if recency_weight is not None else intent["recency_boost"]
        is_explicit_time_query = bool(
            intent["time_window_days"] is not None or
            intent["start_date"] is not None or
            intent["is_future_query"]
        )

        q_vec = self._embed_query_vector(query)
        if q_vec is None:
            return []

        where_parts = []
        if job_id:
            where_parts.append({"job_id": job_id})
        time_where = self._window_where(intent, now) if is_explicit_time_query else None
        if time_where:
            where_parts.append(time_where)
        where = where_parts[0] if len(where_parts) == 1 else ({"$and": where_parts} if where_parts else None)

        has_meta_filter = any([skills, location, status, min_salary is not None])
        fetch_n = max(top_k * 10, 100) if has_meta_filter else max(top_k * 4, 30)
        hits = self.store.query(q_vec, n_results=fetch_n, where=where)
        if not hits and time_where:
            # Nothing inside the explicit window: fall back to a plain semantic search
            hits = self.store.query(q_vec, n_results=fetch_n,
                                    where={"job_id": job_id} if job_id else None)

        scored: List[TemporalChunk] = []
        for h in hits:
            meta = h["metadata"]
            if not _matches_metadata_filters(meta, doc_text=h.get("text", ""), skills=skills, location=location, status=status, min_salary=min_salary):
                continue
            sem_score = float(h["similarity"])
            if not is_explicit_time_query and sem_score < MIN_SIMILARITY:
                continue

            event_dt = datetime.fromtimestamp(meta["event_time"], tz=timezone.utc)
            temp_score = self.calculate_temporal_score(
                event_time=event_dt, now=now,
                time_window_days=intent["time_window_days"],
                start_date=intent["start_date"], end_date=intent["end_date"],
                is_future_query=intent["is_future_query"],
            )
            if not is_explicit_time_query:
                final_score = (1.0 - effective_recency_weight) * sem_score + effective_recency_weight * (sem_score * temp_score)
            else:
                final_score = (1.0 - effective_recency_weight) * sem_score + effective_recency_weight * temp_score
            if final_score < 0.02:
                continue

            chunk = TemporalChunk(
                chunk_id=h["id"],
                job_id=meta.get("job_id", ""),
                company=meta.get("company", ""),
                job_title=meta.get("title", ""),
                event_id=meta.get("event_id"),
                event_type=meta.get("event_type", "JOB_PROFILE" if meta.get("kind") == "job" else None),
                timestamp=event_dt,
                text=h["text"],
                score=round(final_score, 4),
                semantic_score=round(sem_score, 4),
                temporal_score=round(temp_score, 4),
                relative_time_str=fmt_datetime(event_dt),
            )
            scored.append(chunk)

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]

    def _embed_query_vector(self, query: str) -> Optional[np.ndarray]:
        return embed_query(query, self._gemini_client, self.store.model)

    def format_temporal_context(self, retrieved_chunks: List[TemporalChunk]) -> str:
        """Formats retrieved chunks into a chronologically ordered context block."""
        if not retrieved_chunks:
            return "No matching jobs or timeline events found in the database."

        jobs_map: Dict[str, List[TemporalChunk]] = {}
        for chunk in retrieved_chunks:
            jobs_map.setdefault(f"{chunk.company} - {chunk.job_title} (ID: {chunk.job_id})", []).append(chunk)

        lines = ["=== RELEVANT APPLICATION TIMELINE CONTEXT (TIME-SERIES RAG) ==="]
        for job_label, chunks in jobs_map.items():
            lines.append(f"\n--- {job_label} ---")
            for c in sorted(chunks, key=lambda c: c.timestamp):
                lines.append(f"• [Timestamp: {fmt_datetime(c.timestamp)}] (Relevance Score: {c.score:.2f})")
                for text_line in c.text.split("\n"):
                    lines.append(f"    {text_line}")
        lines.append("\n==============================================================")
        return "\n".join(lines)
