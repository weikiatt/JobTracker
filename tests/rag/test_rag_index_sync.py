"""Index mirrors the database: date filters, reindex, reconcile, honest status."""
from datetime import datetime, timezone, date

import pytest

import src.rag.temporal_rag as trag
from src.storage.database import Database
from src.models import Job, JobStatus, TimelineEvent, EventType
from src.rag.temporal_rag import TemporalRAGEngine


class FakeStore:
    """In-memory stand-in for ChromaStore (no chromadb or embedding calls)."""
    model = "fake"

    def __init__(self):
        self.rows = {}

    def existing(self, ids):
        return {i: {"content_hash": self.rows[i]["metadata"].get("content_hash"),
                    "doc_hash": self.rows[i]["metadata"].get("doc_hash")}
                for i in ids if i in self.rows}

    def all_ids(self): return list(self.rows)
    def count(self): return len(self.rows)
    def delete(self, ids):
        for i in ids: self.rows.pop(i, None)
    def ids_for_job(self, job_id):
        return [i for i, r in self.rows.items() if r["metadata"].get("job_id") == job_id]
    def count_by_kind(self):
        out = {}
        for r in self.rows.values():
            k = r["metadata"]["kind"]; out[k] = out.get(k, 0) + 1
        return out
    def query(self, vector, n_results, where=None): return []
    def upsert_chunks(self, chunks, embeddings):
        for c in chunks:
            self.rows[c["id"]] = {"document": c["document"], "metadata": c["metadata"]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    embedded = []

    def fake_embed(texts, client, model=None):
        embedded.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]

    monkeypatch.setattr(trag, "embed_texts", fake_embed)
    db = Database(db_path=tmp_path / "t.db")
    rag = TemporalRAGEngine(db=db, store=FakeStore())
    return db, rag, embedded


def _job(db, company, y, m, d, status=JobStatus.APPLIED):
    j = Job(title="AI Engineer", company=company, status=status,
            created_at=datetime(y, m, d, tzinfo=timezone.utc))
    db.save_job(j)
    db.add_event(TimelineEvent(job_id=j.id, event_time=j.created_at,
                               event_type=EventType.APPLICATION_SUBMITTED,
                               title=f"Applied {company}", notes="n"))
    return j


def test_date_filter_returns_exact_day(env):
    db, _, _ = env
    for c in ["A", "B", "C"]:
        _job(db, c, 2026, 11, 13)
    _job(db, "D", 2026, 11, 10)
    got = db.list_jobs(date_from=date(2026, 11, 13), date_to=date(2026, 11, 13))
    assert sorted(j.company for j in got) == ["A", "B", "C"]
    assert len(db.list_jobs(date_from=date(2026, 11, 1), date_to=date(2026, 11, 30))) == 4
    assert [j.company for j in db.list_jobs(company="d")] == ["D"]


def test_reconcile_adds_missing_and_is_idempotent(env):
    db, rag, embedded = env
    _job(db, "A", 2026, 11, 13)
    _job(db, "B", 2026, 11, 13)
    stats = rag.reindex(None)
    assert stats["added"] == 4 and rag.index_status()["stale"] is False
    n = len(embedded)
    stats = rag.reindex(None)
    assert stats["added"] == 0 and stats["updated"] == 0 and len(embedded) == n  # nothing re-embedded


def test_reindex_picks_up_new_job_and_removes_deleted(env):
    db, rag, _ = env
    a = _job(db, "A", 2026, 11, 13)
    rag.reindex(None)
    b = _job(db, "B", 2026, 11, 13)
    assert rag.index_status()["stale"] is True          # DB ahead of index
    rag.reindex([b.id])
    assert rag.index_status()["stale"] is False
    db.delete_job(a.id)
    rag.reindex([a.id])
    assert all(r["metadata"]["job_id"] != a.id for r in rag.store.rows.values())


def test_orphans_removed_by_reconcile(env):
    db, rag, _ = env
    a = _job(db, "A", 2026, 11, 13)
    rag.reindex(None)
    db.delete_job(a.id)
    stats = rag.reindex(None)
    assert stats["removed"] >= 1 and rag.store.count() == 0


def test_status_change_embeds_only_the_new_event(env):
    db, rag, embedded = env
    j = _job(db, "A", 2026, 11, 13)
    rag.reindex(None)
    n = len(embedded)
    db.update_job_status(j.id, JobStatus.REJECTED)  # also logs a "Status changed" event
    rag.reindex([j.id])
    # The job profile text and the old event are unchanged, so they are not embedded again.
    # Only the new status-change event is.
    assert len(embedded) == n + 1
    assert "Status changed" in embedded[-1]
    # The job's status metadata still refreshes without re-embedding its text
    assert rag.store.rows[j.id]["metadata"]["status"] == JobStatus.REJECTED.value


def test_metadata_has_sgt_day_and_plain_text_date(env):
    db, rag, _ = env
    j = _job(db, "A", 2026, 11, 13)
    rag.reindex(None)
    row = rag.store.rows[j.id]
    assert row["metadata"]["applied_date"] == "2026-11-13"
    assert row["metadata"]["applied_day"] == 20261113
    assert "13 Nov 2026 (2026-11-13)" in row["document"]


@pytest.mark.parametrize("q", ["jobs i applied on 13 nov 2026", "13th November", "on 2026-11-13", "nov 13"])
def test_explicit_day_parsing(env, q):
    _, rag, _ = env
    start, end = rag._parse_explicit_day(q.lower(), datetime(2026, 11, 18, tzinfo=timezone.utc))
    assert start == datetime(2026, 11, 12, 16, tzinfo=timezone.utc)   # 13 Nov 00:00 SGT
    assert (end - start).days == 1
