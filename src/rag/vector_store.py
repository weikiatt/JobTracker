"""
Chroma-backed vector store for the RAG engines.

Design:
- SQLite (data/job_tracker.db) stays the source of truth. Chroma is a derived index
  that can be rebuilt from SQLite at any time.
- Each chunk is one Chroma record:
    id         stable chunk id, e.g. "evt_<id>", "job_<id>", "prof_<id>"
    embedding  vector of the DESCRIPTIVE text only (no status, dates or ids)
    document   the readable chunk text returned to the model
    metadata   filterable fields: kind, job_id, company, title, status,
               event_time / applied_at (unix seconds, UTC), content_hash
- Re-embedding happens only when the descriptive text changes (content_hash differs).
  Status or date changes update metadata only, with no embedding call.
- Stale chunks (deleted events or jobs) are removed on each sync.
"""

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.config import Config

logger = logging.getLogger(__name__)

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:  # keeps the app importable if chromadb is missing
    chromadb = None


def content_hash(text: str, model: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


def to_unix(dt: Optional[datetime]) -> Optional[float]:
    """Store times as unix seconds (UTC) so Chroma can range-filter them."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class ChromaStore:
    """
    One Chroma folder per index (profile, timeline). Each folder has a collection
    named after the embedding model, so vectors from different models never mix.
    """

    def __init__(self, path: Path, model: Optional[str] = None):
        if chromadb is None:
            raise RuntimeError("chromadb is not installed. Run: pip install chromadb")
        self.model = model or Config.EMBEDDING_MODEL
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.path), settings=Settings(anonymized_telemetry=False)
        )
        safe_model = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.model)
        self._collection = self._client.get_or_create_collection(
            name=f"chunks__{safe_model}",
            embedding_function=None,  # we supply vectors ourselves
            metadata={"hnsw:space": "cosine"},
        )

    # ---------- reads ----------

    def existing(self, ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """Return {id: {"content_hash", "doc_hash"}} for ids already stored."""
        if not ids:
            return {}
        got = self._collection.get(ids=list(ids), include=["metadatas"])
        return {
            cid: {
                "content_hash": (meta or {}).get("content_hash"),
                "doc_hash": (meta or {}).get("doc_hash"),
            }
            for cid, meta in zip(got["ids"], got["metadatas"])
        }

    def all_ids(self) -> List[str]:
        return list(self._collection.get(include=[])["ids"])

    def count(self) -> int:
        return self._collection.count()

    def count_by_kind(self) -> Dict[str, int]:
        """{"job": n, "event": n} record counts, from metadata only."""
        got = self._collection.get(include=["metadatas"])
        out: Dict[str, int] = {}
        for meta in got["metadatas"]:
            kind = (meta or {}).get("kind", "unknown")
            out[kind] = out.get(kind, 0) + 1
        return out

    def ids_for_job(self, job_id: str) -> List[str]:
        """All record ids belonging to one job, in a single metadata query."""
        got = self._collection.get(where={"job_id": job_id}, include=[])
        return list(got["ids"])

    def query(
        self,
        vector: np.ndarray,
        n_results: int,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Nearest chunks to `vector`, optionally filtered on metadata. Empty if no vector."""
        if vector is None or self._collection.count() == 0:
            return []
        kwargs: Dict[str, Any] = {
            "query_embeddings": [vector.tolist()],
            "n_results": min(n_results, self._collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        res = self._collection.query(**kwargs)
        out = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append({
                "id": cid,
                "text": doc,
                "metadata": meta or {},
                # cosine distance -> similarity in [0, 1] for ranking
                "similarity": max(0.0, 1.0 - float(dist)),
            })
        return out

    # ---------- writes ----------

    def upsert_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: Dict[str, List[float]],
    ) -> None:
        """
        chunks: [{"id", "embed_text", "document", "metadata"}]
        embeddings: {id: vector} for chunks whose embed_text changed.
        Chunks without a new vector get a metadata/document-only update.
        """
        new_ids = [c["id"] for c in chunks if c["id"] in embeddings]
        if new_ids:
            by_id = {c["id"]: c for c in chunks}
            self._collection.upsert(
                ids=new_ids,
                embeddings=[embeddings[i] for i in new_ids],
                documents=[by_id[i]["document"] for i in new_ids],
                metadatas=[by_id[i]["metadata"] for i in new_ids],
            )

        meta_only = [c for c in chunks if c["id"] not in embeddings]
        if meta_only:
            # Pass the stored vectors back explicitly. Without them Chroma re-embeds the
            # document with its own default 384-dim model, which mismatches our 3072-dim index.
            ids = [c["id"] for c in meta_only]
            stored = self._collection.get(ids=ids, include=["embeddings"])
            vectors_by_id = {i: v for i, v in zip(stored["ids"], stored["embeddings"])}
            present = [i for i in ids if i in vectors_by_id]
            if present:
                by_id = {c["id"]: c for c in meta_only}
                self._collection.update(
                    ids=present,
                    embeddings=[vectors_by_id[i] for i in present],
                    documents=[by_id[i]["document"] for i in present],
                    metadatas=[by_id[i]["metadata"] for i in present],
                )

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._collection.delete(ids=list(ids))
