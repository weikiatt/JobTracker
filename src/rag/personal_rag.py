"""
Personal Profile & Candidate Background RAG Engine.
Dedicated retrieval for personal bio, career history, skills,
work preferences, STAR interview stories, and resume highlights.

Vectors live in Chroma (src/rag/vector_store.py). SQLite stays the source of truth.
"""

from typing import List, Optional, Dict, Any, Tuple
import numpy as np

from src.config import Config
from src.storage.database import Database
from src.models import ProfileEntry, ProfileCategory, get_current_utc
from src.rag.embedding_store import embed_texts, embed_query
from src.rag.vector_store import ChromaStore, content_hash, to_unix

try:
    from google import genai
except ImportError:
    genai = None


def _embed_text(entry: ProfileEntry) -> str:
    """Only descriptive text is embedded. Dates, ids and tags-as-metadata are not."""
    return f"[{entry.category.value}] {entry.title}\n{entry.content}"


class PersonalRAGEngine:
    def __init__(self, db: Optional[Database] = None, store: Optional[ChromaStore] = None):
        self.db = db or Database()
        self._gemini_client = None
        self._cached_entries: List[ProfileEntry] = []
        self._store = store
        self._reconciled = False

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
            self._store = ChromaStore(path=self.db.db_path.parent / "chroma" / "profile")
        return self._store

    # ---------- sync ----------

    def add_fact(
        self,
        category: ProfileCategory,
        title: str,
        content: str,
        tags: Optional[List[str]] = None
    ) -> ProfileEntry:
        """Add or save a piece of personal information."""
        entry = ProfileEntry(
            category=category,
            title=title,
            content=content,
            tags=tags or []
        )
        saved = self.db.save_profile_entry(entry)
        self.reindex()
        return saved

    def reindex(self):
        """
        Sync Chroma with the profile table.
        - Changed descriptive text: re-embedded (one call each, only for those entries).
        - Unchanged text: no embedding call.
        - Entries deleted from SQLite: removed from Chroma.
        """
        entries = self.db.list_profile_entries()
        self._cached_entries = entries

        chunks = []
        for e in entries:
            text = _embed_text(e)
            chunks.append({
                "id": f"prof_{e.id}",
                "embed_text": text,
                "document": text,
                "metadata": {
                    "kind": "profile",
                    "category": e.category.value,
                    "title": e.title,
                    "content_hash": content_hash(text, self.store.model),
                    "updated_at": to_unix(e.updated_at),
                },
            })

        self._sync_chunks(chunks)
        self._reconciled = True

    def _sync_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Embed only new or changed texts, upsert, and delete stale ids."""
        store = self.store
        wanted = {c["id"] for c in chunks}

        # Remove profile chunks whose entries no longer exist
        stale = [i for i in store.all_ids() if i.startswith("prof_") and i not in wanted]
        store.delete(stale)

        stored = store.existing([c["id"] for c in chunks])
        needs_embed = [
            c for c in chunks
            if stored.get(c["id"], {}).get("content_hash") != c["metadata"]["content_hash"]
        ]

        embeddings: Dict[str, List[float]] = {}
        failed: set = set()
        if needs_embed:
            vectors = embed_texts([c["embed_text"] for c in needs_embed], self._gemini_client, store.model)
            for c, v in zip(needs_embed, vectors):
                if v is None:
                    # Quota or network failure: skip, so the next sync retries this chunk
                    failed.add(c["id"])
                else:
                    embeddings[c["id"]] = v

        # Chunks with no new vector and no stored vector are not written
        writable = [c for c in chunks if c["id"] not in failed]
        store.upsert_chunks(writable, embeddings)

    # ---------- retrieval ----------

    def _embed_query(self, query: str) -> Optional[np.ndarray]:
        return embed_query(query, self._gemini_client, self.store.model)

    def retrieve(
        self,
        query: str,
        category: Optional[ProfileCategory] = None,
        top_k: int = 4
    ) -> List[Tuple[ProfileEntry, float]]:
        """Retrieve relevant personal facts for a query, most similar first."""
        if not self._reconciled:
            self.reindex()
        else:
            self._cached_entries = self.db.list_profile_entries()
        if not self._cached_entries:
            return []

        by_id = {f"prof_{e.id}": e for e in self._cached_entries}
        where = {"category": category.value} if category else None

        q_vec = self._embed_query(query)
        hits = []
        if q_vec is not None:
            hits = self.store.query(q_vec, n_results=top_k, where=where)

        results: List[Tuple[ProfileEntry, float]] = []
        for h in hits:
            entry = by_id.get(h["id"])
            if entry is None or h["similarity"] < 0.02:
                continue
            results.append((entry, round(h["similarity"], 4)))

        # Identity/profile questions with no vector hit fall back to bio and education
        if not results:
            q_lower = query.lower()
            identity_keywords = ["who am i", "my name", "who i am", "my background", "about me", "myself", "my degree", "my gpa", "my profile", "profile"]
            if any(k in q_lower for k in identity_keywords):
                bio_entries = [
                    (e, 0.95) for e in self._cached_entries
                    if e.category in [ProfileCategory.BIO, ProfileCategory.EDUCATION]
                ]
                results.extend(bio_entries[:top_k])

        return results[:top_k]

    def format_profile_context(self, retrieved: List[Tuple[ProfileEntry, float]]) -> str:
        """Formats retrieved personal information into an LLM prompt block."""
        if not retrieved:
            all_entries = self.db.list_profile_entries()
            if not all_entries:
                return "Personal Candidate Context: No personal background recorded yet."
            retrieved = [(e, 1.0) for e in all_entries[:3]]

        lines = ["=== CANDIDATE PERSONAL BACKGROUND & PROFILE CONTEXT ==="]
        for entry, score in retrieved:
            tags_str = f" [Tags: {', '.join(entry.tags)}]" if entry.tags else ""
            lines.append(f"\n• [{entry.category.value}] {entry.title}{tags_str} (Relevance: {score:.2f})")
            for text_line in entry.content.split("\n"):
                if text_line.strip():
                    lines.append(f"    {text_line}")
        lines.append("\n=======================================================")
        return "\n".join(lines)

    def import_resume_text(self, resume_text: str) -> int:
        """Parse raw resume or bio text and store categorized entries."""
        sections = resume_text.strip().split("\n\n")
        count = 0
        now = get_current_utc()

        for idx, sec in enumerate(sections):
            sec = sec.strip()
            if not sec or len(sec) < 15:
                continue

            sec_lower = sec.lower()
            category = ProfileCategory.EXPERIENCE

            if any(k in sec_lower for k in ["skill", "technologies", "languages", "tools", "stack"]):
                category = ProfileCategory.SKILL
                title = "Skills & Tech Stack"
            elif any(k in sec_lower for k in ["education", "degree", "university", "college", "bachelor", "master", "phd"]):
                category = ProfileCategory.EDUCATION
                title = "Education & Degrees"
            elif any(k in sec_lower for k in ["project", "built", "engineered", "developed", "portfolio"]):
                category = ProfileCategory.PROJECT
                title = f"Project Highlight {idx+1}"
            elif any(k in sec_lower for k in ["preference", "target salary", "remote", "location preference"]):
                category = ProfileCategory.PREFERENCE
                title = "Career Preferences & Goals"
            elif any(k in sec_lower for k in ["bio", "summary", "about me", "objective"]):
                category = ProfileCategory.BIO
                title = "Professional Summary & Bio"
            else:
                first_line = sec.split("\n")[0][:40]
                title = f"Background: {first_line}"

            entry = ProfileEntry(
                category=category,
                title=title,
                content=sec,
                tags=[category.name.lower()]
            )
            self.db.save_profile_entry(entry)
            count += 1

        self.reindex()
        return count
