"""Shared test setup."""
import hashlib
import re
import numpy as np
import pytest

from src.integrations.sheets_sync import GoogleSheetsSyncEngine
import src.rag.temporal_rag as trag
import src.rag.personal_rag as prag


def _hash_vec(text: str, dim: int = 512) -> list[float]:
    """Deterministic unit vector from word tokens so offline RAG tests rank matching terms."""
    vec = np.zeros(dim, dtype=np.float32)
    vec[0] = 3.2  # shared baseline so semantic queries without exact word overlap stay > 0
    for tok in set(re.findall(r"[a-z0-9]+", (text or "").lower())):
        for key in (tok, tok[:5]) if len(tok) > 5 else (tok,):
            idx = 1 + (int(hashlib.md5(key.encode()).hexdigest(), 16) % (dim - 1))
            vec[idx] += 1.0
    return (vec / float(np.linalg.norm(vec))).tolist()


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Patch RAG embedding calls with deterministic offline vectors."""
    def fake_embed_texts(texts, client, model=None):
        return [_hash_vec(t) for t in texts]

    def fake_embed_query(text, client, model=None):
        return np.array(_hash_vec(text), dtype=np.float32)

    for mod in (trag, prag):
        monkeypatch.setattr(mod, "embed_texts", fake_embed_texts)
        monkeypatch.setattr(mod, "embed_query", fake_embed_query)


@pytest.fixture(autouse=True)
def never_write_to_google_sheets(monkeypatch):
    """
    save_job and update_job_status push a row to the user's real Google Sheet when
    credentials.json and GOOGLE_SHEET_URL are present. Tests must never do that.
    With no worksheet, every push returns "skipped".
    """
    monkeypatch.setattr(GoogleSheetsSyncEngine, "_get_gspread_sheet", lambda self: None)
