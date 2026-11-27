"""Shared test setup."""
import numpy as np
import pytest

from src.evals.harness import _offline_vec
from src.integrations.sheets_sync import GoogleSheetsSyncEngine
import src.rag.temporal_rag as trag
import src.rag.personal_rag as prag


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Patch RAG embedding calls with deterministic offline vectors."""
    def fake_embed_texts(texts, client, model=None):
        return [_offline_vec(t) for t in texts]

    def fake_embed_query(text, client, model=None):
        return np.array(_offline_vec(text), dtype=np.float32)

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
