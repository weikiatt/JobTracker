from types import SimpleNamespace
import numpy as np

from src.config import Config
from src.rag import embedding_store


def test_embed_texts_retries_on_429_and_returns_none_on_failure(monkeypatch):
    monkeypatch.setattr(Config, "is_gemini_key_valid", classmethod(lambda cls: True))
    monkeypatch.setattr(embedding_store.time, "sleep", lambda _: None)

    attempts = {"count": 0}

    class FakeModels:
        @staticmethod
        def embed_content(model, contents):
            attempts["count"] += 1
            if contents == "ok_after_retry" and attempts["count"] == 1:
                raise RuntimeError("429 Too Many Requests")
            if contents == "always_fail":
                raise RuntimeError("429 Too Many Requests")
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0])])

    client = SimpleNamespace(models=FakeModels())
    vecs = embedding_store.embed_texts(["ok_after_retry", "always_fail"], client)
    assert vecs[0] == [3.0, 4.0]
    assert vecs[1] is None


def test_embed_query_normalizes_to_unit_vector(monkeypatch):
    monkeypatch.setattr(Config, "is_gemini_key_valid", classmethod(lambda cls: True))

    class FakeModels:
        @staticmethod
        def embed_content(model, contents):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0])])

    vec = embedding_store.embed_query("hello", SimpleNamespace(models=FakeModels()))
    assert isinstance(vec, np.ndarray)
    assert np.isclose(np.linalg.norm(vec), 1.0)
    assert np.allclose(vec, [0.6, 0.8])
    assert embedding_store.embed_query("hello", None) is None
