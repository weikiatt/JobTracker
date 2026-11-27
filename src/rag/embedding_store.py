"""
Embedding calls for the RAG engines.

No database caching here. The vector store (Chroma) keeps each chunk's vector
together with a hash of the text it was made from, so a text is only embedded
again when that text changes. Queries are embedded fresh each time and not stored.
"""

import time
from typing import List, Optional

import numpy as np

from src.config import Config

MAX_RETRIES = 3          # retries per text on 429 / transient errors
RETRY_WAIT_S = 20        # wait between retries, long enough for the quota window to reset


def _vector_from(response) -> Optional[List[float]]:
    if getattr(response, "embeddings", None):
        return list(response.embeddings[0].values)
    if getattr(response, "embedding", None):
        return list(response.embedding.values)
    return None


def embed_texts(texts: List[str], client, model: Optional[str] = None) -> List[Optional[List[float]]]:
    """
    Embed texts in batches. Returns one entry per input text, in order:
    a vector, or None where that batch failed (quota, network, bad key).
    """
    model = model or Config.EMBEDDING_MODEL
    out: List[Optional[List[float]]] = [None] * len(texts)
    if not texts or client is None or not Config.is_gemini_key_valid():
        return out

    # Some models (e.g. gemini-embedding-2) merge a batch into ONE vector, so send one text per call.
    # Each text is retried on 429; anything still failing stays None and is retried on the next sync.
    for i, text in enumerate(texts):
        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.embed_content(model=model, contents=text)
                vals = _vector_from(response)
                if vals:
                    out[i] = vals
                break
            except Exception as e:
                if "429" in str(e) and attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_WAIT_S)
                    continue
                break
    return out


def embed_query(text: str, client, model: Optional[str] = None) -> Optional[np.ndarray]:
    """Embed one question, normalised for cosine search. Not cached."""
    model = model or Config.EMBEDDING_MODEL
    if client is None or not Config.is_gemini_key_valid():
        return None
    try:
        response = client.models.embed_content(model=model, contents=text)
        vals = _vector_from(response)
    except Exception:
        return None
    if not vals:
        return None
    v = np.array(vals, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v
