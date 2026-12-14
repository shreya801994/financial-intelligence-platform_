"""
embedder.py
==========
Simple wrapper around a sentence‑transformers model for generating embeddings.
The embedding dimension must match the ``PGVECTOR_DIM`` defined in ``.env.example``.
"""

from typing import List
import os

import numpy as np

# Resolve model directory – we use a lightweight pretrained model.
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_MODEL = None


def _get_model():
    """Lazy-load the SentenceTransformer model, preferring local cache."""
    global _MODEL
    if os.getenv("LIGHTWEIGHT_PRODUCTION", "").strip().lower() in {"1", "true", "yes"}:
        raise RuntimeError(
            "SentenceTransformer is disabled in LIGHTWEIGHT_PRODUCTION mode."
        )
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        try:
            _MODEL = SentenceTransformer(_MODEL_NAME, local_files_only=True)
        except Exception:
            _MODEL = SentenceTransformer(_MODEL_NAME)
    return _MODEL


def embed_texts(texts: List[str]) -> np.ndarray:
    """Return a NumPy array of shape (len(texts), dim) with embeddings.
    The function normalises the vectors to unit length to make cosine similarity
    equivalent to inner‑product used by pgvector (`<=>`).
    """
    model = _get_model()
    if not texts:
        return np.empty((0, model.get_sentence_embedding_dimension()))
    embeddings = model.encode(texts, normalize_embeddings=True)
    return np.asarray(embeddings)
