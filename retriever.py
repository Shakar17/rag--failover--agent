"""
retriever.py — FAISS-based similarity retrieval with configurable thresholds.

Exposes two functions:
  strict_retrieve(query, model, index, metadata) → list[dict]
  broad_retrieve(query, model, index, metadata)  → list[dict]

Each returned dict contains:
  {
    "text":   str,    # chunk text
    "source": str,    # source filename
    "score":  float,  # cosine similarity (0–1)
  }
"""

import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

import config


# ── Index loader ──────────────────────────────────────────────────────────────

def load_index() -> tuple[faiss.IndexFlatIP, list[dict]]:
    """Load the FAISS index and metadata from disk. Returns (index, metadata)."""
    if not os.path.exists(config.INDEX_FILE):
        raise FileNotFoundError(
            f"FAISS index not found at {config.INDEX_FILE}. "
            "Run `python ingest.py` first."
        )
    index = faiss.read_index(config.INDEX_FILE)
    with open(config.METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


# ── Core search ───────────────────────────────────────────────────────────────

def _embed_query(query: str, model: SentenceTransformer) -> np.ndarray:
    vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    return vec


def _search(
    query: str,
    model: SentenceTransformer,
    index: faiss.IndexFlatIP,
    metadata: list[dict],
    top_k: int,
    threshold: float,
) -> list[dict]:
    """Run FAISS search and filter results by score threshold."""
    if index.ntotal == 0:
        return []

    q_vec = _embed_query(query, model)
    k = min(top_k, index.ntotal)
    scores, indices = index.search(q_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        if float(score) < threshold:
            continue
        meta = metadata[idx]
        results.append({
            "text":   meta["chunk_text"],
            "source": meta["source"],
            "score":  round(float(score), 4),
        })

    # Sort by descending score (FAISS usually does this, but ensure it)
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


# ── Public API ────────────────────────────────────────────────────────────────

def strict_retrieve(
    query: str,
    model: SentenceTransformer,
    index: faiss.IndexFlatIP,
    metadata: list[dict],
) -> list[dict]:
    """
    Stage 1 — Strict high-threshold retrieval.
    Returns docs with cosine similarity ≥ STRICT_THRESHOLD.
    """
    return _search(
        query, model, index, metadata,
        top_k=config.TOP_K_STRICT,
        threshold=config.STRICT_THRESHOLD,
    )


def broad_retrieve(
    query: str,
    model: SentenceTransformer,
    index: faiss.IndexFlatIP,
    metadata: list[dict],
) -> list[dict]:
    """
    Stage 2 — Broad low-threshold fallback retrieval.
    Returns docs with cosine similarity ≥ BROAD_THRESHOLD.
    """
    return _search(
        query, model, index, metadata,
        top_k=config.TOP_K_BROAD,
        threshold=config.BROAD_THRESHOLD,
    )


def best_effort_retrieve(
    query: str,
    model: SentenceTransformer,
    index: faiss.IndexFlatIP,
    metadata: list[dict],
) -> list[dict]:
    """
    Stage 4 helper — retrieves top-k results regardless of threshold.
    Used when even the broad threshold fails; we use whatever we have.
    """
    return _search(
        query, model, index, metadata,
        top_k=config.TOP_K_BROAD,
        threshold=0.0,   # no threshold — take everything
    )
