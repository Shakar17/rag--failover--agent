"""
ingest.py — Document ingestion pipeline.

Responsibilities:
  1. Load PDF and TXT files from DOCS_DIR
  2. Chunk text using a sliding window
  3. Embed chunks with sentence-transformers
  4. Build a FAISS IndexFlatIP (cosine similarity via L2-normalised vectors)
  5. Persist the index and a metadata JSON sidecar

Usage:
  python ingest.py                  # ingest all docs in data/docs/
  python ingest.py --file path.pdf  # ingest a single file
"""

import os
import json
import argparse
import numpy as np

import fitz                           # PyMuPDF
import faiss
from sentence_transformers import SentenceTransformer

import config


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_pdf(path: str) -> str:
    """Extract raw text from a PDF file using PyMuPDF."""
    doc = fitz.open(path)
    pages = [page.get_text("text") for page in doc]
    doc.close()
    return "\n".join(pages)


def load_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_document(path: str) -> str:
    """Dispatch to the correct loader based on file extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    elif ext in (".txt", ".md"):
        return load_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def sliding_window_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping character-level windows."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if len(c) >= 50]   # drop trivially short chunks


# ── Index helpers ─────────────────────────────────────────────────────────────

def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Create a FlatIP index (inner-product) on L2-normalised vectors → cosine sim."""
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index


def save_index(index: faiss.IndexFlatIP, metadata: list[dict]) -> None:
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    faiss.write_index(index, config.INDEX_FILE)
    with open(config.METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"[ingest] OK  Saved index ({index.ntotal} vectors) -> {config.INDEX_DIR}")


# ── Main ingestion ────────────────────────────────────────────────────────────

def ingest_files(file_paths: list[str]) -> None:
    """Full pipeline: load → chunk → embed → index → save."""
    model = SentenceTransformer(config.EMBEDDING_MODEL)

    all_chunks: list[str] = []
    metadata: list[dict]  = []

    for fp in file_paths:
        filename = os.path.basename(fp)
        print(f"[ingest] >> Processing: {filename}")
        try:
            raw_text = load_document(fp)
        except Exception as e:
            print(f"[ingest]    -> Skipping {filename}: {e}")
            continue

        chunks = sliding_window_chunks(raw_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        print(f"[ingest]    -> {len(chunks)} chunks")

        for idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            metadata.append({
                "source":     filename,
                "chunk_idx":  idx,
                "chunk_text": chunk,
            })

    if not all_chunks:
        print("[ingest] WARNING: No content to index. Place documents in data/docs/")
        return

    print(f"[ingest] Embedding {len(all_chunks)} chunks ...")
    embeddings = model.encode(
        all_chunks,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,   # we normalise inside build_index
    ).astype("float32")

    index = build_index(embeddings)
    save_index(index, metadata)


def ingest_directory(docs_dir: str) -> None:
    supported = (".pdf", ".txt", ".md")
    files = [
        os.path.join(docs_dir, f)
        for f in os.listdir(docs_dir)
        if os.path.splitext(f)[1].lower() in supported
    ]
    if not files:
        print(f"[ingest] WARNING: No supported files found in {docs_dir}")
        return
    print(f"[ingest] Found {len(files)} document(s) in {docs_dir}")
    ingest_files(files)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG index.")
    parser.add_argument("--file", type=str, default=None, help="Path to a single file to ingest")
    args = parser.parse_args()

    if args.file:
        ingest_files([args.file])
    else:
        ingest_directory(config.DOCS_DIR)
