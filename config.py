"""
config.py — Central configuration for the Multi-Stage RAG Failover Agent.
All thresholds, model names, paths, and tunable parameters live here.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── API ─────────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ── Models ───────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"          # 384-dim, fast & accurate
GEMINI_MODEL: str    = "gemini-1.5-flash"           # Used for both expander & synthesizer

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR         = os.path.join(BASE_DIR, "data", "docs")
INDEX_DIR        = os.path.join(BASE_DIR, "data", "faiss_index")
INDEX_FILE       = os.path.join(INDEX_DIR, "index.faiss")
METADATA_FILE    = os.path.join(INDEX_DIR, "metadata.json")

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE:    int = 512   # characters
CHUNK_OVERLAP: int = 64    # characters of overlap between consecutive chunks

# ── Retrieval Thresholds ─────────────────────────────────────────────────────
# Cosine similarity scores (inner-product on L2-normalised vectors, range 0–1)
STRICT_THRESHOLD: float = 0.75   # Stage 1 — high confidence hit
BROAD_THRESHOLD:  float = 0.50   # Stage 2 — relaxed fallback
STAGE4_MIN_CHUNKS: int  = 1      # Stage 4 runs if at least this many chunks exist
TOP_K_STRICT: int  = 5           # Docs returned in Stage 1
TOP_K_BROAD:  int  = 10          # Docs returned in Stage 2

# ── Query Expansion ───────────────────────────────────────────────────────────
NUM_EXPANDED_QUERIES: int = 3    # Gemini generates this many alternative queries

# ── Synthesis ────────────────────────────────────────────────────────────────
MAX_CONTEXT_CHARS: int = 8_000   # Rough char limit sent to Gemini for context

# ── Refusal ───────────────────────────────────────────────────────────────────
REFUSAL_MESSAGE: str = (
    "I'm sorry, but I don't have enough information in my knowledge base "
    "to answer your question reliably. Please try rephrasing, or ask about "
    "a topic covered in the uploaded documents."
)
