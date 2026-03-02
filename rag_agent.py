"""
rag_agent.py — 5-Stage RAG Failover Orchestrator.

Pipeline:
  Stage 1 → Strict Retrieval  (score ≥ STRICT_THRESHOLD)
  Stage 2 → Broad Retrieval   (score ≥ BROAD_THRESHOLD)
  Stage 3 → Gemini Query Expansion + re-run Stages 1 & 2
  Stage 4 → Context-Only Synthesis with best-effort chunks
  Stage 5 → Graceful Refusal (empty vector store or truly out-of-domain)

Returns a structured result dict on every call.
"""

from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer

import config
import retriever  as ret
import expander   as exp
import synthesizer as syn


# ── Result Schema ─────────────────────────────────────────────────────────────

@dataclass
class RAGResult:
    query:           str
    answer:          str
    stage_reached:   int            # 1–5
    stage_label:     str            # human-readable
    chunks_used:     list[dict] = field(default_factory=list)
    expanded_queries: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.stage_reached < 5

    def to_dict(self) -> dict:
        return {
            "query":            self.query,
            "answer":           self.answer,
            "stage_reached":    self.stage_reached,
            "stage_label":      self.stage_label,
            "chunks_used":      self.chunks_used,
            "expanded_queries": self.expanded_queries,
            "success":          self.success,
        }


STAGE_LABELS = {
    1: "✅ Stage 1 — Strict Retrieval",
    2: "🟡 Stage 2 — Broad Retrieval",
    3: "🔵 Stage 3 — Query Expansion",
    4: "🟠 Stage 4 — Best-Effort Synthesis",
    5: "🔴 Stage 5 — Refusal",
}


# ── Agent ─────────────────────────────────────────────────────────────────────

class RAGAgent:
    """
    Stateful agent that holds loaded model + index in memory for fast reuse.

    Usage:
        agent = RAGAgent()
        result = agent.run("What is the refund policy?")
        print(result.answer)
    """

    def __init__(self) -> None:
        print("[RAGAgent] 🔧  Loading embedding model …")
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.index    = None
        self.metadata = None
        self._load_index()

    def _load_index(self) -> None:
        """Load or reload FAISS index from disk."""
        try:
            self.index, self.metadata = ret.load_index()
            print(f"[RAGAgent] ✅  Index loaded — {self.index.ntotal} vectors")
        except FileNotFoundError:
            print("[RAGAgent] ⚠️   No index found. Run `python ingest.py` first.")
            self.index    = None
            self.metadata = []

    def reload_index(self) -> None:
        """Call this after re-ingestion to hot-reload the index without restarting."""
        self._load_index()

    # ── Stage runner helpers ──────────────────────────────────────────────────

    def _stage1(self, query: str) -> list[dict]:
        return ret.strict_retrieve(query, self.model, self.index, self.metadata)

    def _stage2(self, query: str) -> list[dict]:
        return ret.broad_retrieve(query, self.model, self.index, self.metadata)

    def _stage3(self, query: str) -> tuple[list[dict], list[str]]:
        """Expand query and re-run stages 1 & 2 for each alternative."""
        alternatives = exp.expand_query(query)
        if not alternatives:
            return [], []

        best_chunks: list[dict] = []
        for alt in alternatives:
            # Try strict first, then broad for each alternative
            chunks = self._stage1(alt)
            if not chunks:
                chunks = self._stage2(alt)
            if chunks:
                best_chunks.extend(chunks)

        # Deduplicate by chunk text, keep highest score per text
        seen: dict[str, dict] = {}
        for c in best_chunks:
            key = c["text"][:100]
            if key not in seen or c["score"] > seen[key]["score"]:
                seen[key] = c

        deduped = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        return deduped[: config.TOP_K_BROAD], alternatives

    def _stage4_chunks(self, query: str) -> list[dict]:
        """Best-effort retrieval — returns top docs regardless of threshold."""
        return ret.best_effort_retrieve(query, self.model, self.index, self.metadata)

    # ── Main entrypoint ───────────────────────────────────────────────────────

    def run(self, query: str) -> RAGResult:
        """
        Execute the full 5-stage failover pipeline and return a RAGResult.
        """
        query = query.strip()

        # Guard: no index available
        if self.index is None or self.index.ntotal == 0:
            return RAGResult(
                query=query,
                answer=config.REFUSAL_MESSAGE,
                stage_reached=5,
                stage_label=STAGE_LABELS[5],
            )

        # ── Stage 1: Strict Retrieval ─────────────────────────────────────────
        print(f"[RAGAgent] Stage 1 — strict retrieval for: '{query[:80]}'")
        chunks = self._stage1(query)
        if chunks:
            answer = syn.synthesize(query, chunks)
            return RAGResult(
                query=query,
                answer=answer,
                stage_reached=1,
                stage_label=STAGE_LABELS[1],
                chunks_used=chunks,
            )

        # ── Stage 2: Broad Retrieval ──────────────────────────────────────────
        print("[RAGAgent] Stage 2 — broad retrieval …")
        chunks = self._stage2(query)
        if chunks:
            answer = syn.synthesize(query, chunks)
            return RAGResult(
                query=query,
                answer=answer,
                stage_reached=2,
                stage_label=STAGE_LABELS[2],
                chunks_used=chunks,
            )

        # ── Stage 3: Gemini Query Expansion ───────────────────────────────────
        print("[RAGAgent] Stage 3 — Gemini query expansion …")
        chunks, alternatives = self._stage3(query)
        if chunks:
            answer = syn.synthesize(query, chunks)
            return RAGResult(
                query=query,
                answer=answer,
                stage_reached=3,
                stage_label=STAGE_LABELS[3],
                chunks_used=chunks,
                expanded_queries=alternatives,
            )

        # ── Stage 4: Best-Effort Context-Only Synthesis ───────────────────────
        print("[RAGAgent] Stage 4 — best-effort context synthesis …")
        chunks = self._stage4_chunks(query)
        if chunks and len(chunks) >= config.STAGE4_MIN_CHUNKS:
            answer = syn.synthesize(query, chunks)
            # Prefix with a transparency note
            answer = (
                "⚠️ **Low-confidence answer** — no strongly relevant documents "
                "were found. The answer below is based on loosely related context:\n\n"
                + answer
            )
            return RAGResult(
                query=query,
                answer=answer,
                stage_reached=4,
                stage_label=STAGE_LABELS[4],
                chunks_used=chunks,
                expanded_queries=alternatives if alternatives else [],
            )

        # ── Stage 5: Graceful Refusal ─────────────────────────────────────────
        print("[RAGAgent] Stage 5 — refusing (out-of-domain or empty corpus).")
        return RAGResult(
            query=query,
            answer=config.REFUSAL_MESSAGE,
            stage_reached=5,
            stage_label=STAGE_LABELS[5],
            expanded_queries=alternatives if alternatives else [],
        )
