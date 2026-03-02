"""
synthesizer.py — RAG answer generation via Gemini (google-genai SDK).

Responsibilities:
  - Build a structured RAG prompt from (query, context_chunks)
  - Enforce context-only synthesis: the LLM must NOT use outside knowledge
  - Call Gemini and return the generated answer string
"""

from google import genai

import config

_client = genai.Client(api_key=config.GEMINI_API_KEY)


# ── Prompt template ───────────────────────────────────────────────────────────

SYNTHESIS_PROMPT = """\
You are a precise question-answering assistant operating in strict \
CONTEXT-ONLY mode.

Rules you MUST follow:
1. Answer ONLY using information present in the PROVIDED CONTEXT below.
2. Do NOT use any external knowledge, training data, or assumptions.
3. If the context does not contain enough information to answer the question \
   fully, explicitly state what is and isn't covered by the context.
4. Cite the source document name after each fact you use, in parentheses.
5. Be concise but complete. Use bullet points when listing multiple facts.

===========================================
PROVIDED CONTEXT:
{context}
===========================================

USER QUESTION:
{query}

ANSWER:"""


# ── Context builder ───────────────────────────────────────────────────────────

def _build_context(chunks: list[dict]) -> str:
    """Concatenate retrieved chunks into a single context block."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "unknown")
        text   = chunk.get("text", "").strip()
        parts.append(f"[{i}] (Source: {source})\n{text}")
    context = "\n\n".join(parts)
    return context[: config.MAX_CONTEXT_CHARS]


# ── Public API ────────────────────────────────────────────────────────────────

def synthesize(query: str, chunks: list[dict]) -> str:
    """
    Generate an answer from retrieved context using Gemini.

    Args:
        query:  The user's original question.
        chunks: List of retrieved chunk dicts (each has 'text', 'source', 'score').

    Returns:
        The generated answer string.
    """
    context = _build_context(chunks)
    prompt  = SYNTHESIS_PROMPT.format(context=context, query=query)

    try:
        response = _client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        return f"Synthesis error: {e}"
