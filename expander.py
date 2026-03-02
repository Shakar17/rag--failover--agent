"""
expander.py — Gemini-powered query expansion for Stage 3 (google-genai SDK).

When strict and broad retrieval both fail, this module asks Gemini to generate
semantically diverse alternative phrasings of the original query.
"""

from google import genai
from google.genai import types

import config

# Initialise client once
_client = genai.Client(api_key=config.GEMINI_API_KEY)


EXPANSION_PROMPT_TEMPLATE = """\
You are a query expansion assistant for a retrieval-augmented generation system.

Given the user's original query, generate exactly {n} semantically diverse \
alternative phrasings or sub-questions that would help retrieve relevant \
information from a document corpus. The alternatives should:
  - Be different in wording but faithful to the original intent
  - Cover different angles / synonyms of the query
  - Be concise (one sentence each)
  - NOT include the original query

Output ONLY the {n} queries, one per line, with no numbering, bullets, or \
extra commentary.

Original query: {query}
"""


def expand_query(query: str) -> list[str]:
    """
    Call Gemini to produce alternative query formulations.

    Returns:
        A list of up to NUM_EXPANDED_QUERIES alternative query strings.
        Falls back to an empty list if the API call fails.
    """
    prompt = EXPANSION_PROMPT_TEMPLATE.format(
        n=config.NUM_EXPANDED_QUERIES,
        query=query,
    )
    try:
        response = _client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
        )
        raw = response.text.strip()
        alternatives = [line.strip() for line in raw.splitlines() if line.strip()]
        return alternatives[: config.NUM_EXPANDED_QUERIES]
    except Exception as e:
        print(f"[expander] WARNING: Query expansion failed: {e}")
        return []
