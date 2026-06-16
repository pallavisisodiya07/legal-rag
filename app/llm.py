"""Answer generation.

Two grounded paths:
  * offline   - an extractive baseline that returns the sentence(s) in the
                retrieved passages most relevant to the question, each with a
                [n] citation. Needs no API key, so the app runs out of the box.
  * anthropic / openai - call a real LLM with a strict, grounded system prompt
                that forbids using anything outside the retrieved context and
                requires citations. Enabled by setting an API key + provider.

Every path is "grounded": it answers only from the supplied document passages.
"""
from __future__ import annotations
import re
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import settings
from .vector_store import Chunk

DISCLAIMER = (
    "This tool provides general legal information, not legal advice, and may be "
    "incomplete or inaccurate. For decisions about your situation, consult a "
    "licensed attorney."
)

NOT_FOUND = "I could not find this in your document."

GROUNDED_SYSTEM = (
    "You are a careful legal-document assistant. Answer the user's question using "
    "ONLY the provided context passages from their own document. Cite the passages "
    "you rely on with bracketed numbers like [1], [2]. If the answer is not "
    f"contained in the context, reply exactly: '{NOT_FOUND}' Provide information "
    "only; do not give legal advice or tell the user what they should do."
)


def _split_sentences(text: str) -> List[str]:
    pieces = re.split(r"(?<=[.!?;:])\s+|\n+", text)
    return [p.strip() for p in pieces if p.strip()]


def generate_offline(question: str, contexts: List[Chunk]) -> str:
    sentences: List[str] = []
    owners: List[int] = []
    for position, chunk in enumerate(contexts, start=1):
        for sentence in _split_sentences(chunk.text):
            sentences.append(sentence)
            owners.append(position)

    if not sentences:
        return NOT_FOUND

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform(sentences + [question])
    except ValueError:
        return NOT_FOUND

    sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked = np.argsort(-sims)[:2]
    picked = [(sentences[i], owners[i]) for i in ranked if sims[i] > 0]
    if not picked:
        return NOT_FOUND

    return " ".join(f"{sentence} [{cite}]" for sentence, cite in picked)


def _format_context(contexts: List[Chunk]) -> str:
    return "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(contexts, start=1))


def generate_anthropic(question: str, contexts: List[Chunk]) -> str:
    import httpx
    body = {
        # Set MODEL to a current Claude model string (see docs.claude.com).
        "model": settings.model or "claude-3-5-sonnet-20241022",
        "max_tokens": 600,
        "system": GROUNDED_SYSTEM,
        "messages": [{
            "role": "user",
            "content": f"Context passages:\n{_format_context(contexts)}\n\nQuestion: {question}",
        }],
    }
    resp = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json=body,
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return "".join(
        block.get("text", "") for block in data.get("content", [])
        if block.get("type") == "text"
    ).strip() or NOT_FOUND


def generate_openai(question: str, contexts: List[Chunk]) -> str:
    import httpx
    body = {
        "model": settings.model or "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": GROUNDED_SYSTEM},
            {"role": "user",
             "content": f"Context passages:\n{_format_context(contexts)}\n\nQuestion: {question}"},
        ],
        "temperature": 0.1,
    }
    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json=body,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip() or NOT_FOUND


def generate(question: str, contexts: List[Chunk]) -> str:
    provider = settings.llm_provider
    if provider == "anthropic" and settings.anthropic_api_key:
        return generate_anthropic(question, contexts)
    if provider == "openai" and settings.openai_api_key:
        return generate_openai(question, contexts)
    return generate_offline(question, contexts)
