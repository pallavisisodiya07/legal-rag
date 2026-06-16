"""Retrieval + the cite-or-abstain policy.

cite-or-abstain is the single most important behaviour in a legal assistant: if
the document does not contain the answer, the system says so instead of guessing.
This is what keeps it honest and is the main safeguard against hallucination.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from . import llm
from .config import settings
from .embeddings import Embedder
from .vector_store import Chunk, DocumentIndex


@dataclass
class Source:
    index: int
    text: str
    score: float


@dataclass
class Answer:
    answer: str
    abstained: bool
    sources: List[Source]


def retrieve(embedder: Embedder, index: DocumentIndex, question: str,
             top_k: int) -> List[Tuple[Chunk, float]]:
    query_vec = embedder.embed_query(question, index.embedded.handle)
    sims = embedder.similarities(query_vec, index.embedded.matrix)
    order = np.argsort(-sims)[:top_k]
    return [(index.chunks[i], float(sims[i])) for i in order]


def answer_question(embedder: Embedder, index: DocumentIndex, question: str) -> Answer:
    hits = retrieve(embedder, index, question, settings.top_k)

    # Abstain if nothing is even weakly relevant.
    if not hits or hits[0][1] < settings.abstain_threshold:
        return Answer(
            answer=("I could not find information about that in your document. "
                    "Please consult a licensed attorney for legal advice."),
            abstained=True,
            sources=[],
        )

    contexts = [chunk for chunk, _ in hits]
    text = llm.generate(question, contexts)

    # The generator may also decide the context does not actually contain the answer.
    if llm.NOT_FOUND.lower() in text.lower():
        return Answer(answer=text, abstained=True, sources=[])

    sources = [Source(index=c.index, text=c.text, score=s) for c, s in hits]
    return Answer(answer=text, abstained=False, sources=sources)
