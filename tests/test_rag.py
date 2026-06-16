from pathlib import Path

from app import rag
from app.chunking import chunk_text
from app.embeddings import get_embedder
from app.vector_store import Chunk, DocumentStore

LEASE = Path(__file__).resolve().parent.parent / "sample_docs" / "sample_lease.txt"


def _build_index():
    text = LEASE.read_text(encoding="utf-8")
    pieces = chunk_text(text)
    chunks = [Chunk(index=i, text=t) for i, t in enumerate(pieces)]
    embedder = get_embedder()
    embedded = embedder.prepare([c.text for c in chunks])
    store = DocumentStore()
    return embedder, store.add("sample_lease.txt", chunks, embedded)


def test_relevant_question_is_answered_with_sources():
    embedder, index = _build_index()
    ans = rag.answer_question(embedder, index, "How much is the security deposit?")
    assert ans.abstained is False
    assert ans.sources, "expected at least one cited source"
    joined = " ".join(s.text.lower() for s in ans.sources)
    assert "deposit" in joined


def test_second_relevant_question_about_pets():
    embedder, index = _build_index()
    ans = rag.answer_question(embedder, index, "Am I allowed to keep a pet?")
    assert ans.abstained is False
    joined = " ".join(s.text.lower() for s in ans.sources)
    assert "pet" in joined


def test_irrelevant_question_abstains():
    embedder, index = _build_index()
    ans = rag.answer_question(embedder, index, "What is the best recipe for chocolate pancakes?")
    assert ans.abstained is True
    assert ans.sources == []
