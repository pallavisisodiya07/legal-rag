"""Pluggable embedding back-ends.

The default (TF-IDF) needs no model downloads or API keys, so the whole app runs
and is testable offline. Swap in neural or API embeddings by setting
EMBEDDING_PROVIDER. Retrieval is scoped to a single uploaded document, which
matches the use case ("answer questions about THIS document") and keeps the
vector space simple.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import settings


@dataclass
class EmbeddedDoc:
    matrix: Any   # [n_chunks, dim] dense ndarray or sparse matrix
    handle: Any   # state needed to embed a query in the same space


class Embedder:
    def prepare(self, chunks: List[str]) -> EmbeddedDoc:
        raise NotImplementedError

    def embed_query(self, query: str, handle: Any) -> Any:
        raise NotImplementedError

    def similarities(self, query_vec: Any, matrix: Any):
        return cosine_similarity(query_vec, matrix).ravel()


class TfidfEmbedder(Embedder):
    def prepare(self, chunks: List[str]) -> EmbeddedDoc:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(chunks)
        return EmbeddedDoc(matrix=matrix, handle=vectorizer)

    def embed_query(self, query: str, handle: Any):
        return handle.transform([query])


def get_embedder() -> Embedder:
    provider = settings.embedding_provider
    if provider == "tfidf":
        return TfidfEmbedder()
    if provider == "sentence-transformers":
        from .embedders_optional import SentenceTransformerEmbedder
        return SentenceTransformerEmbedder(settings.embedding_model)
    if provider == "openai":
        from .embedders_optional import OpenAIEmbedder
        return OpenAIEmbedder(settings.embedding_model)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider!r}")
