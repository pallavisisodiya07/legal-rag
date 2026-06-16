"""Optional embedding back-ends that need extra packages or API keys.

Imported only when EMBEDDING_PROVIDER selects them, so the default offline path
never requires `sentence-transformers` or network access.
"""
from __future__ import annotations
from typing import Any, List

import numpy as np

from .embeddings import Embedder, EmbeddedDoc


class SentenceTransformerEmbedder(Embedder):
    """Local neural embeddings. Requires `pip install sentence-transformers`
    and downloads the model on first use."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def prepare(self, chunks: List[str]) -> EmbeddedDoc:
        emb = self.model.encode(chunks, normalize_embeddings=True)
        return EmbeddedDoc(matrix=np.asarray(emb), handle=None)

    def embed_query(self, query: str, handle: Any):
        return np.asarray(self.model.encode([query], normalize_embeddings=True))


class OpenAIEmbedder(Embedder):
    """Embeddings via the OpenAI API. Requires OPENAI_API_KEY."""

    def __init__(self, model_name: str):
        self.model_name = model_name or "text-embedding-3-small"

    def _embed(self, texts: List[str]) -> np.ndarray:
        import httpx
        from .config import settings
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={"model": self.model_name, "input": texts},
            timeout=60,
        )
        resp.raise_for_status()
        rows = resp.json()["data"]
        return np.asarray([r["embedding"] for r in rows])

    def prepare(self, chunks: List[str]) -> EmbeddedDoc:
        return EmbeddedDoc(matrix=self._embed(chunks), handle=None)

    def embed_query(self, query: str, handle: Any):
        return self._embed([query])
