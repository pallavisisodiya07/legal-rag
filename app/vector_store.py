"""In-memory store of uploaded documents and their embeddings.

For the MVP this lives in process memory, which is enough to build and demo the
full pipeline. The README describes swapping this for a persistent vector
database (Qdrant or Postgres + pgvector) as the natural production upgrade.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional
import uuid

from .embeddings import EmbeddedDoc


@dataclass
class Chunk:
    index: int
    text: str


@dataclass
class DocumentIndex:
    doc_id: str
    filename: str
    chunks: List[Chunk]
    embedded: EmbeddedDoc


class DocumentStore:
    def __init__(self) -> None:
        self._docs: Dict[str, DocumentIndex] = {}

    def add(self, filename: str, chunks: List[Chunk], embedded: EmbeddedDoc) -> DocumentIndex:
        doc_id = uuid.uuid4().hex[:12]
        index = DocumentIndex(doc_id=doc_id, filename=filename, chunks=chunks, embedded=embedded)
        self._docs[doc_id] = index
        return index

    def get(self, doc_id: str) -> Optional[DocumentIndex]:
        return self._docs.get(doc_id)
