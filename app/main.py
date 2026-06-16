"""FastAPI entry point.

Endpoints:
  GET  /health  - liveness + which providers are active
  POST /upload  - upload a .txt or .pdf document; returns a doc_id
  POST /query   - ask a question about an uploaded document
  GET  /        - minimal web UI
"""
from __future__ import annotations
import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import llm, rag
from .chunking import chunk_text
from .config import settings
from .embeddings import get_embedder
from .schemas import (QueryRequest, QueryResponse, SourceModel, UploadResponse)
from .vector_store import Chunk, DocumentStore

app = FastAPI(title="Legal Document Intelligence System", version="0.1.0")
store = DocumentStore()
embedder = get_embedder()

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _extract_text(filename: str, raw: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return raw.decode("utf-8", errors="ignore")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
    }


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    raw = await file.read()
    filename = file.filename or "document.txt"
    text = _extract_text(filename, raw)
    if not text.strip():
        raise HTTPException(400, "Could not extract any text from the file.")

    pieces = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not pieces:
        raise HTTPException(400, "Document produced no chunks.")

    chunks = [Chunk(index=i, text=t) for i, t in enumerate(pieces)]
    embedded = embedder.prepare([c.text for c in chunks])
    index = store.add(filename, chunks, embedded)
    return UploadResponse(doc_id=index.doc_id, filename=index.filename, num_chunks=len(chunks))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    index = store.get(req.doc_id)
    if index is None:
        raise HTTPException(404, "Unknown doc_id. Upload the document first.")

    result = rag.answer_question(embedder, index, req.question)
    return QueryResponse(
        answer=result.answer,
        abstained=result.abstained,
        sources=[SourceModel(index=s.index, text=s.text, score=round(s.score, 4))
                 for s in result.sources],
        disclaimer=llm.DISCLAIMER,
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return index_file.read_text(encoding="utf-8")
    return "<h1>Legal Document Intelligence System</h1><p>Frontend not found.</p>"


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
