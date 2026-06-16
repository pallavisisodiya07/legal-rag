"""Split a document into retrieval chunks.

Legal documents are structured into sections and clauses, so we prefer to break
on blank lines (paragraph/section boundaries) and then pack paragraphs up to a
target size with a little overlap, rather than cutting at arbitrary characters.
"""
import re
from typing import List


def split_paragraphs(text: str) -> List[str]:
    parts = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    paragraphs = split_paragraphs(text)
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + 1 + len(para) <= chunk_size:
            current = current + "\n" + para
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap and len(current) > overlap else ""
            current = (tail + "\n" + para).strip() if tail else para

    if current.strip():
        chunks.append(current.strip())

    # Hard-split any chunk that is still much larger than the target (e.g. one
    # enormous paragraph), so no single chunk dominates retrieval.
    out: List[str] = []
    step = max(1, chunk_size - overlap)
    for c in chunks:
        if len(c) <= chunk_size * 1.5:
            out.append(c)
        else:
            for i in range(0, len(c), step):
                out.append(c[i:i + chunk_size])

    return [c.strip() for c in out if c.strip()]
