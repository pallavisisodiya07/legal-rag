from app.chunking import chunk_text, split_paragraphs


def test_splits_into_multiple_nonempty_chunks():
    text = "\n\n".join(f"Section {i}. " + ("clause text " * 50) for i in range(1, 8))
    chunks = chunk_text(text, chunk_size=400, overlap=80)
    assert len(chunks) >= 2
    assert all(c.strip() for c in chunks)


def test_respects_rough_size_limit():
    text = "\n\n".join(f"Paragraph {i} " + ("word " * 40) for i in range(1, 10))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    # allow a margin for overlap / packing, but no chunk should be wildly oversized
    assert all(len(c) <= 300 * 1.6 for c in chunks)


def test_handles_single_giant_paragraph():
    text = "word " * 1000
    chunks = chunk_text(text, chunk_size=400, overlap=50)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks)


def test_paragraph_split_drops_blanks():
    assert split_paragraphs("a\n\n\n\nb\n\n   \n\nc") == ["a", "b", "c"]
