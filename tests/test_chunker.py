from app.ingestion.chunker import RecursiveChunker


def test_empty_string_returns_empty_list():
    assert RecursiveChunker().chunk("") == []


def test_short_text_returns_single_chunk():
    chunks = RecursiveChunker(chunk_size=500, chunk_overlap=80).chunk(
        "A short policy note."
    )
    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["text"] == "A short policy note."


def test_long_text_splits_with_overlap():
    text = "Sentence number. " * 150  # ~2550 chars
    chunks = RecursiveChunker(chunk_size=500, chunk_overlap=80).chunk(text)

    assert len(chunks) > 1
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))

    for i in range(len(chunks) - 1):
        tail = chunks[i]["text"][-40:]
        head = chunks[i + 1]["text"][:120]
        assert tail in head, f"no overlap between chunk {i} and {i + 1}"


def test_chunks_respect_size_limit():
    text = "Sentence. " * 200  # 2000 chars
    chunker = RecursiveChunker(chunk_size=500, chunk_overlap=80)
    chunks = chunker.chunk(text)

    margin = chunker.chunk_size + chunker.chunk_overlap
    for c in chunks:
        assert len(c["text"]) <= margin, (
            f"chunk {c['chunk_index']} exceeds {margin}: {len(c['text'])}"
        )
