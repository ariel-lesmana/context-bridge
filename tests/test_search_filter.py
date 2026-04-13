from app.config import settings
from app.retrieval.search import PolicySearcher


def test_public_clearance_cannot_see_executive_content(seeded_store):
    searcher = PolicySearcher(seeded_store)
    result = searcher.search("executive compensation IDR", "public")

    for chunk in result.chunks:
        assert chunk["metadata"]["security_level"] == "public", (
            f"clearance leak: {chunk['metadata']}"
        )
        text = chunk["text"]
        assert "IDR" not in text, f"IDR leaked into public chunk: {text!r}"
        assert "2.5B" not in text, f"2.5B leaked into public chunk: {text!r}"


def test_executive_clearance_can_see_executive_content(seeded_store):
    searcher = PolicySearcher(seeded_store)
    result = searcher.search("executive compensation IDR", "executive")

    assert result.chunks, "expected executive chunks for executive query"
    assert any(
        chunk["metadata"]["security_level"] == "executive"
        for chunk in result.chunks
    )


def test_manager_clearance_isolation(seeded_store):
    searcher = PolicySearcher(seeded_store)
    result = searcher.search("quarterly performance reviews", "manager")

    assert result.chunks, "expected manager chunks for manager query"
    for chunk in result.chunks:
        assert chunk["metadata"]["security_level"] == "manager", (
            f"clearance leak: {chunk['metadata']}"
        )


def test_below_threshold_returns_not_grounded(seeded_store, monkeypatch):
    monkeypatch.setattr(settings, "SIMILARITY_THRESHOLD", 0.99)

    searcher = PolicySearcher(seeded_store)
    result = searcher.search("leave benefits", "public")

    assert result.grounded is False


def test_no_matching_clearance_returns_empty(seeded_store):
    searcher = PolicySearcher(seeded_store)
    result = searcher.search("executive compensation IDR equity", "public")

    assert result.grounded is False
    for chunk in result.chunks:
        assert chunk["metadata"]["security_level"] == "public"
        assert "IDR" not in chunk["text"]
