import os
from pathlib import Path

from app.ingestion.watcher import FileTracker


def _make_docs(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir()
    return d


def test_fresh_directory_all_new(tmp_path: Path):
    docs = _make_docs(tmp_path)
    (docs / "a.md").write_text("alpha")
    (docs / "b.md").write_text("beta")

    tracker = FileTracker(tmp_path / ".manifest.json")
    scan = tracker.scan(docs)

    assert set(scan["new"]) == {"a.md", "b.md"}
    assert scan["modified"] == []
    assert scan["unchanged"] == []
    assert scan["deleted"] == []


def test_second_scan_all_unchanged(tmp_path: Path):
    docs = _make_docs(tmp_path)
    (docs / "a.md").write_text("alpha")
    (docs / "b.md").write_text("beta")

    tracker = FileTracker(tmp_path / ".manifest.json")
    tracker.commit(tracker.scan(docs))

    scan = tracker.scan(docs)
    assert set(scan["unchanged"]) == {"a.md", "b.md"}
    assert scan["new"] == []
    assert scan["modified"] == []


def test_modified_file_detected(tmp_path: Path):
    docs = _make_docs(tmp_path)
    (docs / "a.md").write_text("alpha")

    tracker = FileTracker(tmp_path / ".manifest.json")
    tracker.commit(tracker.scan(docs))

    (docs / "a.md").write_text("alpha - rewritten")
    scan = tracker.scan(docs)

    assert scan["modified"] == ["a.md"]
    assert scan["new"] == []
    assert scan["unchanged"] == []


def test_deleted_file_detected(tmp_path: Path):
    docs = _make_docs(tmp_path)
    (docs / "a.md").write_text("alpha")
    (docs / "b.md").write_text("beta")

    tracker = FileTracker(tmp_path / ".manifest.json")
    tracker.commit(tracker.scan(docs))

    (docs / "a.md").unlink()
    scan = tracker.scan(docs)

    assert scan["deleted"] == ["a.md"]
    assert scan["unchanged"] == ["b.md"]


def test_hash_is_content_based_not_mtime(tmp_path: Path):
    docs = _make_docs(tmp_path)
    path = docs / "a.md"
    path.write_text("alpha")

    tracker = FileTracker(tmp_path / ".manifest.json")
    tracker.commit(tracker.scan(docs))

    os.utime(path, (1_000_000, 1_000_000))
    scan = tracker.scan(docs)

    assert scan["unchanged"] == ["a.md"]
    assert scan["modified"] == []
