from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from app.config import settings
from app.ingestion.chunker import RecursiveChunker
from app.ingestion.watcher import FileTracker

DEFAULT_SECURITY_LEVEL = "public"
MANIFEST_FILENAME = ".manifest.json"


class VectorStore(Protocol):
    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict],
    ) -> None: ...

    def delete(self, where: dict) -> None: ...


def parse_security_level(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    if "__" in stem:
        name, _, level = stem.rpartition("__")
        if name and level:
            return name, level
    return stem, DEFAULT_SECURITY_LEVEL


class Indexer:
    def __init__(
        self,
        vector_store: VectorStore,
        tracker: FileTracker | None = None,
        chunker: RecursiveChunker | None = None,
    ):
        self.vector_store = vector_store
        self.tracker = tracker or FileTracker(
            Path(settings.CHROMA_DIR) / MANIFEST_FILENAME
        )
        self.chunker = chunker or RecursiveChunker()

    def sync(self, policies_dir: Path) -> dict:
        scan = self.tracker.scan(policies_dir)

        for filename in scan["new"] + scan["modified"]:
            self._index_file(policies_dir, filename)

        for filename in scan["deleted"]:
            self.vector_store.delete(where={"source_file": filename})

        self.tracker.commit(scan)
        return {
            "new": scan["new"],
            "modified": scan["modified"],
            "unchanged": scan["unchanged"],
            "deleted": scan["deleted"],
        }

    def _index_file(self, policies_dir: Path, filename: str) -> None:
        path = policies_dir / filename
        text = path.read_text(encoding="utf-8")
        stem, security_level = parse_security_level(filename)

        self.vector_store.delete(where={"source_file": filename})

        chunks = self.chunker.chunk(text)
        if not chunks:
            return

        indexed_at = datetime.now(timezone.utc).isoformat()
        ids = [f"{stem}::{c['chunk_index']}" for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source_file": filename,
                "security_level": security_level,
                "chunk_index": c["chunk_index"],
                "indexed_at": indexed_at,
            }
            for c in chunks
        ]
        self.vector_store.upsert(ids=ids, documents=documents, metadatas=metadatas)
