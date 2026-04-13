import hashlib
import json
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".txt"}


class FileTracker:
    def __init__(self, manifest_path: Path):
        self.manifest_path = manifest_path
        self._manifest: dict[str, str] = self._load()

    def _load(self) -> dict[str, str]:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    @staticmethod
    def _hash(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
        return h.hexdigest()

    def scan(self, directory: Path) -> dict:
        current: dict[str, str] = {}
        if directory.exists():
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                    rel = path.relative_to(directory).as_posix()
                    current[rel] = self._hash(path)

        new, modified, unchanged = [], [], []
        for name, digest in current.items():
            if name not in self._manifest:
                new.append(name)
            elif self._manifest[name] != digest:
                modified.append(name)
            else:
                unchanged.append(name)
        deleted = [name for name in self._manifest if name not in current]

        return {
            "new": new,
            "modified": modified,
            "unchanged": unchanged,
            "deleted": deleted,
            "hashes": current,
        }

    def commit(self, updates: dict) -> None:
        hashes = updates.get("hashes")
        if hashes is None:
            raise ValueError("updates must include 'hashes' from scan()")
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(hashes, indent=2, sort_keys=True), encoding="utf-8"
        )
        self._manifest = dict(hashes)
