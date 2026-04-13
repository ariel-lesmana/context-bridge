from dataclasses import dataclass


@dataclass
class RecursiveChunker:
    chunk_size: int = 500
    chunk_overlap: int = 80
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def chunk(self, text: str) -> list[dict]:
        pieces = self._split(text, list(self.separators))
        merged = self._merge(pieces)
        return [
            {"text": chunk, "chunk_index": i}
            for i, chunk in enumerate(merged)
        ]

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text else []

        separator = separators[0]
        remaining = separators[1:]

        if separator == "":
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        parts = text.split(separator)
        out: list[str] = []
        for i, part in enumerate(parts):
            piece = part + separator if i < len(parts) - 1 else part
            if not piece:
                continue
            if len(piece) <= self.chunk_size:
                out.append(piece)
            elif remaining:
                out.extend(self._split(piece, remaining))
            else:
                out.append(piece)
        return out

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        buf = ""
        for piece in pieces:
            if not buf:
                buf = piece
                continue
            if len(buf) + len(piece) <= self.chunk_size:
                buf += piece
            else:
                chunks.append(buf)
                buf = self._carry_overlap(buf) + piece
        if buf:
            chunks.append(buf)
        return chunks

    def _carry_overlap(self, prev: str) -> str:
        if self.chunk_overlap <= 0 or len(prev) <= self.chunk_overlap:
            return prev if self.chunk_overlap > 0 else ""
        return prev[-self.chunk_overlap :]
