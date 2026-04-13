from __future__ import annotations

import tiktoken

CHUNK_SEPARATOR = "\n\n---\n\n"


class ContextBuilder:
    def __init__(self, max_tokens: int = 1000, model: str = "cl100k_base"):
        self.max_tokens = max_tokens
        self._encoding = tiktoken.get_encoding(model)

    def count_tokens(self, text: str) -> int:
        return len(self._encoding.encode(text))

    def build(self, chunks: list[dict]) -> str:
        if not chunks:
            return ""

        formatted = [self._format(c) for c in chunks]
        sep_tokens = self.count_tokens(CHUNK_SEPARATOR)

        selected: list[str] = []
        used = 0

        for i, piece in enumerate(formatted):
            piece_tokens = self.count_tokens(piece)
            cost = piece_tokens if not selected else piece_tokens + sep_tokens

            if used + cost <= self.max_tokens:
                selected.append(piece)
                used += cost
                continue

            if i == 0:
                selected.append(self._truncate(piece, self.max_tokens))
            break

        return CHUNK_SEPARATOR.join(selected)

    @staticmethod
    def _format(chunk: dict) -> str:
        source = chunk.get("metadata", {}).get("source_file", "unknown")
        return f"[{source}] {chunk['text']}"

    def _truncate(self, text: str, budget: int) -> str:
        tokens = self._encoding.encode(text)
        if len(tokens) <= budget:
            return text
        return self._encoding.decode(tokens[:budget])
