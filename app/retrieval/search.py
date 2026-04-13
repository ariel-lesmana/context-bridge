from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from app.config import settings


class VectorStoreQuery(Protocol):
    def query(
        self,
        query_text: str,
        n_results: int,
        where: dict | None = None,
    ) -> list[dict]: ...


class SearchResult(BaseModel):
    chunks: list[dict] = Field(default_factory=list)
    top_score: float = 0.0
    grounded: bool = False


class PolicySearcher:
    def __init__(self, vector_store: VectorStoreQuery):
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        user_clearance: str,
        n_results: int = 5,
    ) -> SearchResult:
        chunks = self.vector_store.query(
            query_text=query,
            n_results=n_results,
            where={"security_level": user_clearance},
        )

        if not chunks:
            return SearchResult(chunks=[], top_score=0.0, grounded=False)

        top_score = chunks[0]["score"]
        grounded = top_score >= settings.SIMILARITY_THRESHOLD
        return SearchResult(chunks=chunks, top_score=top_score, grounded=grounded)
