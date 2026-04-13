from __future__ import annotations

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions

from app.config import settings

COLLECTION_NAME = "policies"


class ChromaVectorStore:
    def __init__(
        self,
        chroma_dir: str | None = None,
        embedding_model: str | None = None,
        embedding_fn=None,
    ):
        self._chroma_dir = str(chroma_dir or settings.CHROMA_DIR)
        self._embedding_model = embedding_model or settings.EMBEDDING_MODEL
        self._client = chromadb.PersistentClient(path=self._chroma_dir)
        self._embedding_fn = (
            embedding_fn
            or embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self._embedding_model
            )
        )
        self._collection: Collection | None = None

    @property
    def collection(self) -> Collection:
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=self._embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        if not ids:
            return
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def delete(self, where: dict) -> None:
        self.collection.delete(where=where)

    def query(
        self,
        query_text: str,
        n_results: int,
        where: dict | None = None,
    ) -> list[dict]:
        result = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where or None,
        )
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        hits = [
            {
                "text": doc,
                "metadata": meta or {},
                "distance": dist,
                "score": 1 - dist,
            }
            for doc, meta, dist in zip(docs, metas, dists)
        ]
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits
