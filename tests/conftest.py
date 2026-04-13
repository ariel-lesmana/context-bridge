from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient

from app import main
from app.config import settings
from app.ingestion.indexer import Indexer
from app.llm.context import ContextBuilder
from app.retrieval.search import PolicySearcher
from app.retrieval.vector_store import ChromaVectorStore
from app.stt.mock_service import MockTranscriptionService


class FakeEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic bag-of-words embedding over a fixed vocab.

    Keeps tests fast (no sentence-transformers load) while still exercising
    Chroma's filter logic and cosine similarity math end-to-end.
    """

    VOCAB = (
        "employees",
        "breaks",
        "picnic",
        "interns",
        "leave",
        "days",
        "managers",
        "quarterly",
        "performance",
        "reviews",
        "executive",
        "compensation",
        "idr",
        "equity",
    )

    def __call__(self, input: Documents) -> Embeddings:
        out: Embeddings = []
        for text in input:
            low = text.lower()
            vec = [float(low.count(w)) for w in self.VOCAB] + [0.0]
            if sum(vec) == 0:
                vec[-1] = 1.0
            norm = sum(v * v for v in vec) ** 0.5
            vec = [v / norm for v in vec]
            out.append(vec)
        return out

    def name(self) -> str:
        return "fake-bow"


class FakeLLMProvider:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def generate(self, query: str, context: str) -> str:
        self.calls.append((query, context))
        return f"CANNED: {query}"


SEED_DOCS: dict[str, str] = {
    "public_handbook__public.md": (
        "All employees may take 2 breaks per day. "
        "Annual company picnic in June."
    ),
    "intern_leave__public.md": (
        "Interns receive 5 days of paid leave per 6 month contract."
    ),
    "manager_review__manager.md": (
        "Managers conduct quarterly performance reviews using the standard rubric."
    ),
    "exec_comp__executive.md": (
        "Executive base compensation ranges from 800M to 2.5B IDR "
        "annually plus equity."
    ),
}


@pytest.fixture
def tmp_chroma_dir(tmp_path: Path, monkeypatch) -> Path:
    d = tmp_path / "chroma"
    d.mkdir()
    monkeypatch.setattr(settings, "CHROMA_DIR", d)
    return d


@pytest.fixture
def policies_dir(tmp_path: Path) -> Path:
    d = tmp_path / "policies"
    d.mkdir()
    for name, content in SEED_DOCS.items():
        (d / name).write_text(content)
    return d


@pytest.fixture
def seeded_store(tmp_chroma_dir: Path, policies_dir: Path) -> ChromaVectorStore:
    store = ChromaVectorStore(
        chroma_dir=str(tmp_chroma_dir),
        embedding_fn=FakeEmbeddingFunction(),
    )
    Indexer(vector_store=store).sync(policies_dir)
    return store


@pytest.fixture
def fake_llm_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def client(seeded_store: ChromaVectorStore, fake_llm_provider: FakeLLMProvider):
    main.services.vector_store = seeded_store
    main.services.searcher = PolicySearcher(seeded_store)
    main.services.context_builder = ContextBuilder()
    main.services.llm = fake_llm_provider
    main.services.indexer = Indexer(vector_store=seeded_store)
    main.services.stt = MockTranscriptionService()

    @asynccontextmanager
    async def noop_lifespan(app):
        yield

    original_lifespan = main.app.router.lifespan_context
    main.app.router.lifespan_context = noop_lifespan
    try:
        with TestClient(main.app) as tc:
            yield tc
    finally:
        main.app.router.lifespan_context = original_lifespan
