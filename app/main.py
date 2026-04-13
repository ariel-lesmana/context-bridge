from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Literal

import anthropic
import groq
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.ingestion.indexer import Indexer
from app.llm.client import LLMProvider, get_llm_client
from app.llm.context import ContextBuilder
from app.retrieval.search import PolicySearcher
from app.retrieval.vector_store import ChromaVectorStore
from app.stt.mock_service import MockTranscriptionService, TranscriptionError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

Clearance = Literal["public", "employee", "manager", "executive"]

NOT_FOUND_MESSAGE = "Data not found in authorized policy documents."


class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    user_clearance: Clearance


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    sources: list[str]
    top_score: float | None = None


class TranscribeRequest(BaseModel):
    audio_id: str


class AskAudioRequest(BaseModel):
    audio_id: str
    user_clearance: Clearance


class Services:
    vector_store: ChromaVectorStore
    searcher: PolicySearcher
    context_builder: ContextBuilder
    llm: LLMProvider
    indexer: Indexer
    stt: MockTranscriptionService


services = Services()


@asynccontextmanager
async def lifespan(app: FastAPI):
    services.vector_store = ChromaVectorStore()
    services.searcher = PolicySearcher(services.vector_store)
    services.context_builder = ContextBuilder()
    services.llm = get_llm_client()
    services.indexer = Indexer(vector_store=services.vector_store)
    services.stt = MockTranscriptionService()
    logger.info("LLM provider: %s (model=%s)", settings.LLM_PROVIDER, settings.LLM_MODEL)

    logger.info("Running startup ingestion sync on %s", settings.POLICIES_DIR)
    result = services.indexer.sync(settings.POLICIES_DIR)
    logger.info(
        "Ingestion complete: new=%d modified=%d unchanged=%d deleted=%d",
        len(result["new"]),
        len(result["modified"]),
        len(result["unchanged"]),
        len(result["deleted"]),
    )
    yield


app = FastAPI(title="Context Bridge", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    tracker = services.indexer.tracker
    return {"status": "ok", "indexed_files": len(tracker._manifest)}


def _run_rag(query: str, user_clearance: str) -> AskResponse:
    result = services.searcher.search(query, user_clearance)

    if not result.grounded:
        return AskResponse(
            answer=NOT_FOUND_MESSAGE,
            grounded=False,
            sources=[],
            top_score=result.top_score,
        )

    context = services.context_builder.build(result.chunks)

    try:
        answer = services.llm.generate(query, context)
    except (anthropic.AnthropicError, groq.GroqError):
        logger.exception("LLM call failed after retries")
        raise HTTPException(status_code=503, detail="LLM service unavailable")
    except Exception:
        logger.exception("Unexpected error during generation")
        raise HTTPException(status_code=500, detail="Internal error")

    sources: list[str] = []
    for chunk in result.chunks:
        src = chunk.get("metadata", {}).get("source_file")
        if src and src not in sources:
            sources.append(src)

    return AskResponse(
        answer=answer,
        grounded=True,
        sources=sources,
        top_score=result.top_score,
    )


async def _transcribe_with_budget(audio_id: str) -> str:
    try:
        return await asyncio.wait_for(
            services.stt.transcribe(audio_id),
            timeout=settings.STT_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Transcription timed out")
    except TranscriptionError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    return _run_rag(req.query, req.user_clearance)


@app.post("/transcribe")
async def transcribe(req: TranscribeRequest) -> dict:
    transcript = await _transcribe_with_budget(req.audio_id)
    return {"transcript": transcript, "status": "ok"}


@app.post("/ask_audio", response_model=AskResponse)
async def ask_audio(req: AskAudioRequest) -> AskResponse:
    transcript = await _transcribe_with_budget(req.audio_id)
    return _run_rag(transcript, req.user_clearance)
