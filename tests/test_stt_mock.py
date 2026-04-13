import asyncio

import pytest

from app.config import settings
from app.stt.mock_service import (
    CANNED_TRANSCRIPTS,
    MockTranscriptionService,
    TranscriptionError,
)


@pytest.mark.asyncio
async def test_sample_success():
    service = MockTranscriptionService()
    transcript = await service.transcribe("sample_001")
    assert transcript == CANNED_TRANSCRIPTS["sample_001"]


@pytest.mark.asyncio
async def test_unknown_audio_id_raises():
    service = MockTranscriptionService()
    with pytest.raises(TranscriptionError):
        await service.transcribe("definitely_not_a_real_id")


@pytest.mark.asyncio
async def test_bad_audio_raises():
    service = MockTranscriptionService()
    with pytest.raises(TranscriptionError):
        await service.transcribe("bad_audio")


@pytest.mark.asyncio
async def test_timeout_case_exceeds_budget():
    service = MockTranscriptionService()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(service.transcribe("timeout_case"), timeout=0.5)


def test_transcribe_endpoint_success(client):
    response = client.post("/transcribe", json={"audio_id": "sample_001"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["transcript"] == CANNED_TRANSCRIPTS["sample_001"]


def test_transcribe_endpoint_bad_audio(client):
    response = client.post("/transcribe", json={"audio_id": "bad_audio"})
    assert response.status_code == 422


def test_transcribe_endpoint_timeout(client, monkeypatch):
    monkeypatch.setattr(settings, "STT_TIMEOUT_SECONDS", 0.2)
    response = client.post("/transcribe", json={"audio_id": "timeout_case"})
    assert response.status_code == 504


def test_ask_audio_chains_stt_to_rag(client):
    response = client.post(
        "/ask_audio",
        json={"audio_id": "sample_001", "user_clearance": "public"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert "CANNED" in body["answer"]
    assert "intern_leave__public.md" in body["sources"]
