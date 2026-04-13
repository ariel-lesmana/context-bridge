from __future__ import annotations

import asyncio


class TranscriptionError(Exception):
    """Raised when the mock transcription service cannot produce a transcript."""


CANNED_TRANSCRIPTS: dict[str, str] = {
    "sample_001": "how many days of leave do interns get",
    "sample_manager": "what do managers do for quarterly performance reviews",
    "sample_exec": "what is the executive compensation structure",
}

BAD_AUDIO_IDS: frozenset[str] = frozenset({"bad_audio"})
TIMEOUT_AUDIO_ID: str = "timeout_case"
_TIMEOUT_SLEEP_SECONDS: float = 5.0


class MockTranscriptionService:
    """Deterministic stand-in for a real STT provider, driven by audio_id."""

    async def transcribe(self, audio_id: str) -> str:
        if audio_id == TIMEOUT_AUDIO_ID:
            await asyncio.sleep(_TIMEOUT_SLEEP_SECONDS)
            return "late response that should have been cancelled"
        if audio_id in BAD_AUDIO_IDS:
            raise TranscriptionError(f"bad audio payload: {audio_id}")
        if audio_id not in CANNED_TRANSCRIPTS:
            raise TranscriptionError(f"unknown audio_id: {audio_id}")
        return CANNED_TRANSCRIPTS[audio_id]
