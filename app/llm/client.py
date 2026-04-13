from __future__ import annotations

import logging
from typing import Protocol

import anthropic
import groq
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a policy assistant. Answer ONLY using the provided context. "
    "If the context does not contain the answer, say 'The provided policy "
    "documents do not contain this information.' Do not use outside knowledge. "
    "Cite the source_file in brackets when relevant."
)

MAX_TOKENS = 512


def _user_message(query: str, context: str) -> str:
    return f"Context:\n{context}\n\nQuestion: {query}"


class LLMProvider(Protocol):
    def generate(self, query: str, context: str) -> str: ...


ANTHROPIC_RETRYABLE = (
    anthropic.APITimeoutError,
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
)

GROQ_RETRYABLE = (
    groq.APITimeoutError,
    groq.RateLimitError,
    groq.APIConnectionError,
)


class AnthropicProvider:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int = MAX_TOKENS,
    ):
        self._client = anthropic.Anthropic(
            api_key=api_key or settings.ANTHROPIC_API_KEY
        )
        self._model = model or settings.LLM_MODEL
        self._max_tokens = max_tokens

    @retry(
        retry=retry_if_exception_type(ANTHROPIC_RETRYABLE),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, exp_base=2, max=10),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def generate(self, query: str, context: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": _user_message(query, context)}],
        )
        return response.content[0].text


class GroqProvider:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int = MAX_TOKENS,
    ):
        self._client = groq.Groq(api_key=api_key or settings.GROQ_API_KEY)
        self._model = model or settings.LLM_MODEL
        self._max_tokens = max_tokens

    @retry(
        retry=retry_if_exception_type(GROQ_RETRYABLE),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, exp_base=2, max=10),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def generate(self, query: str, context: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_message(query, context)},
            ],
        )
        return response.choices[0].message.content


def get_llm_client() -> LLMProvider:
    provider = settings.LLM_PROVIDER
    if provider == "anthropic":
        return AnthropicProvider()
    if provider == "groq":
        return GroqProvider()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")
