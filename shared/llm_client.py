"""Gemini LLM client wrapper with exponential backoff retry handling."""

from __future__ import annotations

import os
import random
import time
from typing import Type, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_ATTEMPTS = 4
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
RETRYABLE_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "RATE_LIMIT", "RATELIMIT")


def _get_api_key() -> str:
    """Resolve the Gemini API key from environment variables."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Set it in your .env file or environment."
        )
    return api_key


def _is_retryable_error(exc: Exception) -> bool:
    """Return True if the exception represents a transient 503/rate-limit error."""
    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        if code in RETRYABLE_STATUS_CODES:
            return True
    msg = str(exc).upper()
    return any(marker in msg for marker in RETRYABLE_MARKERS)


class LLMClient:
    """Wrapper around google-genai Client with exponential backoff retries."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = 1.0,
    ) -> None:
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.api_key = api_key or _get_api_key()
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self._client = genai.Client(api_key=self.api_key)

    def _call_with_retry(self, contents: str, config: types.GenerateContentConfig):
        """Invoke generate_content with exponential backoff up to max_attempts."""
        last_exc: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:  # noqa: BLE001 - inspect transient API/network failures
                last_exc = exc
                if attempt >= self.max_attempts or not _is_retryable_error(exc):
                    raise
                delay = self.base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.4)
                time.sleep(delay)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LLM invocation failed without an exception.")

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        """Generate plain text from a prompt."""
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        response = self._call_with_retry(contents=prompt, config=config)
        return (response.text or "").strip()

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> T:
        """Generate a validated Pydantic model instance from a prompt."""
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        )
        response = self._call_with_retry(contents=prompt, config=config)
        if getattr(response, "parsed", None) is not None and isinstance(
            response.parsed, response_schema
        ):
            return response.parsed
        raw_text = (response.text or "").strip()
        return response_schema.model_validate_json(raw_text)


def get_llm_client(model: str | None = None) -> LLMClient:
    """Factory returning a configured LLMClient instance."""
    return LLMClient(model=model)
