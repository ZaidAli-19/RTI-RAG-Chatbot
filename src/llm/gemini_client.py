"""Thin Google Gemini client wrapper using the official `google-genai` SDK."""

from __future__ import annotations

import math
import os
import time
from typing import Any, Callable, Iterator, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.config import get_required_env

DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS: float = 30.0
DEFAULT_TEMPERATURE: float = 0.1

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class GeminiGenerationError(RuntimeError):
    """Raised when Google Gemini content generation fails or returns empty text."""


def resolve_gemini_model(model: Optional[str] = None) -> str:
    """Resolve the Gemini model from explicit arg, `GEMINI_MODEL`, or default."""
    if model is not None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("'model' must be a non-empty string.")
        return model.strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or DEFAULT_GEMINI_MODEL


def _get_status_code(exc: Exception) -> Optional[int]:
    """Extract an HTTP status code from SDK or mock exception objects."""
    for attr in ("code", "status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True for HTTP 429 / quota / rate-limit errors."""
    if _get_status_code(exc) == 429:
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in ("429", "rate limit", "too many requests", "resource_exhausted")
    )


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for transient rate limits, network failures, or 5xx errors."""
    if _is_rate_limit_error(exc):
        return True
    status_code = _get_status_code(exc)
    if status_code is not None:
        return status_code in _RETRYABLE_STATUS_CODES
    server_err_cls = getattr(genai_errors, "ServerError", None)
    if server_err_cls is not None and isinstance(exc, server_err_cls):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "temporarily unavailable",
            "service unavailable",
            "deadline exceeded",
            "timed out",
            "timeout",
            "connection reset",
        )
    )


def _extract_response_text(response: Any) -> str:
    """Extract non-empty text from a Gemini `GenerateContentResponse`."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    raise GeminiGenerationError(
        "Google Gemini returned an empty response with no generated text."
    )


class GeminiClient:
    """Wrapper around `google.genai.Client` with bounded retry/backoff."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        initial_backoff_seconds: float = 1.0,
        rate_limit_backoff_seconds: float = 5.0,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        client: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise ValueError("'max_retries' must be an integer >= 0.")
        if (
            isinstance(initial_backoff_seconds, bool)
            or not isinstance(initial_backoff_seconds, (int, float))
            or not math.isfinite(initial_backoff_seconds)
            or initial_backoff_seconds < 0
        ):
            raise ValueError("'initial_backoff_seconds' must be a finite number >= 0.")
        if (
            isinstance(rate_limit_backoff_seconds, bool)
            or not isinstance(rate_limit_backoff_seconds, (int, float))
            or not math.isfinite(rate_limit_backoff_seconds)
            or rate_limit_backoff_seconds < 0
        ):
            raise ValueError(
                "'rate_limit_backoff_seconds' must be a finite number >= 0."
            )
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("'timeout_seconds' must be a finite number > 0.")

        self.model = resolve_gemini_model(model)
        self.max_retries = max_retries
        self.initial_backoff_seconds = float(initial_backoff_seconds)
        self.rate_limit_backoff_seconds = float(rate_limit_backoff_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self._sleep = sleep_fn

        if client is not None:
            self._client = client
        else:
            resolved_key = api_key.strip() if isinstance(api_key, str) else ""
            if not resolved_key:
                resolved_key = get_required_env("GEMINI_API_KEY")
            http_options = types.HttpOptions(
                timeout=max(1, int(self.timeout_seconds * 1000)),
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=resolved_key, http_options=http_options)

    def _build_generation_config(
        self,
        system_instruction: str,
        user_prompt: str,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_output_tokens: Optional[int] = None,
    ) -> types.GenerateContentConfig:
        """Validate inputs and construct a Gemini `GenerateContentConfig`."""
        if not isinstance(system_instruction, str) or not system_instruction.strip():
            raise ValueError("'system_instruction' must be a non-empty string.")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("'user_prompt' must be a non-empty string.")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not (0.0 <= float(temperature) <= 2.0)
        ):
            raise ValueError("'temperature' must be a finite float between 0.0 and 2.0.")
        if max_output_tokens is not None and (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens < 1
        ):
            raise ValueError("'max_output_tokens' must be an integer >= 1.")

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": float(temperature),
        }
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens
        return types.GenerateContentConfig(**config_kwargs)

    def _wrap_gemini_error(self, exc: Exception, *, retryable: bool) -> GeminiGenerationError:
        """Convert an SDK/network exception into a secret-safe `GeminiGenerationError`."""
        status_code = _get_status_code(exc)
        status_note = f", HTTP {status_code}" if status_code is not None else ""
        if status_code in {401, 403}:
            reason = "authentication/authorization failure — check GEMINI_API_KEY"
        elif retryable:
            reason = f"exhausted {self.max_retries} retry attempt(s)"
        else:
            reason = "non-retryable error"
        return GeminiGenerationError(
            f"Google Gemini generation failed for model '{self.model}' "
            f"({reason}{status_note}): {type(exc).__name__}."
        )

    def generate(
        self,
        system_instruction: str,
        user_prompt: str,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_output_tokens: Optional[int] = None,
    ) -> str:
        """Generate text from Gemini using strict system instructions and low temperature."""
        config = self._build_generation_config(
            system_instruction,
            user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        attempt = 0
        while True:
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                break
            except Exception as exc:
                retryable = _is_retryable_error(exc)
                if not retryable or attempt >= self.max_retries:
                    raise self._wrap_gemini_error(exc, retryable=retryable) from exc

                if _is_rate_limit_error(exc):
                    delay = min(60.0, self.rate_limit_backoff_seconds * (attempt + 1))
                else:
                    delay = self.initial_backoff_seconds * (2**attempt)
                attempt += 1
                self._sleep(delay)

        return _extract_response_text(response)

    def generate_stream(
        self,
        system_instruction: str,
        user_prompt: str,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_output_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Yield text chunks using Gemini's native `generate_content_stream()`.

        Falls back to raising `GeminiGenerationError` on API failures or empty
        streams so callers can handle interrupted streams safely.
        """
        config = self._build_generation_config(
            system_instruction,
            user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        attempt = 0
        while True:
            emitted_any = False
            try:
                stream = self._client.models.generate_content_stream(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                for chunk in stream:
                    text = getattr(chunk, "text", None)
                    if isinstance(text, str) and text:
                        emitted_any = True
                        yield text
                break
            except Exception as exc:
                retryable = _is_retryable_error(exc)
                # Never retry mid-stream after chunks were already emitted.
                if emitted_any or not retryable or attempt >= self.max_retries:
                    raise self._wrap_gemini_error(exc, retryable=retryable) from exc

                if _is_rate_limit_error(exc):
                    delay = min(60.0, self.rate_limit_backoff_seconds * (attempt + 1))
                else:
                    delay = self.initial_backoff_seconds * (2**attempt)
                attempt += 1
                self._sleep(delay)

        if not emitted_any:
            raise GeminiGenerationError(
                "Google Gemini returned an empty stream with no generated text."
            )
