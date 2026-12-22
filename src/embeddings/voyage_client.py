"""Voyage AI embedding client wrapper with batching, retries, and validation.

Supports both MongoDB Atlas-hosted Model API keys (`al-...` -> auto-routed by
`voyageai` SDK to `https://ai.mongodb.com/v1`) and direct Voyage AI keys
(`pa-...` -> `https://api.voyageai.com/v1`), with an optional explicit
`base_url` override.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional, Sequence

import voyageai
from voyageai import error as voyage_error

from src.config import get_required_env

DEFAULT_VOYAGE_MODEL: str = "voyage-4"
DEFAULT_EMBEDDING_DIMENSION: int = 1024
VALID_INPUT_TYPES: frozenset[str] = frozenset({"document", "query"})

_RETRYABLE_ERROR_TYPES: tuple[type[BaseException], ...] = tuple(
    exc_cls
    for name in (
        "RateLimitError",
        "ServiceUnavailableError",
        "APIConnectionError",
        "Timeout",
        "TryAgain",
    )
    if (exc_cls := getattr(voyage_error, name, None)) is not None
)


class VoyageEmbeddingError(RuntimeError):
    """Raised when Voyage AI embedding requests or validation fail."""


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True specifically for HTTP 429 / Voyage AI RateLimitError."""
    rl_cls = getattr(voyage_error, "RateLimitError", None)
    if rl_cls is not None and isinstance(exc, rl_cls):
        return True
    if getattr(exc, "http_status", None) == 429:
        return True
    message = str(exc).lower()
    return any(marker in message for marker in ("rate limit", "too many requests", "429"))


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for transient rate-limit, timeout, or temporary server errors."""
    if _is_rate_limit_error(exc):
        return True
    if _RETRYABLE_ERROR_TYPES and isinstance(exc, _RETRYABLE_ERROR_TYPES):
        return True
    status_code = getattr(exc, "http_status", None)
    if status_code in {500, 502, 503, 504}:
        return True
    message = str(exc).lower()
    return "temporarily unavailable" in message


def _validate_vector(vector: Any, *, expected_dim: Optional[int], label: str) -> list[float]:
    """Validate one embedding vector as a non-empty list of finite floats."""
    if not isinstance(vector, list) or len(vector) == 0:
        raise VoyageEmbeddingError(
            f"Invalid embedding vector for {label}: expected non-empty list of floats."
        )
    if expected_dim is not None and len(vector) != expected_dim:
        raise VoyageEmbeddingError(
            f"Embedding dimension mismatch for {label}: expected {expected_dim}, "
            f"got {len(vector)}."
        )
    normalized: list[float] = []
    for idx, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise VoyageEmbeddingError(
                f"Invalid non-numeric value in embedding for {label} at index {idx}."
            )
        num = float(value)
        if not math.isfinite(num):
            raise VoyageEmbeddingError(
                f"Non-finite value ({num}) in embedding for {label} at index {idx}."
            )
        normalized.append(num)
    return normalized


class VoyageEmbeddingClient:
    """Batched Voyage AI embedding client with bounded exponential backoff."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = DEFAULT_VOYAGE_MODEL,
        base_url: Optional[str] = None,
        expected_dimension: Optional[int] = None,
        max_retries: int = 3,
        initial_backoff_seconds: float = 1.0,
        rate_limit_backoff_seconds: float = 20.0,
        timeout: Optional[float] = 30.0,
        client: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("'model' must be a non-empty string.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("'max_retries' must be an integer >= 0.")
        if initial_backoff_seconds < 0:
            raise ValueError("'initial_backoff_seconds' must be >= 0.")
        if rate_limit_backoff_seconds < 0:
            raise ValueError("'rate_limit_backoff_seconds' must be >= 0.")

        self.model = model.strip()
        self.max_retries = max_retries
        self.initial_backoff_seconds = float(initial_backoff_seconds)
        self.rate_limit_backoff_seconds = float(rate_limit_backoff_seconds)
        self._sleep = sleep_fn
        self._embedding_dimension: Optional[int] = expected_dimension

        if client is not None:
            self._client = client
        else:
            resolved_key = api_key.strip() if isinstance(api_key, str) else ""
            if not resolved_key:
                resolved_key = get_required_env("VOYAGE_API_KEY")
            client_kwargs: dict[str, Any] = {
                "api_key": resolved_key,
                "max_retries": 0,  # We manage bounded retries explicitly below.
                "timeout": timeout,
            }
            if base_url and base_url.strip():
                client_kwargs["base_url"] = base_url.strip()
            self._client = voyageai.Client(**client_kwargs)

    @property
    def embedding_dimension(self) -> Optional[int]:
        """Return confirmed vector dimension (or None before first verified call)."""
        return self._embedding_dimension

    def _embed_batch_with_retry(
        self,
        batch: list[str],
        *,
        input_type: str,
        batch_index: int,
    ) -> list[list[float]]:
        """Call Voyage AI `embed()` for one batch with bounded exponential backoff."""
        attempt = 0
        while True:
            try:
                response = self._client.embed(
                    batch,
                    model=self.model,
                    input_type=input_type,
                )
                break
            except Exception as exc:
                retryable = _is_retryable_error(exc)
                if not retryable or attempt >= self.max_retries:
                    reason = (
                        f"exhausted {self.max_retries} retry attempt(s)"
                        if retryable
                        else "non-retryable error"
                    )
                    raise VoyageEmbeddingError(
                        f"Voyage AI embedding request failed for model '{self.model}' "
                        f"(batch {batch_index}, {reason}): {type(exc).__name__}."
                    ) from exc

                if _is_rate_limit_error(exc):
                    # Wait long enough for free-tier 60s RPM/TPM windows to reset.
                    delay = min(65.0, self.rate_limit_backoff_seconds * (attempt + 1))
                else:
                    delay = self.initial_backoff_seconds * (2**attempt)
                attempt += 1
                self._sleep(delay)

        embeddings = getattr(response, "embeddings", None)
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            got = len(embeddings) if isinstance(embeddings, list) else type(embeddings).__name__
            raise VoyageEmbeddingError(
                f"Voyage AI response count mismatch in batch {batch_index}: "
                f"expected {len(batch)}, got {got}."
            )

        validated: list[list[float]] = []
        for idx, raw_vec in enumerate(embeddings):
            vec = _validate_vector(
                raw_vec,
                expected_dim=self._embedding_dimension,
                label=f"batch {batch_index} item {idx}",
            )
            if self._embedding_dimension is None:
                self._embedding_dimension = len(vec)
            validated.append(vec)
        return validated

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        input_type: str = "document",
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Embed a sequence of non-empty texts in deterministic batches."""
        if input_type not in VALID_INPUT_TYPES:
            allowed = ", ".join(sorted(VALID_INPUT_TYPES))
            raise ValueError(
                f"'input_type' must be one of [{allowed}], got '{input_type}'."
            )
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("'batch_size' must be an integer >= 1.")

        if not texts:
            return []

        cleaned_texts: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Input text at index {idx} must be a non-empty string."
                )
            cleaned_texts.append(text)

        all_vectors: list[list[float]] = []
        for batch_index, start in enumerate(range(0, len(cleaned_texts), batch_size)):
            batch = cleaned_texts[start : start + batch_size]
            all_vectors.extend(
                self._embed_batch_with_retry(
                    batch,
                    input_type=input_type,
                    batch_index=batch_index,
                )
            )
        return all_vectors

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Embed corpus passages using `input_type='document'`."""
        return self.embed_texts(texts, input_type="document", batch_size=batch_size)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user question using `input_type='query'`."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("'query' must be a non-empty string.")
        return self.embed_texts([query], input_type="query", batch_size=1)[0]
