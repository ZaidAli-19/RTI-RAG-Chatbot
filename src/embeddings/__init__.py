"""Voyage AI embedding generation and chunk persistence modules."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from src.embeddings.voyage_client import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_VOYAGE_MODEL,
    VALID_INPUT_TYPES,
    VoyageEmbeddingClient,
    VoyageEmbeddingError,
)

if TYPE_CHECKING:
    from src.embeddings.embed_chunks import (
        INDEX_CHUNKS_DOCUMENT_ID,
        INDEX_CHUNKS_ID,
        INDEX_CHUNKS_LANGUAGE,
        INDEX_CHUNKS_SECTION_ID,
        INDEX_CHUNKS_STRATEGY,
        EmbeddingRunSummary,
        embed_and_store_chunks,
        ensure_chunk_indexes,
        persist_section_based_chunks,
    )

_LAZY_EMBED_CHUNKS_EXPORTS: frozenset[str] = frozenset(
    {
        "INDEX_CHUNKS_DOCUMENT_ID",
        "INDEX_CHUNKS_ID",
        "INDEX_CHUNKS_LANGUAGE",
        "INDEX_CHUNKS_SECTION_ID",
        "INDEX_CHUNKS_STRATEGY",
        "EmbeddingRunSummary",
        "embed_and_store_chunks",
        "ensure_chunk_indexes",
        "persist_section_based_chunks",
    }
)

__all__ = [
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_VOYAGE_MODEL",
    "INDEX_CHUNKS_DOCUMENT_ID",
    "INDEX_CHUNKS_ID",
    "INDEX_CHUNKS_LANGUAGE",
    "INDEX_CHUNKS_SECTION_ID",
    "INDEX_CHUNKS_STRATEGY",
    "VALID_INPUT_TYPES",
    "EmbeddingRunSummary",
    "VoyageEmbeddingClient",
    "VoyageEmbeddingError",
    "embed_and_store_chunks",
    "ensure_chunk_indexes",
    "persist_section_based_chunks",
]


def __getattr__(name: str) -> Any:
    """Lazily expose `embed_chunks` helpers to avoid RuntimeWarning on `python -m`."""
    if name in _LAZY_EMBED_CHUNKS_EXPORTS:
        module = import_module("src.embeddings.embed_chunks")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazily exported public symbols in `dir(src.embeddings)`."""
    return sorted(set(globals()) | set(__all__))
