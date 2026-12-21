"""Document ingestion modules for Citizen Rights Guide."""

from __future__ import annotations

from src.ingestion.manifest import (
    DEFAULT_MANIFEST_FILENAME,
    VALID_CATEGORIES,
    VALID_DOCUMENT_TYPES,
    VALID_SOURCE_FORMATS,
    SourceEntry,
    load_sources_manifest,
)

__all__ = [
    "DEFAULT_MANIFEST_FILENAME",
    "VALID_CATEGORIES",
    "VALID_DOCUMENT_TYPES",
    "VALID_SOURCE_FORMATS",
    "SourceEntry",
    "load_sources_manifest",
]
