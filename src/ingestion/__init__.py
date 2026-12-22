"""Document ingestion modules for Citizen Rights Guide."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from src.ingestion.chunking import (
    DEFAULT_FIXED_CHUNK_SIZE,
    DEFAULT_FIXED_OVERLAP,
    DEFAULT_MAX_TOKENS,
    STRATEGY_FIXED_500_100,
    STRATEGY_SECTION_BASED,
    assert_section_isolation,
    chunk_sections_fixed_size,
    chunk_sections_section_based,
    estimate_tokens,
    measure_section_mixing,
)
from src.ingestion.extractor import (
    ExtractedDocument,
    extract_all_sources,
    extract_source,
)
from src.ingestion.manifest import (
    DEFAULT_MANIFEST_FILENAME,
    VALID_CATEGORIES,
    VALID_DOCUMENT_TYPES,
    VALID_SOURCE_FORMATS,
    SourceEntry,
    load_sources_manifest,
)
from src.ingestion.pdf_extractor import (
    PageText,
    assert_no_devanagari,
    clean_page_text,
    extract_pdf_pages,
)
from src.ingestion.section_parser import (
    make_section_id,
    normalize_section_key,
    parse_act_pages,
    parse_rules_pages,
    strip_amendment_markers,
)

if TYPE_CHECKING:
    from src.ingestion.ingest import (
        INDEX_DOCUMENTS_ID,
        INDEX_SECTIONS_DOCUMENT_ID,
        INDEX_SECTIONS_ID,
        IngestionSummary,
        ensure_ingestion_indexes,
        run_ingestion,
        upsert_extracted_document,
    )

_LAZY_INGEST_EXPORTS: frozenset[str] = frozenset(
    {
        "INDEX_DOCUMENTS_ID",
        "INDEX_SECTIONS_DOCUMENT_ID",
        "INDEX_SECTIONS_ID",
        "IngestionSummary",
        "ensure_ingestion_indexes",
        "run_ingestion",
        "upsert_extracted_document",
    }
)

__all__ = [
    "DEFAULT_FIXED_CHUNK_SIZE",
    "DEFAULT_FIXED_OVERLAP",
    "DEFAULT_MANIFEST_FILENAME",
    "DEFAULT_MAX_TOKENS",
    "INDEX_DOCUMENTS_ID",
    "INDEX_SECTIONS_DOCUMENT_ID",
    "INDEX_SECTIONS_ID",
    "STRATEGY_FIXED_500_100",
    "STRATEGY_SECTION_BASED",
    "VALID_CATEGORIES",
    "VALID_DOCUMENT_TYPES",
    "VALID_SOURCE_FORMATS",
    "ExtractedDocument",
    "IngestionSummary",
    "PageText",
    "SourceEntry",
    "assert_no_devanagari",
    "assert_section_isolation",
    "chunk_sections_fixed_size",
    "chunk_sections_section_based",
    "clean_page_text",
    "ensure_ingestion_indexes",
    "estimate_tokens",
    "extract_all_sources",
    "extract_pdf_pages",
    "extract_source",
    "load_sources_manifest",
    "make_section_id",
    "measure_section_mixing",
    "normalize_section_key",
    "parse_act_pages",
    "parse_rules_pages",
    "run_ingestion",
    "strip_amendment_markers",
    "upsert_extracted_document",
]


def __getattr__(name: str) -> Any:
    """Lazily expose `ingest` helpers to avoid RuntimeWarning on `python -m src.ingestion.ingest`."""
    if name in _LAZY_INGEST_EXPORTS:
        module = import_module("src.ingestion.ingest")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazily exported public symbols in `dir(src.ingestion)`."""
    return sorted(set(globals()) | set(__all__))
