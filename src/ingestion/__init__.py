"""Document ingestion modules for Citizen Rights Guide."""

from __future__ import annotations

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
    clean_page_text,
    extract_pdf_pages,
)
from src.ingestion.section_parser import (
    make_section_id,
    normalize_section_key,
    parse_act_pages,
    parse_guidance_blocks,
    strip_amendment_markers,
)
from src.ingestion.web_extractor import (
    DEFAULT_USER_AGENT,
    WebSectionBlock,
    extract_html_blocks,
    extract_webpage_blocks,
    fetch_webpage_html,
)

__all__ = [
    "DEFAULT_MANIFEST_FILENAME",
    "DEFAULT_USER_AGENT",
    "VALID_CATEGORIES",
    "VALID_DOCUMENT_TYPES",
    "VALID_SOURCE_FORMATS",
    "ExtractedDocument",
    "PageText",
    "SourceEntry",
    "WebSectionBlock",
    "clean_page_text",
    "extract_all_sources",
    "extract_html_blocks",
    "extract_pdf_pages",
    "extract_source",
    "extract_webpage_blocks",
    "fetch_webpage_html",
    "load_sources_manifest",
    "make_section_id",
    "normalize_section_key",
    "parse_act_pages",
    "parse_guidance_blocks",
    "strip_amendment_markers",
]
