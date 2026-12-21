"""In-memory extraction orchestrator linking manifest entries to `LegalSection`s."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from src.ingestion.manifest import SourceEntry
from src.ingestion.pdf_extractor import extract_pdf_pages
from src.ingestion.section_parser import (
    make_section_id,
    parse_act_pages,
    parse_guidance_blocks,
)
from src.ingestion.web_extractor import extract_webpage_blocks
from src.models.legal_document import LegalDocument
from src.models.legal_section import LegalSection


@dataclass
class ExtractedDocument:
    """In-memory extraction bundle ready for MongoDB Atlas ingestion."""

    document: LegalDocument
    sections: list[LegalSection]
    page_count: int
    category: str
    source_format: str

    @property
    def section_count(self) -> int:
        """Return the number of extracted sections."""
        return len(self.sections)


def extract_source(
    entry: SourceEntry,
    *,
    raw_dir: Path | None = None,
    pdf_reader: Any = None,
    http_session: Any = None,
) -> ExtractedDocument:
    """Extract a single `SourceEntry` into memory with zero disk writes.

    Routes `"pdf"` entries through `pdf_extractor` and `"html"` entries through
    `web_extractor`, then parses structured `LegalSection` objects linked to the
    entry's `LegalDocument`.
    """
    document = entry.to_legal_document()
    resolved_path = entry.resolve_local_path(raw_dir=raw_dir)

    if entry.source_format == "pdf":
        if resolved_path is None:
            raise ValueError(
                f"PDF source '{entry.document_id}' is missing a local_path."
            )
        pages = extract_pdf_pages(resolved_path, reader=pdf_reader)
        page_count = len(pages)

        if entry.document_type == "act":
            sections = parse_act_pages(
                pages,
                document_id=document.document_id,
                language=document.language,
            )
        else:
            # Guidance PDFs: emit one section per non-empty page with 1-based page numbers.
            sections = []
            guidance_idx = 0
            for page in pages:
                content = page.text.strip()
                if not content:
                    continue
                guidance_idx += 1
                section_number = f"Guidance {guidance_idx}"
                sections.append(
                    LegalSection(
                        section_id=make_section_id(document.document_id, section_number),
                        document_id=document.document_id,
                        section_number=section_number,
                        section_title=f"Page {page.page_number}",
                        content=content,
                        page_number=page.page_number,
                        language=document.language,
                    )
                )
            if not sections:
                raise ValueError(
                    f"No guidance text extracted from PDF '{entry.document_id}'."
                )

    elif entry.source_format == "html":
        blocks = extract_webpage_blocks(
            local_path=resolved_path,
            source_url=None if resolved_path is not None else entry.source_url,
            session=http_session,
        )
        page_count = 0
        sections = parse_guidance_blocks(
            blocks,
            document_id=document.document_id,
            language=document.language,
        )
    else:
        raise ValueError(
            f"Unsupported source_format '{entry.source_format}' for '{entry.document_id}'."
        )

    return ExtractedDocument(
        document=document,
        sections=sections,
        page_count=page_count,
        category=entry.category,
        source_format=entry.source_format,
    )


def extract_all_sources(
    manifest_entries: list[SourceEntry],
    *,
    document_id: Optional[str] = None,
    raw_dir: Path | None = None,
) -> list[ExtractedDocument]:
    """Extract all manifest entries (or a single `document_id`) in memory.

    Raises:
        ValueError: If `document_id` is supplied and not found in `manifest_entries`.
    """
    if document_id is not None:
        selected = [e for e in manifest_entries if e.document_id == document_id]
        if not selected:
            available = ", ".join(e.document_id for e in manifest_entries)
            raise ValueError(
                f"Document ID '{document_id}' not found in manifest. "
                f"Available: [{available}]."
            )
    else:
        selected = list(manifest_entries)

    return [extract_source(entry, raw_dir=raw_dir) for entry in selected]
