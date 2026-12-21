"""In-memory extraction orchestrator linking manifest entries to `LegalSection`s."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from src.ingestion.manifest import SourceEntry
from src.ingestion.pdf_extractor import assert_no_devanagari, extract_pdf_pages
from src.ingestion.section_parser import (
    make_section_id,
    parse_act_pages,
    parse_rules_pages,
)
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
) -> ExtractedDocument:
    """Extract a single PDF `SourceEntry` into memory with zero disk writes.

    Routes `"act"` PDFs through `parse_act_pages` and `"guidance"` PDFs into
    page-based `Guidance N` `LegalSection` records linked to `LegalDocument`.
    """
    document = entry.to_legal_document()
    resolved_path = entry.resolve_local_path(raw_dir=raw_dir)

    if entry.source_format != "pdf":
        raise ValueError(
            f"Unsupported source_format '{entry.source_format}' for '{entry.document_id}'. "
            "Only 'pdf' sources are supported."
        )
    if resolved_path is None:
        raise ValueError(
            f"PDF source '{entry.document_id}' is missing a local_path."
        )

    pages = extract_pdf_pages(
        resolved_path,
        reader=pdf_reader,
        english_only=(document.language.lower() == "en"),
    )
    page_count = len(pages)

    if entry.document_type == "act":
        sections = parse_act_pages(
            pages,
            document_id=document.document_id,
            language=document.language,
        )
    else:
        # Rules PDFs: parse numbered `Rule N.` headings (plus appendices / multi-notification restarts).
        # Fallback to page-by-page `Guidance N` if a guidance PDF has no numbered rules.
        try:
            sections = parse_rules_pages(
                pages,
                document_id=document.document_id,
                language=document.language,
            )
        except ValueError:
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

    if document.language.lower() == "en":
        for sec in sections:
            assert_no_devanagari(sec.content, label=sec.section_id)
            if sec.section_title:
                assert_no_devanagari(sec.section_title, label=sec.section_id)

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
