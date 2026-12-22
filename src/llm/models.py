"""Typed models and formatting helpers for grounded LLM generation (Epic 5)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Sequence

from src.models._validation import (
    parse_datetime,
    require_non_empty_str,
    validate_optional_int,
    validate_optional_str,
)

SUPPORTED_LANGUAGES: frozenset[str] = frozenset({"en", "hi"})
MANDATORY_DISCLAIMER: str = "This is general information, not legal advice"
HINDI_DISCLAIMER_NOTE: str = "यह केवल सामान्य जानकारी है, कानूनी सलाह नहीं है।"
NOT_FOUND_MESSAGE: str = "not found in the documents"
HINDI_NOT_FOUND_MESSAGE: str = "दस्तावेज़ों में यह जानकारी उपलब्ध नहीं है"

# Canonical refusal reasons and guardrail flags (Epic 5 Story 5.2)
REFUSAL_REASON_LOW_SIMILARITY: str = "low_similarity"
REFUSAL_REASON_INSUFFICIENT_CONTEXT: str = "insufficient_context"
REFUSAL_REASON_PROMPT_INJECTION: str = "prompt_injection"
REFUSAL_REASON_DISPUTE_OUTCOME: str = "dispute_outcome_prediction"

GUARDRAIL_FLAG_LOW_SIMILARITY: str = "low_similarity_refusal"
GUARDRAIL_FLAG_INSUFFICIENT_CONTEXT: str = "insufficient_context_refusal"
GUARDRAIL_FLAG_PROMPT_INJECTION: str = "prompt_injection_blocked"
GUARDRAIL_FLAG_DISPUTE_OUTCOME: str = "dispute_outcome_blocked"
GUARDRAIL_FLAG_UNVERIFIED_NUMBER: str = "unverified_number_warning"

_BARE_SECTION_RE = re.compile(r"^\d+[A-Za-z]?(?:-\d+)?$")


def validate_language(language: Any) -> str:
    """Validate and normalize output language code (`'en'` or `'hi'`)."""
    if not isinstance(language, str):
        raise ValueError(
            f"'language' must be one of {sorted(SUPPORTED_LANGUAGES)}, got {type(language).__name__}."
        )
    normalized = language.strip().lower()
    if normalized not in SUPPORTED_LANGUAGES:
        allowed = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ValueError(
            f"Unsupported language '{language}'. Allowed values: [{allowed}]."
        )
    return normalized


def format_section_label(section_number: Optional[str]) -> Optional[str]:
    """Return a display-ready section label (e.g., `'7'` -> `'Section 7'`).

    Preserves non-numeric labels such as `'Section 6'`, `'Rule 3'`, or
    `'Schedule-I'` without double-prefixing.
    """
    cleaned = validate_optional_str(section_number, "section_number")
    if cleaned is None:
        return None
    if _BARE_SECTION_RE.match(cleaned):
        return f"Section {cleaned}"
    return cleaned


def format_document_date(document_date: Optional[datetime]) -> str:
    """Format an optional document date as `YYYY-MM-DD` for citations."""
    if document_date is None:
        return "Date not available"
    return document_date.date().isoformat()


def format_citation_date(
    document_date: Optional[datetime],
    act_year: Optional[int] = None,
    *,
    language: str = "en",
) -> str:
    """Format document snapshot date distinctly from enactment/Act year."""
    if document_date is None:
        if act_year is not None:
            return (
                f"तिथि उपलब्ध नहीं (अधिनियम वर्ष: {act_year})"
                if language == "hi"
                else f"Date not available (Act year: {act_year})"
            )
        return "Date not available"

    date_str = document_date.date().isoformat()
    if act_year is not None and act_year != document_date.year:
        if language == "hi":
            return f"दस्तावेज़ तिथि {date_str} (अधिनियम वर्ष: {act_year})"
        return f"snapshot {date_str} (Act year: {act_year})"

    if language == "hi":
        return f"दस्तावेज़ तिथि {date_str}"
    return f"dated {date_str}"


def format_page_range(page_numbers: Sequence[int]) -> Optional[str]:
    """Consolidate unique sorted page numbers into `'p. 3'` or `'pp. 3–4, 7'`."""
    unique = sorted({int(p) for p in page_numbers if isinstance(p, int) and p >= 1})
    if not unique:
        return None
    if len(unique) == 1:
        return f"p. {unique[0]}"

    ranges: list[str] = []
    start = prev = unique[0]
    for num in unique[1:]:
        if num == prev + 1:
            prev = num
            continue
        ranges.append(f"{start}\u2013{prev}" if start != prev else str(start))
        start = prev = num
    ranges.append(f"{start}\u2013{prev}" if start != prev else str(start))
    return f"pp. {', '.join(ranges)}"


@dataclass
class CitationInfo:
    """Structured statutory citation metadata derived from a retrieved chunk."""

    document_title: str
    source_url: str
    document_date: Optional[datetime] = None
    section_number: Optional[str] = None
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    act_year: Optional[int] = None
    page_numbers: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.document_title = require_non_empty_str(
            self.document_title, "document_title"
        )
        self.source_url = require_non_empty_str(self.source_url, "source_url")
        self.document_date = parse_datetime(
            self.document_date, "document_date", required=False
        )
        self.section_number = format_section_label(self.section_number)
        self.section_title = validate_optional_str(
            self.section_title, "section_title"
        )
        self.page_number = validate_optional_int(
            self.page_number, "page_number", min_value=1
        )
        self.act_year = validate_optional_int(
            self.act_year, "act_year", min_value=1800, max_value=2100
        )

        normalized_pages: list[int] = []
        if self.page_numbers:
            for item in self.page_numbers:
                validated = validate_optional_int(item, "page_numbers item", min_value=1)
                if validated is not None:
                    normalized_pages.append(validated)
        if self.page_number is not None:
            normalized_pages.append(self.page_number)
        self.page_numbers = sorted(set(normalized_pages))
        if self.page_number is None and self.page_numbers:
            self.page_number = self.page_numbers[0]

    @property
    def formatted_section(self) -> Optional[str]:
        """Return the normalized section label (e.g., `'Section 6'`)."""
        return self.section_number

    @property
    def formatted_date(self) -> str:
        """Return `YYYY-MM-DD` or `'Date not available'`."""
        return format_document_date(self.document_date)

    @property
    def formatted_pages(self) -> Optional[str]:
        """Return consolidated page string (`'p. 3'` or `'pp. 3–4'`)."""
        return format_page_range(self.page_numbers)

    def dedup_key(self) -> tuple[str, Optional[str], Optional[str], str]:
        """Return a stable key grouping the same section across multiple pages."""
        date_key = (
            self.document_date.date().isoformat()
            if self.document_date is not None
            else None
        )
        return (
            self.document_title,
            self.section_number,
            date_key,
            self.source_url,
        )

    def format_line(self, *, language: str = "en") -> str:
        """Format this citation into a concise single-line reference."""
        parts: list[str] = []
        if self.section_number:
            parts.append(self.section_number)
        parts.append(self.document_title)
        meta_parts = [
            format_citation_date(
                self.document_date,
                self.act_year,
                language=language,
            )
        ]
        page_label = self.formatted_pages
        if page_label is not None:
            meta_parts.append(page_label)
        return f"{', '.join(parts)} ({', '.join(meta_parts)})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "document_title": self.document_title,
            "document_date": (
                self.document_date.isoformat()
                if self.document_date is not None
                else None
            ),
            "act_year": self.act_year,
            "section_number": self.section_number,
            "section_title": self.section_title,
            "page_number": self.page_number,
            "page_numbers": list(self.page_numbers),
            "source_url": self.source_url,
        }


@dataclass
class GeneratedAnswer:
    """Structured answer returned by `AnswerGenerator` for UI and evaluation."""

    answer: str
    language: str
    citations: list[CitationInfo] = field(default_factory=list)
    source_passages: list[str] = field(default_factory=list)
    passage_labels: list[str] = field(default_factory=list)
    is_refused: bool = False
    disclaimer: str = MANDATORY_DISCLAIMER
    model: Optional[str] = None
    query: Optional[str] = None
    refusal_reason: Optional[str] = None
    unverified_numbers: list[str] = field(default_factory=list)
    guardrail_flags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.answer = require_non_empty_str(self.answer, "answer")
        self.language = validate_language(self.language)
        self.citations = list(self.citations)
        self.source_passages = list(self.source_passages)
        self.passage_labels = list(self.passage_labels)
        if not isinstance(self.is_refused, bool):
            raise ValueError("'is_refused' must be a boolean.")
        self.disclaimer = require_non_empty_str(self.disclaimer, "disclaimer")
        self.model = validate_optional_str(self.model, "model")
        self.query = validate_optional_str(self.query, "query")
        self.refusal_reason = validate_optional_str(
            self.refusal_reason, "refusal_reason"
        )
        self.unverified_numbers = [
            require_non_empty_str(item, "unverified_numbers item")
            for item in self.unverified_numbers
        ]
        self.guardrail_flags = [
            require_non_empty_str(item, "guardrail_flags item")
            for item in self.guardrail_flags
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "answer": self.answer,
            "language": self.language,
            "citations": [citation.to_dict() for citation in self.citations],
            "source_passages": list(self.source_passages),
            "passage_labels": list(self.passage_labels),
            "is_refused": self.is_refused,
            "disclaimer": self.disclaimer,
            "model": self.model,
            "query": self.query,
            "refusal_reason": self.refusal_reason,
            "unverified_numbers": list(self.unverified_numbers),
            "guardrail_flags": list(self.guardrail_flags),
        }
