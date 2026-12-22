"""Typed models and formatting helpers for grounded LLM generation (Epic 5)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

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


@dataclass
class CitationInfo:
    """Structured statutory citation metadata derived from a retrieved chunk."""

    document_title: str
    source_url: str
    document_date: Optional[datetime] = None
    section_number: Optional[str] = None
    section_title: Optional[str] = None
    page_number: Optional[int] = None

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

    @property
    def formatted_section(self) -> Optional[str]:
        """Return the normalized section label (e.g., `'Section 6'`)."""
        return self.section_number

    @property
    def formatted_date(self) -> str:
        """Return `YYYY-MM-DD` or `'Date not available'`."""
        return format_document_date(self.document_date)

    def dedup_key(self) -> tuple[str, Optional[str], Optional[str], Optional[int], str]:
        """Return a stable key used to deduplicate identical citations."""
        date_key = (
            self.document_date.date().isoformat()
            if self.document_date is not None
            else None
        )
        return (
            self.document_title,
            self.section_number,
            date_key,
            self.page_number,
            self.source_url,
        )

    def format_line(self) -> str:
        """Format this citation into a concise single-line reference."""
        parts: list[str] = []
        if self.section_number:
            parts.append(self.section_number)
        parts.append(self.document_title)
        meta_parts = [f"dated {self.formatted_date}"]
        if self.page_number is not None:
            meta_parts.append(f"p. {self.page_number}")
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
            "section_number": self.section_number,
            "section_title": self.section_title,
            "page_number": self.page_number,
            "source_url": self.source_url,
        }


@dataclass
class GeneratedAnswer:
    """Structured answer returned by `AnswerGenerator` for UI and evaluation."""

    answer: str
    language: str
    citations: list[CitationInfo] = field(default_factory=list)
    source_passages: list[str] = field(default_factory=list)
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
            "is_refused": self.is_refused,
            "disclaimer": self.disclaimer,
            "model": self.model,
            "query": self.query,
            "refusal_reason": self.refusal_reason,
            "unverified_numbers": list(self.unverified_numbers),
            "guardrail_flags": list(self.guardrail_flags),
        }
