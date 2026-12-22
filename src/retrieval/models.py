"""Shared retrieval result models for dense, BM25, and hybrid retrieval.

These dataclasses provide a single contract consumed across Epic 4
(`vector_retriever.py`, BM25, and hybrid fusion) and downstream Epic 5
(grounded Gemini generation).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

_RTI_ACRONYM_RE = re.compile(r"\bRTI\b", re.IGNORECASE)
_CPA_ACRONYM_RE = re.compile(r"\bCPA\b", re.IGNORECASE)


def expand_legal_acronyms(query: str) -> str:
    """Expand standard domain acronyms for dense retrieval against formal statutes.

    Official Acts spell out "Right to Information" rather than "RTI", so
    expanding the acronym before embedding dramatically improves recall on short
    keyword queries (e.g., "RTI filing process", "RTI time limit", "How to file RTI").
    Does not alter queries sent to BM25 or displayed to users.
    """
    if not isinstance(query, str):
        return query
    expanded = query
    lowered = expanded.lower()
    if _RTI_ACRONYM_RE.search(expanded) and "right to information" not in lowered:
        expanded = _RTI_ACRONYM_RE.sub("Right to Information (RTI)", expanded)
    if _CPA_ACRONYM_RE.search(expanded) and "consumer protection" not in lowered:
        expanded = _CPA_ACRONYM_RE.sub("Consumer Protection Act (CPA)", expanded)
    return expanded

from src.models._validation import (
    parse_datetime,
    require_non_empty_str,
    validate_int,
    validate_optional_int,
    validate_optional_str,
)


def validate_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    """Validate a required numeric value as a finite float with optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{field_name}' must be a finite numeric value.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"'{field_name}' must be a finite numeric value.")
    if min_value is not None and num < min_value:
        raise ValueError(f"'{field_name}' must be >= {min_value}.")
    if max_value is not None and num > max_value:
        raise ValueError(f"'{field_name}' must be <= {max_value}.")
    return num


def validate_optional_finite_float(
    value: Any,
    field_name: str,
) -> Optional[float]:
    """Validate an optional numeric value as a finite float or None."""
    if value is None:
        return None
    return validate_finite_float(value, field_name)


@dataclass
class RetrievedChunk:
    """A retrieved chunk enriched with parent document and section metadata.

    For MongoDB Atlas Vector Search with `similarity: "cosine"`, `score` is
    normalized to `[0, 1]` via `(1 + cos(a, b)) / 2`.
    """

    chunk_id: str
    document_id: str
    content: str
    chunk_index: int
    language: str
    chunking_strategy: str
    score: float
    document_title: str
    source_url: str
    section_id: Optional[str] = None
    page_number: Optional[int] = None
    document_date: Optional[datetime] = None
    act_year: Optional[int] = None
    section_number: Optional[str] = None
    section_title: Optional[str] = None
    retrieval_method: str = "vector"
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None

    def __post_init__(self) -> None:
        self.chunk_id = require_non_empty_str(self.chunk_id, "chunk_id")
        self.document_id = require_non_empty_str(self.document_id, "document_id")
        self.section_id = validate_optional_str(self.section_id, "section_id")
        self.content = require_non_empty_str(self.content, "content")
        self.chunk_index = validate_int(self.chunk_index, "chunk_index", min_value=0)
        self.page_number = validate_optional_int(
            self.page_number, "page_number", min_value=1
        )
        self.language = require_non_empty_str(self.language, "language")
        self.chunking_strategy = require_non_empty_str(
            self.chunking_strategy, "chunking_strategy"
        )
        self.score = validate_finite_float(self.score, "score")
        self.document_title = require_non_empty_str(
            self.document_title, "document_title"
        )
        self.document_date = parse_datetime(
            self.document_date, "document_date", required=False
        )
        self.act_year = validate_optional_int(
            self.act_year, "act_year", min_value=1800, max_value=2100
        )
        self.source_url = require_non_empty_str(self.source_url, "source_url")
        self.section_number = validate_optional_str(
            self.section_number, "section_number"
        )
        self.section_title = validate_optional_str(self.section_title, "section_title")
        self.retrieval_method = require_non_empty_str(
            self.retrieval_method, "retrieval_method"
        )
        self.dense_score = validate_optional_finite_float(
            self.dense_score, "dense_score"
        )
        self.bm25_score = validate_optional_finite_float(self.bm25_score, "bm25_score")
        self.rrf_score = validate_optional_finite_float(self.rrf_score, "rrf_score")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "section_id": self.section_id,
            "content": self.content,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "language": self.language,
            "chunking_strategy": self.chunking_strategy,
            "score": self.score,
            "document_title": self.document_title,
            "document_date": (
                self.document_date.isoformat()
                if self.document_date is not None
                else None
            ),
            "act_year": self.act_year,
            "source_url": self.source_url,
            "section_number": self.section_number,
            "section_title": self.section_title,
            "retrieval_method": self.retrieval_method,
            "dense_score": self.dense_score,
            "bm25_score": self.bm25_score,
            "rrf_score": self.rrf_score,
        }


@dataclass
class RetrievalResponse:
    """Structured output returned by retrievers, including refusal state.

    Downstream LLM generation (Epic 5) must check `is_refused` and never invoke
    Google Gemini when `is_refused` is True.
    """

    query: str
    results: list[RetrievedChunk] = field(default_factory=list)
    max_score: float = 0.0
    threshold: float = 0.0
    is_refused: bool = False
    refusal_message: Optional[str] = None
    retrieval_method: str = "vector"

    def __post_init__(self) -> None:
        self.query = require_non_empty_str(self.query, "query")
        self.results = list(self.results)
        self.max_score = validate_finite_float(self.max_score, "max_score")
        self.threshold = validate_finite_float(
            self.threshold, "threshold", min_value=0.0, max_value=1.0
        )
        if not isinstance(self.is_refused, bool):
            raise ValueError("'is_refused' must be a boolean.")
        self.refusal_message = validate_optional_str(
            self.refusal_message, "refusal_message"
        )
        self.retrieval_method = require_non_empty_str(
            self.retrieval_method, "retrieval_method"
        )
        if self.is_refused:
            if self.results:
                raise ValueError(
                    "Refused RetrievalResponse must not contain retrieved results."
                )
            if self.refusal_message is None:
                raise ValueError(
                    "Refused RetrievalResponse must include a non-empty 'refusal_message'."
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "query": self.query,
            "results": [chunk.to_dict() for chunk in self.results],
            "max_score": self.max_score,
            "threshold": self.threshold,
            "is_refused": self.is_refused,
            "refusal_message": self.refusal_message,
            "retrieval_method": self.retrieval_method,
        }
