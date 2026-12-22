"""In-memory BM25 lexical retriever using `rank-bm25` for legal statutes.

Tokenization preserves statutory section numbers (`"6"`, `"19"`, `"30"`, `"48"`)
and alphanumeric legal terms while safely handling Unicode / Devanagari text.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

from pymongo.collection import Collection
from rank_bm25 import BM25Okapi

from src.database.mongodb_client import (
    get_document_chunks_collection,
    get_legal_documents_collection,
    get_legal_sections_collection,
)
from src.models._validation import (
    require_non_empty_str,
    validate_int,
    validate_optional_str,
)
from src.models.document_chunk import DocumentChunk
from src.retrieval.models import RetrievedChunk, validate_finite_float

# Matches alphanumeric ASCII/Unicode word runs while keeping Devanagari
# combining marks (matras, halant, etc.) attached to their base characters.
_LEGAL_TOKEN_RE = re.compile(r"(?:[^\W_]|[\u0900-\u097f])+", re.UNICODE)


# Standard English function words stripped from BM25 indexing/queries so
# informal phrasing ("how", "do", "i", "the", "of") does not distort RRF ranks.
ENGLISH_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "its", "many", "may", "me",
        "my", "of", "on", "or", "should", "shall", "that", "the", "their",
        "this", "to", "under", "was", "what", "when", "where", "which", "who",
        "will", "with", "would",
    }
)


def tokenize_legal_text(text: str, *, remove_stopwords: bool = False) -> list[str]:
    """Tokenize legal text while preserving numbers, section IDs, and Devanagari.

    Examples:
        >>> tokenize_legal_text("Section 6(1) — within 30 days or 48 hours")
        ['section', '6', '1', 'within', '30', 'days', 'or', '48', 'hours']
    """
    if not isinstance(text, str):
        raise ValueError("'text' must be a string.")
    tokens = _LEGAL_TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in ENGLISH_STOP_WORDS]
    return tokens


def _as_dict(record: Any) -> dict[str, Any]:
    """Accept either a plain dictionary or a dataclass exposing `to_dict()`."""
    if isinstance(record, Mapping):
        return dict(record)
    to_dict = getattr(record, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    raise TypeError(
        f"Expected mapping or model with to_dict(), got {type(record).__name__}."
    )


class BM25Retriever:
    """In-memory `BM25Okapi` keyword retriever over `DocumentChunk` records."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        documents_by_id: Optional[Mapping[str, Any]] = None,
        sections_by_id: Optional[Mapping[str, Any]] = None,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
    ) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            raise ValueError("Cannot build BM25Retriever from an empty chunk list.")

        self.k1 = validate_finite_float(k1, "k1", min_value=0.0)
        self.b = validate_finite_float(b, "b", min_value=0.0, max_value=1.0)
        self.remove_stopwords = bool(remove_stopwords)

        self._documents_by_id: Optional[dict[str, dict[str, Any]]] = (
            {doc_id: _as_dict(doc) for doc_id, doc in documents_by_id.items()}
            if documents_by_id is not None
            else None
        )
        self._sections_by_id: Optional[dict[str, dict[str, Any]]] = (
            {sec_id: _as_dict(sec) for sec_id, sec in sections_by_id.items()}
            if sections_by_id is not None
            else None
        )

        self._tokenized_corpus: list[list[str]] = [
            tokenize_legal_text(chunk.content, remove_stopwords=self.remove_stopwords)
            for chunk in self._chunks
        ]
        if not any(self._tokenized_corpus):
            raise ValueError(
                "Cannot build BM25Retriever: corpus produced zero searchable tokens."
            )
        self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)

    @property
    def chunk_count(self) -> int:
        """Number of chunks indexed in memory."""
        return len(self._chunks)

    @classmethod
    def from_mongodb(
        cls,
        *,
        chunks_col: Optional[Collection[dict[str, Any]]] = None,
        documents_col: Optional[Collection[dict[str, Any]]] = None,
        sections_col: Optional[Collection[dict[str, Any]]] = None,
        chunking_strategy: str = "section_based",
        language: Optional[str] = None,
        document_id: Optional[str] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Retriever:
        """Load chunks and parent metadata from MongoDB Atlas into BM25 memory.

        Omits raw `embedding` vectors when loading from `document_chunks` to
        keep memory footprint and network transfer small.
        """
        c_col = chunks_col if chunks_col is not None else get_document_chunks_collection()
        d_col = (
            documents_col
            if documents_col is not None
            else get_legal_documents_collection()
        )
        s_col = (
            sections_col if sections_col is not None else get_legal_sections_collection()
        )

        query: dict[str, Any] = {}
        resolved_strategy = validate_optional_str(chunking_strategy, "chunking_strategy")
        if resolved_strategy is not None:
            query["chunking_strategy"] = resolved_strategy
        resolved_language = validate_optional_str(language, "language")
        if resolved_language is not None:
            query["language"] = resolved_language
        resolved_doc_id = validate_optional_str(document_id, "document_id")
        if resolved_doc_id is not None:
            query["document_id"] = resolved_doc_id

        raw_chunks = list(c_col.find(query, {"_id": 0, "embedding": 0}))
        if not raw_chunks:
            raise ValueError(
                "No document_chunks records found in MongoDB matching the BM25 filter."
            )
        chunks = [DocumentChunk.from_dict(row) for row in raw_chunks]

        doc_ids = list(dict.fromkeys(c.document_id for c in chunks))
        sec_ids = list(
            dict.fromkeys(c.section_id for c in chunks if c.section_id is not None)
        )
        docs_by_id = {
            row["document_id"]: row
            for row in d_col.find({"document_id": {"$in": doc_ids}}, {"_id": 0})
        }
        secs_by_id = (
            {
                row["section_id"]: row
                for row in s_col.find({"section_id": {"$in": sec_ids}}, {"_id": 0})
            }
            if sec_ids
            else {}
        )
        return cls(
            chunks,
            documents_by_id=docs_by_id,
            sections_by_id=secs_by_id,
            k1=k1,
            b=b,
        )

    def _to_retrieved_chunk(self, chunk: DocumentChunk, score: float) -> RetrievedChunk:
        """Convert a scored `DocumentChunk` into a metadata-enriched `RetrievedChunk`."""
        if self._documents_by_id is not None:
            doc = self._documents_by_id.get(chunk.document_id)
            if doc is None:
                raise ValueError(
                    f"Missing parent LegalDocument '{chunk.document_id}' for chunk "
                    f"'{chunk.chunk_id}'."
                )
            document_title = doc["title"]
            document_date = doc.get("document_date")
            act_year = doc.get("act_year")
            source_url = doc["source_url"]
        else:
            document_title = chunk.document_id
            document_date = None
            act_year = None
            source_url = "unavailable"

        section_number: Optional[str] = None
        section_title: Optional[str] = None
        if chunk.section_id is not None and self._sections_by_id is not None:
            sec = self._sections_by_id.get(chunk.section_id)
            if sec is None:
                raise ValueError(
                    f"Missing parent LegalSection '{chunk.section_id}' for chunk "
                    f"'{chunk.chunk_id}'."
                )
            section_number = sec.get("section_number")
            section_title = sec.get("section_title")

        return RetrievedChunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            section_id=chunk.section_id,
            content=chunk.content,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            language=chunk.language,
            chunking_strategy=chunk.chunking_strategy,
            score=score,
            document_title=document_title,
            document_date=document_date,
            act_year=act_year,
            source_url=source_url,
            section_number=section_number,
            section_title=section_title,
            retrieval_method="bm25",
            bm25_score=score,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        document_id: Optional[str] = None,
        include_zero_scores: bool = False,
    ) -> list[RetrievedChunk]:
        """Return top-k lexical matches sorted by descending BM25 score.

        By default, chunks with `score <= 0.0` are excluded so non-matching
        documents (e.g., Devanagari queries against an English corpus) do not
        inject arbitrary zero-score noise into RRF fusion.
        """
        cleaned_query = require_non_empty_str(query, "query")
        validated_top_k = validate_int(top_k, "top_k", min_value=1)
        resolved_doc_id = validate_optional_str(document_id, "document_id")

        query_tokens = tokenize_legal_text(
            cleaned_query, remove_stopwords=self.remove_stopwords
        )
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        candidates: list[tuple[DocumentChunk, float]] = []
        for chunk, raw_score in zip(self._chunks, raw_scores):
            if resolved_doc_id is not None and chunk.document_id != resolved_doc_id:
                continue
            score = float(raw_score)
            if not include_zero_scores and score <= 0.0:
                continue
            candidates.append((chunk, score))

        # Deterministic tie-breaking: descending BM25 score, then chunk_id.
        candidates.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            self._to_retrieved_chunk(chunk, score)
            for chunk, score in candidates[:validated_top_k]
        ]
