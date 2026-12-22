"""Dense vector retrieval via MongoDB Atlas `$vectorSearch` with threshold gating.

Note on Atlas Score Scale:
    MongoDB Atlas Vector Search with `similarity: "cosine"` normalizes scores
    to **`[0, 1]`** via `(1 + cos(a, b)) / 2`, whereas raw `numpy` /
    `scikit-learn` cosine similarity lies in **`[-1, 1]`**. Always calibrate
    `similarity_threshold` on Atlas's `[0, 1]` scale.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional, Protocol, Sequence

from pymongo.collection import Collection

from src.database.mongodb_client import (
    VECTOR_EMBEDDING_FIELD,
    get_document_chunks_collection,
    get_legal_documents_collection,
    get_legal_sections_collection,
)
from src.models._validation import (
    require_non_empty_str,
    validate_embedding,
    validate_int,
    validate_optional_str,
)
from src.retrieval.models import (
    RetrievalResponse,
    RetrievedChunk,
    expand_legal_acronyms,
    validate_finite_float,
)

DEFAULT_VECTOR_INDEX_NAME: str = "document_chunks_vector_index"
DEFAULT_CHUNKING_STRATEGY: str = "section_based"
DEFAULT_REFUSAL_MESSAGE: str = "not found in the documents"
DEFAULT_TOP_K: int = 5
DEFAULT_NUM_CANDIDATES: int = 50
# Empirically calibrated on Atlas's [0, 1] cosine scale using the 40-query
# Epic 7 EN/HI benchmark (30 answerable + 10 unanswerable):
#   - 0/30 (0%) false refusal rate (fixes short queries like "How do I file an RTI?").
#   - 8/10 (80%) pre-LLM refusal on off-topic queries; 10/10 (100%) end-to-end
#     refusal when paired with Gemini's strict grounding check.
# Override anytime via the `SIMILARITY_THRESHOLD` environment variable.
DEFAULT_SIMILARITY_THRESHOLD: float = 0.68


class QueryEmbedder(Protocol):
    """Minimal protocol satisfied by `VoyageEmbeddingClient` and test fakes."""

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user question using `input_type='query'`."""


def _validate_similarity_threshold(
    value: Any, field_name: str = "similarity_threshold"
) -> float:
    """Validate a similarity threshold on MongoDB Atlas's `[0.0, 1.0]` scale."""
    return validate_finite_float(
        value, field_name, min_value=0.0, max_value=1.0
    )


def _load_default_embedding_client() -> QueryEmbedder:
    """Lazily instantiate `VoyageEmbeddingClient` from Story 3.4."""
    try:
        module = importlib.import_module("src.embeddings.voyage_client")
    except ModuleNotFoundError as exc:
        if exc.name == "src.embeddings.voyage_client":
            raise ImportError(
                "src.embeddings.voyage_client is not available on this branch. "
                "Merge Story 3.4 from 'main' or pass an explicit 'embedding_client'."
            ) from exc
        raise
    client_cls = getattr(module, "VoyageEmbeddingClient")
    return client_cls()


def build_vector_search_pipeline(
    query_vector: Sequence[float],
    *,
    top_k: int = DEFAULT_TOP_K,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    index_name: str = DEFAULT_VECTOR_INDEX_NAME,
    embedding_path: str = VECTOR_EMBEDDING_FIELD,
    chunking_strategy: Optional[str] = DEFAULT_CHUNKING_STRATEGY,
    language: Optional[str] = None,
    document_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build a MongoDB Atlas `$vectorSearch` aggregation pipeline.

    Default `language=None` intentionally omits a language pre-filter so Hindi
    queries match stored English (`language="en"`) chunks cross-lingually.

    The `$project` stage explicitly includes chunk fields and
    `score: {"$meta": "vectorSearchScore"}` while omitting `_id` and the large
    `embedding` array so raw vectors are never returned over the wire.
    """
    validated_vec = validate_embedding(list(query_vector))
    if validated_vec is None:
        raise ValueError("'query_vector' must be a non-empty sequence of finite floats.")

    validated_top_k = validate_int(top_k, "top_k", min_value=1)
    validated_candidates = validate_int(
        num_candidates, "num_candidates", min_value=validated_top_k
    )
    resolved_index = require_non_empty_str(index_name, "index_name")
    resolved_path = require_non_empty_str(embedding_path, "embedding_path")

    filters: dict[str, str] = {}
    resolved_strategy = validate_optional_str(chunking_strategy, "chunking_strategy")
    if resolved_strategy is not None:
        filters["chunking_strategy"] = resolved_strategy
    resolved_language = validate_optional_str(language, "language")
    if resolved_language is not None:
        filters["language"] = resolved_language
    resolved_doc_id = validate_optional_str(document_id, "document_id")
    if resolved_doc_id is not None:
        filters["document_id"] = resolved_doc_id

    vector_search_stage: dict[str, Any] = {
        "index": resolved_index,
        "path": resolved_path,
        "queryVector": validated_vec,
        "numCandidates": validated_candidates,
        "limit": validated_top_k,
    }
    if filters:
        vector_search_stage["filter"] = filters

    # MongoDB $project cannot mix field exclusions (other than _id) with inclusions.
    # Listing desired chunk fields explicitly guarantees `embedding` is never returned.
    project_stage: dict[str, Any] = {
        "_id": 0,
        "chunk_id": 1,
        "document_id": 1,
        "section_id": 1,
        "content": 1,
        "chunk_index": 1,
        "page_number": 1,
        "language": 1,
        "chunking_strategy": 1,
        "score": {"$meta": "vectorSearchScore"},
    }

    return [
        {"$vectorSearch": vector_search_stage},
        {"$project": project_stage},
    ]


def hydrate_parent_metadata(
    raw_hits: Sequence[dict[str, Any]],
    *,
    documents_col: Collection[dict[str, Any]],
    sections_col: Collection[dict[str, Any]],
    retrieval_method: str = "vector",
) -> list[RetrievedChunk]:
    """Enrich raw `$vectorSearch` chunk hits with parent document & section metadata.

    Performs at most one batch query against `legal_documents` and one against
    `legal_sections`, raising a clear `ValueError` if any referenced parent
    record is missing (never silently fabricating placeholder metadata).
    """
    if not raw_hits:
        return []

    doc_ids = list(dict.fromkeys(hit["document_id"] for hit in raw_hits))
    sec_ids = list(
        dict.fromkeys(
            hit["section_id"]
            for hit in raw_hits
            if hit.get("section_id") is not None
        )
    )

    doc_rows = documents_col.find(
        {"document_id": {"$in": doc_ids}},
        {"_id": 0},
    )
    docs_by_id: dict[str, dict[str, Any]] = {
        row["document_id"]: row for row in doc_rows
    }

    sections_by_id: dict[str, dict[str, Any]] = {}
    if sec_ids:
        sec_rows = sections_col.find(
            {"section_id": {"$in": sec_ids}},
            {"_id": 0},
        )
        sections_by_id = {row["section_id"]: row for row in sec_rows}

    hydrated: list[RetrievedChunk] = []
    for hit in raw_hits:
        doc_id = hit["document_id"]
        doc = docs_by_id.get(doc_id)
        if doc is None:
            raise ValueError(
                f"Missing parent LegalDocument '{doc_id}' for chunk "
                f"'{hit.get('chunk_id')}'."
            )

        sec_id = hit.get("section_id")
        sec: Optional[dict[str, Any]] = None
        if sec_id is not None:
            sec = sections_by_id.get(sec_id)
            if sec is None:
                raise ValueError(
                    f"Missing parent LegalSection '{sec_id}' for chunk "
                    f"'{hit.get('chunk_id')}'."
                )

        score = validate_finite_float(hit.get("score"), "score")
        hydrated.append(
            RetrievedChunk(
                chunk_id=hit["chunk_id"],
                document_id=doc_id,
                section_id=sec_id,
                content=hit["content"],
                chunk_index=hit["chunk_index"],
                page_number=hit.get("page_number"),
                language=hit["language"],
                chunking_strategy=hit["chunking_strategy"],
                score=score,
                document_title=doc["title"],
                document_date=doc.get("document_date"),
                act_year=doc.get("act_year"),
                source_url=doc["source_url"],
                section_number=sec.get("section_number") if sec is not None else None,
                section_title=sec.get("section_title") if sec is not None else None,
                retrieval_method=retrieval_method,
                dense_score=score if retrieval_method == "vector" else None,
            )
        )

    hydrated.sort(key=lambda item: item.score, reverse=True)
    return hydrated


class VectorRetriever:
    """Native MongoDB Atlas `$vectorSearch` retriever with pre-LLM refusal gate."""

    def __init__(
        self,
        *,
        embedding_client: Optional[QueryEmbedder] = None,
        chunks_col: Optional[Collection[dict[str, Any]]] = None,
        documents_col: Optional[Collection[dict[str, Any]]] = None,
        sections_col: Optional[Collection[dict[str, Any]]] = None,
        index_name: str = DEFAULT_VECTOR_INDEX_NAME,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        chunking_strategy: Optional[str] = DEFAULT_CHUNKING_STRATEGY,
        default_language: Optional[str] = None,
        refusal_message: str = DEFAULT_REFUSAL_MESSAGE,
    ) -> None:
        self.index_name = require_non_empty_str(index_name, "index_name")
        self.similarity_threshold = _validate_similarity_threshold(similarity_threshold)
        self.chunking_strategy = validate_optional_str(
            chunking_strategy, "chunking_strategy"
        )
        self.default_language = validate_optional_str(
            default_language, "default_language"
        )
        self.refusal_message = require_non_empty_str(refusal_message, "refusal_message")

        self._embedding_client = embedding_client
        self._chunks_col = chunks_col
        self._documents_col = documents_col
        self._sections_col = sections_col

    def _get_embedding_client(self) -> QueryEmbedder:
        if self._embedding_client is None:
            self._embedding_client = _load_default_embedding_client()
        return self._embedding_client

    def _get_chunks_collection(self) -> Collection[dict[str, Any]]:
        if self._chunks_col is None:
            self._chunks_col = get_document_chunks_collection()
        return self._chunks_col

    def _get_documents_collection(self) -> Collection[dict[str, Any]]:
        if self._documents_col is None:
            self._documents_col = get_legal_documents_collection()
        return self._documents_col

    def _get_sections_collection(self) -> Collection[dict[str, Any]]:
        if self._sections_col is None:
            self._sections_col = get_legal_sections_collection()
        return self._sections_col

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        num_candidates: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        chunking_strategy: Optional[str] = None,
        language: Optional[str] = None,
        document_id: Optional[str] = None,
    ) -> RetrievalResponse:
        """Retrieve top-k chunks via `$vectorSearch` or refuse below threshold.

        Raises:
            ValueError: If query, `top_k`, `num_candidates`, `similarity_threshold`,
                scores, or referenced parent metadata are invalid/missing.
        """
        cleaned_query = require_non_empty_str(query, "query")
        validated_top_k = validate_int(top_k, "top_k", min_value=1)

        if num_candidates is None:
            resolved_candidates = max(DEFAULT_NUM_CANDIDATES, validated_top_k * 10)
        else:
            resolved_candidates = validate_int(
                num_candidates, "num_candidates", min_value=validated_top_k
            )

        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else _validate_similarity_threshold(similarity_threshold)
        )

        resolved_strategy = (
            self.chunking_strategy
            if chunking_strategy is None
            else validate_optional_str(chunking_strategy, "chunking_strategy")
        )
        resolved_language = (
            self.default_language
            if language is None
            else validate_optional_str(language, "language")
        )

        embedding_query = expand_legal_acronyms(cleaned_query)
        query_vector = self._get_embedding_client().embed_query(embedding_query)
        pipeline = build_vector_search_pipeline(
            query_vector,
            top_k=validated_top_k,
            num_candidates=resolved_candidates,
            index_name=self.index_name,
            chunking_strategy=resolved_strategy,
            language=resolved_language,
            document_id=document_id,
        )

        raw_hits = list(self._get_chunks_collection().aggregate(pipeline))
        scores = [
            validate_finite_float(hit.get("score"), "score") for hit in raw_hits
        ]
        max_score = max(scores, default=0.0)

        if not raw_hits or max_score < threshold:
            return RetrievalResponse(
                query=cleaned_query,
                results=[],
                max_score=max_score,
                threshold=threshold,
                is_refused=True,
                refusal_message=self.refusal_message,
                retrieval_method="vector",
            )

        results = hydrate_parent_metadata(
            raw_hits,
            documents_col=self._get_documents_collection(),
            sections_col=self._get_sections_collection(),
            retrieval_method="vector",
        )
        return RetrievalResponse(
            query=cleaned_query,
            results=results,
            max_score=max_score,
            threshold=threshold,
            is_refused=False,
            refusal_message=None,
            retrieval_method="vector",
        )
