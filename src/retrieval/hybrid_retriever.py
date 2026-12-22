"""Hybrid retrieval combining dense Atlas Vector Search and BM25 lexical search.

Critical Refusal Safety:
    `HybridRetriever` ALWAYS evaluates the pre-LLM similarity threshold against
    the raw MongoDB Atlas cosine score (`dense_response.is_refused`) — NEVER
    against rank-based RRF scores, because RRF assigns positive scores based
    purely on rank position even for completely off-topic queries.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

from src.models._validation import require_non_empty_str, validate_int
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.models import (
    RetrievalResponse,
    RetrievedChunk,
    validate_finite_float,
)
from src.retrieval.vector_retriever import VectorRetriever

DEFAULT_RRF_K: int = 60
DEFAULT_DENSE_WEIGHT: float = 1.0
DEFAULT_BM25_WEIGHT: float = 1.0
DEFAULT_FUSION_TOP_K: int = 5
VALID_FUSION_METHODS: frozenset[str] = frozenset({"rrf", "weighted"})


def _dedupe_by_chunk_id(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Keep the first occurrence of each `chunk_id` while preserving rank order."""
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        unique.append(chunk)
    return unique


def _sort_fused_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Deterministic tie-breaking: fused score desc, dense score desc, chunk_id asc."""
    chunks.sort(
        key=lambda item: (
            -item.score,
            -(item.dense_score if item.dense_score is not None else -1.0),
            item.chunk_id,
        )
    )
    return chunks


def reciprocal_rank_fusion(
    dense_results: Sequence[RetrievedChunk],
    bm25_results: Sequence[RetrievedChunk],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
    top_k: int = DEFAULT_FUSION_TOP_K,
) -> list[RetrievedChunk]:
    """Fuse dense and BM25 ranked lists via Reciprocal Rank Fusion (RRF).

    Score formula (1-based ranks; absent list contributes 0.0):
        `score = dense_weight / (rrf_k + dense_rank) + bm25_weight / (rrf_k + bm25_rank)`
    """
    validated_k = validate_int(rrf_k, "rrf_k", min_value=1)
    d_weight = validate_finite_float(dense_weight, "dense_weight", min_value=0.0)
    b_weight = validate_finite_float(bm25_weight, "bm25_weight", min_value=0.0)
    validated_top_k = validate_int(top_k, "top_k", min_value=1)

    deduped_dense = _dedupe_by_chunk_id(dense_results)
    deduped_bm25 = _dedupe_by_chunk_id(bm25_results)

    dense_rank_map: dict[str, tuple[int, RetrievedChunk]] = {
        chunk.chunk_id: (rank, chunk)
        for rank, chunk in enumerate(deduped_dense, start=1)
    }
    bm25_rank_map: dict[str, tuple[int, RetrievedChunk]] = {
        chunk.chunk_id: (rank, chunk)
        for rank, chunk in enumerate(deduped_bm25, start=1)
    }

    all_ids = list(
        dict.fromkeys([*dense_rank_map.keys(), *bm25_rank_map.keys()])
    )
    fused: list[RetrievedChunk] = []
    for chunk_id in all_ids:
        dense_entry = dense_rank_map.get(chunk_id)
        bm25_entry = bm25_rank_map.get(chunk_id)

        rrf_score = 0.0
        dense_score: Optional[float] = None
        bm25_score: Optional[float] = None

        if dense_entry is not None:
            d_rank, d_chunk = dense_entry
            rrf_score += d_weight / (validated_k + d_rank)
            dense_score = (
                d_chunk.dense_score if d_chunk.dense_score is not None else d_chunk.score
            )
        if bm25_entry is not None:
            b_rank, b_chunk = bm25_entry
            rrf_score += b_weight / (validated_k + b_rank)
            bm25_score = (
                b_chunk.bm25_score if b_chunk.bm25_score is not None else b_chunk.score
            )

        # Prefer the dense chunk record when available because it carries live Atlas metadata.
        base = dense_entry[1] if dense_entry is not None else bm25_entry[1]  # type: ignore[index]
        fused.append(
            replace(
                base,
                score=rrf_score,
                retrieval_method="hybrid_rrf",
                dense_score=dense_score,
                bm25_score=bm25_score,
                rrf_score=rrf_score,
            )
        )

    return _sort_fused_chunks(fused)[:validated_top_k]


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Scale scores into `[0, 1]` safely handling single/uniform score lists."""
    if not scores:
        return {}
    min_score = min(scores.values())
    max_score = max(scores.values())
    span = max_score - min_score
    if span == 0.0:
        return {cid: (1.0 if val > 0.0 else 0.0) for cid, val in scores.items()}
    return {cid: (val - min_score) / span for cid, val in scores.items()}


def weighted_score_fusion(
    dense_results: Sequence[RetrievedChunk],
    bm25_results: Sequence[RetrievedChunk],
    *,
    dense_weight: float = 0.7,
    bm25_weight: float = 0.3,
    top_k: int = DEFAULT_FUSION_TOP_K,
) -> list[RetrievedChunk]:
    """Experimental min-max normalized linear combination of dense & BM25 scores."""
    d_weight = validate_finite_float(dense_weight, "dense_weight", min_value=0.0)
    b_weight = validate_finite_float(bm25_weight, "bm25_weight", min_value=0.0)
    total_weight = d_weight + b_weight
    if total_weight <= 0.0:
        raise ValueError("At least one of 'dense_weight' or 'bm25_weight' must be > 0.")
    validated_top_k = validate_int(top_k, "top_k", min_value=1)

    deduped_dense = _dedupe_by_chunk_id(dense_results)
    deduped_bm25 = _dedupe_by_chunk_id(bm25_results)

    dense_by_id = {c.chunk_id: c for c in deduped_dense}
    bm25_by_id = {c.chunk_id: c for c in deduped_bm25}

    raw_dense = {
        cid: (c.dense_score if c.dense_score is not None else c.score)
        for cid, c in dense_by_id.items()
    }
    raw_bm25 = {
        cid: (c.bm25_score if c.bm25_score is not None else c.score)
        for cid, c in bm25_by_id.items()
    }
    norm_dense = _min_max_normalize(raw_dense)
    norm_bm25 = _min_max_normalize(raw_bm25)

    fused: list[RetrievedChunk] = []
    all_ids = list(dict.fromkeys([*dense_by_id.keys(), *bm25_by_id.keys()]))
    for chunk_id in all_ids:
        combined = (
            d_weight * norm_dense.get(chunk_id, 0.0)
            + b_weight * norm_bm25.get(chunk_id, 0.0)
        ) / total_weight
        base = dense_by_id.get(chunk_id) or bm25_by_id[chunk_id]
        fused.append(
            replace(
                base,
                score=combined,
                retrieval_method="hybrid_weighted",
                dense_score=raw_dense.get(chunk_id),
                bm25_score=raw_bm25.get(chunk_id),
                rrf_score=None,
            )
        )

    return _sort_fused_chunks(fused)[:validated_top_k]


class HybridRetriever:
    """Combines dense `VectorRetriever` and lexical `BM25Retriever` with refusal safety."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
        bm25_weight: float = DEFAULT_BM25_WEIGHT,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = validate_int(rrf_k, "rrf_k", min_value=1)
        self.dense_weight = validate_finite_float(
            dense_weight, "dense_weight", min_value=0.0
        )
        self.bm25_weight = validate_finite_float(
            bm25_weight, "bm25_weight", min_value=0.0
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_FUSION_TOP_K,
        candidate_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        language: Optional[str] = None,
        document_id: Optional[str] = None,
        fusion_method: str = "rrf",
    ) -> RetrievalResponse:
        """Run dense + BM25 search and fuse ranks only after passing dense gating."""
        cleaned_query = require_non_empty_str(query, "query")
        validated_top_k = validate_int(top_k, "top_k", min_value=1)
        if fusion_method not in VALID_FUSION_METHODS:
            allowed = ", ".join(sorted(VALID_FUSION_METHODS))
            raise ValueError(
                f"'fusion_method' must be one of [{allowed}], got '{fusion_method}'."
            )

        resolved_candidate_k = (
            max(validated_top_k * 3, 15)
            if candidate_k is None
            else validate_int(candidate_k, "candidate_k", min_value=validated_top_k)
        )
        method_label = f"hybrid_{fusion_method}"

        # Resolve the dense Atlas cosine threshold up front without using RRF alone.
        raw_default_threshold = getattr(self.vector_retriever, "similarity_threshold", None)
        resolved_threshold: Optional[float] = (
            similarity_threshold
            if similarity_threshold is not None
            else (
                float(raw_default_threshold)
                if isinstance(raw_default_threshold, (int, float))
                and not isinstance(raw_default_threshold, bool)
                else None
            )
        )

        # Collect both dense and BM25 candidates before the final relevance decision
        # so both signals are measured and logged, while still gating strictly on
        # the Atlas dense cosine score (never on rank-based RRF scores alone).
        dense_response = self.vector_retriever.retrieve(
            cleaned_query,
            top_k=resolved_candidate_k,
            similarity_threshold=0.0,
            language=language,
            document_id=document_id,
        )
        bm25_results = self.bm25_retriever.retrieve(
            cleaned_query,
            top_k=resolved_candidate_k,
            document_id=document_id,
        )
        max_bm25 = max((c.score for c in bm25_results), default=0.0)

        effective_threshold = (
            resolved_threshold
            if resolved_threshold is not None
            else dense_response.threshold
        )
        is_refused = (
            dense_response.is_refused
            or not dense_response.results
            or dense_response.max_score < effective_threshold
        )
        if is_refused:
            refusal_message = dense_response.refusal_message or getattr(
                self.vector_retriever,
                "refusal_message",
                "not found in the documents",
            )
            logger.info(
                "retrieval method=%s refused=True max_dense=%.4f max_bm25=%.4f "
                "threshold=%.2f dense_hits=%d bm25_hits=%d",
                method_label,
                dense_response.max_score,
                max_bm25,
                effective_threshold,
                len(dense_response.results),
                len(bm25_results),
            )
            return RetrievalResponse(
                query=cleaned_query,
                results=[],
                max_score=dense_response.max_score,
                threshold=effective_threshold,
                is_refused=True,
                refusal_message=refusal_message,
                retrieval_method=method_label,
            )

        if fusion_method == "rrf":
            fused = reciprocal_rank_fusion(
                dense_response.results,
                bm25_results,
                rrf_k=self.rrf_k,
                dense_weight=self.dense_weight,
                bm25_weight=self.bm25_weight,
                top_k=validated_top_k,
            )
        else:
            fused = weighted_score_fusion(
                dense_response.results,
                bm25_results,
                dense_weight=self.dense_weight,
                bm25_weight=self.bm25_weight,
                top_k=validated_top_k,
            )

        logger.info(
            "retrieval method=%s refused=False max_dense=%.4f max_bm25=%.4f "
            "threshold=%.2f dense_hits=%d bm25_hits=%d returned=%d",
            method_label,
            dense_response.max_score,
            max_bm25,
            effective_threshold,
            len(dense_response.results),
            len(bm25_results),
            len(fused),
        )
        return RetrievalResponse(
            query=cleaned_query,
            results=fused,
            max_score=dense_response.max_score,
            threshold=effective_threshold,
            is_refused=False,
            refusal_message=None,
            retrieval_method=method_label,
        )
