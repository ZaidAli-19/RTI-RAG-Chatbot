"""Dense vector, BM25, and hybrid retrieval modules (Epic 4)."""

from src.retrieval.bm25_retriever import BM25Retriever, tokenize_legal_text
from src.retrieval.hybrid_retriever import (
    DEFAULT_BM25_WEIGHT,
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_FUSION_TOP_K,
    DEFAULT_RRF_K,
    HybridRetriever,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from src.retrieval.models import RetrievalResponse, RetrievedChunk
from src.retrieval.vector_retriever import (
    DEFAULT_CHUNKING_STRATEGY,
    DEFAULT_REFUSAL_MESSAGE,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_VECTOR_INDEX_NAME,
    VectorRetriever,
    build_vector_search_pipeline,
    hydrate_parent_metadata,
)

__all__ = [
    "BM25Retriever",
    "DEFAULT_BM25_WEIGHT",
    "DEFAULT_CHUNKING_STRATEGY",
    "DEFAULT_DENSE_WEIGHT",
    "DEFAULT_FUSION_TOP_K",
    "DEFAULT_REFUSAL_MESSAGE",
    "DEFAULT_RRF_K",
    "DEFAULT_SIMILARITY_THRESHOLD",
    "DEFAULT_VECTOR_INDEX_NAME",
    "HybridRetriever",
    "RetrievalResponse",
    "RetrievedChunk",
    "VectorRetriever",
    "build_vector_search_pipeline",
    "hydrate_parent_metadata",
    "reciprocal_rank_fusion",
    "tokenize_legal_text",
    "weighted_score_fusion",
]
