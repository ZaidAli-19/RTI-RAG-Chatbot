"""Idempotent Voyage AI chunk-embedding pipeline persisted to MongoDB Atlas.

Reads `legal_sections` from MongoDB Atlas, runs `section_based` chunking ONLY
(enforced strictly — `fixed_500_100` stays in memory inside notebooks), embeds
chunk texts via Voyage AI, ensures indexes, and upserts into `document_chunks`
with stale orphan cleanup and `--dry-run` preview support.

Usage:
    python -m src.embeddings.embed_chunks --dry-run
    python -m src.embeddings.embed_chunks
    python -m src.embeddings.embed_chunks --document-id rti_act_2005 --force
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from pymongo import ASCENDING, ReplaceOne
from pymongo.collection import Collection

from src.database.mongodb_client import (
    MongoDBConnectionError,
    close_mongo_client,
    get_document_chunks_collection,
    get_legal_sections_collection,
    verify_connection,
)
from src.embeddings.voyage_client import (
    DEFAULT_VOYAGE_MODEL,
    VoyageEmbeddingClient,
    VoyageEmbeddingError,
)
from src.ingestion.chunking import (
    DEFAULT_MAX_TOKENS,
    STRATEGY_SECTION_BASED,
    assert_section_isolation,
    chunk_sections_section_based,
    estimate_tokens,
)
from src.models.document_chunk import DocumentChunk
from src.models.legal_section import LegalSection

INDEX_CHUNKS_ID: str = "uniq_chunk_id"
INDEX_CHUNKS_DOCUMENT_ID: str = "idx_chunks_document_id"
INDEX_CHUNKS_SECTION_ID: str = "idx_chunks_section_id"
INDEX_CHUNKS_STRATEGY: str = "idx_chunks_strategy"
INDEX_CHUNKS_LANGUAGE: str = "idx_chunks_language"


@dataclass(frozen=True)
class EmbeddingRunSummary:
    """Summary returned by `embed_and_store_chunks()`."""

    dry_run: bool
    model: str
    embedding_dimension: Optional[int]
    documents_processed: int
    sections_loaded: int
    chunks_generated: int
    chunks_embedded: int
    chunks_skipped: int
    chunks_upserted: int
    orphans_deleted: int
    estimated_tokens: int
    collection_count: Optional[int]


def ensure_chunk_indexes(chunks_col: Collection[dict[str, Any]]) -> None:
    """Ensure unique and metadata lookup indexes exist on `document_chunks`."""
    chunks_col.create_index(
        [("chunk_id", ASCENDING)], unique=True, name=INDEX_CHUNKS_ID
    )
    chunks_col.create_index(
        [("document_id", ASCENDING)], unique=False, name=INDEX_CHUNKS_DOCUMENT_ID
    )
    chunks_col.create_index(
        [("section_id", ASCENDING)], unique=False, name=INDEX_CHUNKS_SECTION_ID
    )
    chunks_col.create_index(
        [("chunking_strategy", ASCENDING)], unique=False, name=INDEX_CHUNKS_STRATEGY
    )
    chunks_col.create_index(
        [("language", ASCENDING)], unique=False, name=INDEX_CHUNKS_LANGUAGE
    )


def persist_section_based_chunks(
    chunks: Sequence[DocumentChunk],
    chunks_col: Collection[dict[str, Any]],
    *,
    processed_document_ids: Sequence[str],
) -> tuple[int, int]:
    """Upsert ONLY embedded `section_based` chunks and prune stale orphans.

    Returns:
        `(upserted_count, orphans_deleted)`
    """
    if not chunks:
        raise ValueError("Refusing to persist an empty chunk list.")

    expected_dim: Optional[int] = None
    active_ids_by_doc: dict[str, list[str]] = {doc_id: [] for doc_id in processed_document_ids}
    ops: list[ReplaceOne[dict[str, Any]]] = []

    for chunk in chunks:
        if chunk.chunking_strategy != STRATEGY_SECTION_BASED:
            raise ValueError(
                f"Refusing to persist chunk '{chunk.chunk_id}' with strategy "
                f"'{chunk.chunking_strategy}'. Only '{STRATEGY_SECTION_BASED}' "
                "chunks are stored in MongoDB Atlas."
            )
        if chunk.embedding is None:
            raise ValueError(
                f"Refusing to persist chunk '{chunk.chunk_id}' with null embedding."
            )
        if expected_dim is None:
            expected_dim = len(chunk.embedding)
        elif len(chunk.embedding) != expected_dim:
            raise ValueError(
                f"Inconsistent embedding dimension on '{chunk.chunk_id}': "
                f"expected {expected_dim}, got {len(chunk.embedding)}."
            )

        payload = chunk.to_dict()
        ops.append(ReplaceOne({"chunk_id": chunk.chunk_id}, payload, upsert=True))
        active_ids_by_doc.setdefault(chunk.document_id, []).append(chunk.chunk_id)

    chunks_col.bulk_write(ops, ordered=False)

    orphans_deleted = 0
    for doc_id, active_ids in active_ids_by_doc.items():
        result = chunks_col.delete_many(
            {
                "document_id": doc_id,
                "chunking_strategy": STRATEGY_SECTION_BASED,
                "chunk_id": {"$nin": active_ids},
            }
        )
        orphans_deleted += int(getattr(result, "deleted_count", 0))

    return len(ops), orphans_deleted


def _load_sections(
    sections_col: Collection[dict[str, Any]],
    *,
    document_id: Optional[str],
) -> list[LegalSection]:
    """Load and validate `LegalSection` records from MongoDB."""
    query: dict[str, Any] = {"document_id": document_id} if document_id else {}
    cursor = sections_col.find(query, {"_id": 0}).sort(
        [("document_id", ASCENDING), ("page_number", ASCENDING), ("section_id", ASCENDING)]
    )
    sections = [LegalSection.from_dict(row) for row in cursor]
    if not sections:
        scope = f" for document_id='{document_id}'" if document_id else ""
        raise ValueError(
            f"No legal_sections records found in MongoDB{scope}. "
            "Run Story 2.3 ingestion first."
        )
    return sections


def _load_existing_embeddings(
    chunks_col: Collection[dict[str, Any]],
    document_ids: Sequence[str],
) -> dict[str, tuple[str, list[float]]]:
    """Return `{chunk_id: (content, embedding)}` for existing embedded `section_based` chunks."""
    cursor = chunks_col.find(
        {
            "document_id": {"$in": list(document_ids)},
            "chunking_strategy": STRATEGY_SECTION_BASED,
            "embedding": {"$ne": None},
        },
        {"_id": 0, "chunk_id": 1, "content": 1, "embedding": 1},
    )
    existing: dict[str, tuple[str, list[float]]] = {}
    for row in cursor:
        emb = row.get("embedding")
        if isinstance(emb, list) and emb:
            existing[row["chunk_id"]] = (row["content"], emb)
    return existing


def embed_and_store_chunks(
    *,
    document_id: Optional[str] = None,
    model: str = DEFAULT_VOYAGE_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    batch_size: int = 32,
    batch_delay: float = 0.0,
    dry_run: bool = False,
    force: bool = False,
    sections_col: Optional[Collection[dict[str, Any]]] = None,
    chunks_col: Optional[Collection[dict[str, Any]]] = None,
    embedding_client: Optional[VoyageEmbeddingClient] = None,
    verify_db: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_fn: Optional[Callable[[str], None]] = None,
) -> EmbeddingRunSummary:
    """Chunk `legal_sections`, embed with Voyage AI, and upsert into `document_chunks`.

    Each newly embedded batch is persisted to MongoDB Atlas immediately so
    progress is preserved if a later batch hits a rate limit. Stale orphan
    cleanup runs only after every batch completes successfully.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("'batch_size' must be an integer >= 1.")
    if batch_delay < 0:
        raise ValueError("'batch_delay' must be >= 0.")

    opened_default_client = False
    try:
        if sections_col is None or (not dry_run and chunks_col is None):
            if verify_db:
                verify_connection()
            opened_default_client = True
            secs_collection = sections_col or get_legal_sections_collection()
            chks_collection = chunks_col if dry_run else (chunks_col or get_document_chunks_collection())
        else:
            secs_collection = sections_col
            chks_collection = chunks_col

        sections = _load_sections(secs_collection, document_id=document_id)
        doc_ids = list(dict.fromkeys(sec.document_id for sec in sections))

        chunks = chunk_sections_section_based(sections, max_tokens=max_tokens)
        assert_section_isolation(chunks, sections)

        est_tokens = sum(estimate_tokens(c.content) for c in chunks)

        if dry_run:
            return EmbeddingRunSummary(
                dry_run=True,
                model=model,
                embedding_dimension=None,
                documents_processed=len(doc_ids),
                sections_loaded=len(sections),
                chunks_generated=len(chunks),
                chunks_embedded=0,
                chunks_skipped=0,
                chunks_upserted=0,
                orphans_deleted=0,
                estimated_tokens=est_tokens,
                collection_count=None,
            )

        assert chks_collection is not None
        ensure_chunk_indexes(chks_collection)

        existing = {} if force else _load_existing_embeddings(chks_collection, doc_ids)
        to_embed: list[DocumentChunk] = []
        skipped = 0
        for chunk in chunks:
            cached = existing.get(chunk.chunk_id)
            if cached is not None and cached[0] == chunk.content:
                chunk.embedding = list(cached[1])
                skipped += 1
            else:
                to_embed.append(chunk)

        dim: Optional[int] = None
        embedded_count = 0
        if to_embed:
            client = embedding_client or VoyageEmbeddingClient(model=model)
            total_batches = (len(to_embed) + batch_size - 1) // batch_size

            for batch_idx, start in enumerate(range(0, len(to_embed), batch_size)):
                batch_chunks = to_embed[start : start + batch_size]
                batch_texts = [c.content for c in batch_chunks]
                vectors = client.embed_documents(batch_texts, batch_size=len(batch_texts))
                if len(vectors) != len(batch_chunks):
                    raise VoyageEmbeddingError(
                        f"Embedding count mismatch in batch {batch_idx}: "
                        f"sent {len(batch_chunks)} chunk(s), received {len(vectors)} vector(s)."
                    )
                for chunk, vec in zip(batch_chunks, vectors):
                    chunk.embedding = vec
                dim = client.embedding_dimension

                # Validate and checkpoint this batch immediately in MongoDB Atlas.
                batch_ops: list[ReplaceOne[dict[str, Any]]] = []
                for chunk in batch_chunks:
                    if chunk.chunking_strategy != STRATEGY_SECTION_BASED:
                        raise ValueError(
                            f"Refusing to persist non-{STRATEGY_SECTION_BASED} chunk '{chunk.chunk_id}'."
                        )
                    validated = DocumentChunk.from_dict(chunk.to_dict())
                    batch_ops.append(
                        ReplaceOne({"chunk_id": validated.chunk_id}, validated.to_dict(), upsert=True)
                    )
                chks_collection.bulk_write(batch_ops, ordered=False)
                embedded_count += len(batch_chunks)

                if progress_fn is not None:
                    progress_fn(
                        f"  [batch {batch_idx + 1}/{total_batches}] "
                        f"embedded & saved {len(batch_chunks)} chunk(s) "
                        f"(dim={dim}, total saved={embedded_count}/{len(to_embed)})"
                    )

                if batch_delay > 0 and batch_idx + 1 < total_batches:
                    sleep_fn(batch_delay)
        elif chunks and chunks[0].embedding is not None:
            dim = len(chunks[0].embedding)

        # Re-validate all chunks and prune stale orphans only after every batch succeeded.
        validated_chunks = [DocumentChunk.from_dict(c.to_dict()) for c in chunks]
        upserted, orphans_deleted = persist_section_based_chunks(
            validated_chunks,
            chks_collection,
            processed_document_ids=doc_ids,
        )
        final_count = int(chks_collection.count_documents({}))

        return EmbeddingRunSummary(
            dry_run=False,
            model=model,
            embedding_dimension=dim,
            documents_processed=len(doc_ids),
            sections_loaded=len(sections),
            chunks_generated=len(chunks),
            chunks_embedded=embedded_count,
            chunks_skipped=skipped,
            chunks_upserted=upserted,
            orphans_deleted=orphans_deleted,
            estimated_tokens=est_tokens,
            collection_count=final_count,
        )
    finally:
        if opened_default_client:
            close_mongo_client()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.embeddings.embed_chunks",
        description=(
            "Generate Voyage AI embeddings for section_based chunks from "
            "MongoDB Atlas legal_sections and upsert into document_chunks."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview chunk count and token estimate without calling Voyage AI or writing to MongoDB.",
    )
    parser.add_argument(
        "--document-id",
        default=None,
        help="Optional single document_id to process.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_VOYAGE_MODEL,
        help=f"Voyage AI embedding model name (default: {DEFAULT_VOYAGE_MODEL}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Estimated token ceiling for section_based chunking (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of chunks per Voyage AI embedding batch (default: 32).",
    )
    parser.add_argument(
        "--batch-delay",
        type=float,
        default=0.0,
        help="Seconds to wait between batches (e.g., 22 for free-tier 3 RPM limits).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed all chunks even if matching content already has stored embeddings.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for embedding and persisting `section_based` chunks."""
    args = _build_arg_parser().parse_args(argv)
    try:
        summary = embed_and_store_chunks(
            document_id=args.document_id,
            model=args.model,
            max_tokens=args.max_tokens,
            batch_size=args.batch_size,
            batch_delay=args.batch_delay,
            dry_run=args.dry_run,
            force=args.force,
            progress_fn=lambda msg: print(msg, flush=True),
        )
    except (ValueError, MongoDBConnectionError, VoyageEmbeddingError) as exc:
        print(f"Embedding pipeline failed: {exc}", file=sys.stderr)
        return 1

    mode = "DRY RUN" if summary.dry_run else "EMBEDDING COMPLETE"
    print(f"=== {mode} ===")
    print(f"  model              : {summary.model}")
    if summary.embedding_dimension is not None:
        print(f"  embedding_dimension: {summary.embedding_dimension}")
    print(f"  documents_processed: {summary.documents_processed}")
    print(f"  sections_loaded    : {summary.sections_loaded}")
    print(f"  chunks_generated   : {summary.chunks_generated}")
    print(f"  estimated_tokens   : {summary.estimated_tokens}")
    if not summary.dry_run:
        print(f"  chunks_embedded    : {summary.chunks_embedded}")
        print(f"  chunks_skipped     : {summary.chunks_skipped}")
        print(f"  chunks_upserted    : {summary.chunks_upserted}")
        print(f"  orphans_deleted    : {summary.orphans_deleted}")
        print(f"  document_chunks    : {summary.collection_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
