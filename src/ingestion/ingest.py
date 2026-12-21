"""Direct-to-Atlas idempotent ingestion CLI for Citizen Rights Guide.

Reads `data/raw/sources_manifest.json`, extracts statutory Acts and Rules PDFs
in memory (no `data/processed/*.json` files on disk), ensures unique indexes,
and upserts `LegalDocument` and `LegalSection` records directly into MongoDB
Atlas (`legal_documents`, `legal_sections`).

Usage:
    python -m src.ingestion.ingest --dry-run
    python -m src.ingestion.ingest
    python -m src.ingestion.ingest --document-id rti_act_2005
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from pymongo import ASCENDING, ReplaceOne
from pymongo.collection import Collection

from src.database.mongodb_client import (
    MongoDBConnectionError,
    close_mongo_client,
    get_legal_documents_collection,
    get_legal_sections_collection,
    verify_connection,
)
from src.ingestion.extractor import ExtractedDocument, extract_all_sources
from src.ingestion.manifest import load_sources_manifest
from src.ingestion.pdf_extractor import assert_no_devanagari

INDEX_DOCUMENTS_ID: str = "uniq_document_id"
INDEX_SECTIONS_ID: str = "uniq_section_id"
INDEX_SECTIONS_DOCUMENT_ID: str = "idx_sections_document_id"


@dataclass(frozen=True)
class IngestionSummary:
    """Per-document extraction and upsert summary."""

    document_id: str
    category: str
    document_type: str
    page_count: int
    section_count: int
    sections_upserted: int = 0
    orphans_deleted: int = 0


def ensure_ingestion_indexes(
    documents_col: Collection[dict[str, Any]],
    sections_col: Collection[dict[str, Any]],
) -> None:
    """Ensure unique and lookup indexes exist on `legal_documents` and `legal_sections`."""
    documents_col.create_index(
        [("document_id", ASCENDING)],
        unique=True,
        name=INDEX_DOCUMENTS_ID,
    )
    sections_col.create_index(
        [("section_id", ASCENDING)],
        unique=True,
        name=INDEX_SECTIONS_ID,
    )
    sections_col.create_index(
        [("document_id", ASCENDING)],
        unique=False,
        name=INDEX_SECTIONS_DOCUMENT_ID,
    )


def upsert_extracted_document(
    extracted: ExtractedDocument,
    documents_col: Collection[dict[str, Any]],
    sections_col: Collection[dict[str, Any]],
) -> IngestionSummary:
    """Idempotently upsert one `ExtractedDocument` and prune orphaned sections."""
    document = extracted.document
    doc_id = document.document_id

    if not extracted.sections:
        raise ValueError(
            f"Refusing to ingest document '{doc_id}' with zero extracted sections."
        )

    # Defense-in-depth language check before persisting English records.
    if document.language.lower() == "en":
        for sec in extracted.sections:
            assert_no_devanagari(sec.content, label=sec.section_id)
            if sec.section_title:
                assert_no_devanagari(sec.section_title, label=sec.section_id)

    documents_col.replace_one(
        {"document_id": doc_id},
        document.to_dict(),
        upsert=True,
    )

    section_ops: list[ReplaceOne[dict[str, Any]]] = []
    section_ids: list[str] = []
    for section in extracted.sections:
        if section.document_id != doc_id:
            raise ValueError(
                f"Section '{section.section_id}' has document_id "
                f"'{section.document_id}', expected '{doc_id}'."
            )
        section_ids.append(section.section_id)
        section_ops.append(
            ReplaceOne(
                {"section_id": section.section_id},
                section.to_dict(),
                upsert=True,
            )
        )

    sections_col.bulk_write(section_ops, ordered=False)

    cleanup_result = sections_col.delete_many(
        {
            "document_id": doc_id,
            "section_id": {"$nin": section_ids},
        }
    )
    orphans_deleted = int(getattr(cleanup_result, "deleted_count", 0))

    return IngestionSummary(
        document_id=doc_id,
        category=extracted.category,
        document_type=document.document_type,
        page_count=extracted.page_count,
        section_count=extracted.section_count,
        sections_upserted=len(section_ids),
        orphans_deleted=orphans_deleted,
    )


def run_ingestion(
    manifest_path: Path | None = None,
    *,
    document_id: Optional[str] = None,
    dry_run: bool = False,
    raw_dir: Path | None = None,
    documents_col: Optional[Collection[dict[str, Any]]] = None,
    sections_col: Optional[Collection[dict[str, Any]]] = None,
    verify_db: bool = True,
) -> dict[str, Any]:
    """Run manifest validation, in-memory extraction, and optional Atlas upsert."""
    entries = load_sources_manifest(
        manifest_path=manifest_path,
        verify_files=True,
        raw_dir=raw_dir,
    )
    extracted_docs = extract_all_sources(
        entries,
        document_id=document_id,
        raw_dir=raw_dir,
    )

    if dry_run:
        summaries = [
            IngestionSummary(
                document_id=doc.document.document_id,
                category=doc.category,
                document_type=doc.document.document_type,
                page_count=doc.page_count,
                section_count=doc.section_count,
            )
            for doc in extracted_docs
        ]
        return {
            "dry_run": True,
            "documents_processed": len(summaries),
            "sections_extracted": sum(s.section_count for s in summaries),
            "summaries": summaries,
            "collection_counts": None,
        }

    opened_default_client = False
    try:
        if documents_col is None or sections_col is None:
            if verify_db:
                verify_connection()
            opened_default_client = True
            docs_collection = documents_col or get_legal_documents_collection()
            secs_collection = sections_col or get_legal_sections_collection()
        else:
            docs_collection = documents_col
            secs_collection = sections_col

        ensure_ingestion_indexes(docs_collection, secs_collection)

        summaries = [
            upsert_extracted_document(doc, docs_collection, secs_collection)
            for doc in extracted_docs
        ]

        counts = {
            "legal_documents": int(docs_collection.count_documents({})),
            "legal_sections": int(secs_collection.count_documents({})),
        }

        return {
            "dry_run": False,
            "documents_processed": len(summaries),
            "sections_extracted": sum(s.section_count for s in summaries),
            "summaries": summaries,
            "collection_counts": counts,
        }
    finally:
        if opened_default_client:
            close_mongo_client()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.ingestion.ingest",
        description=(
            "Extract official RTI and Consumer Protection PDFs in memory "
            "and upsert them directly into MongoDB Atlas."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest and extract documents in memory without writing to MongoDB.",
    )
    parser.add_argument(
        "--document-id",
        default=None,
        help="Optional single document_id from sources_manifest.json to process.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional override path to sources_manifest.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for Direct-to-Atlas ingestion."""
    args = _build_arg_parser().parse_args(argv)
    try:
        result = run_ingestion(
            manifest_path=args.manifest,
            document_id=args.document_id,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError, MongoDBConnectionError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    mode = "DRY RUN" if result["dry_run"] else "INGESTION COMPLETE"
    print(f"=== {mode} ===")
    for summary in result["summaries"]:
        if result["dry_run"]:
            print(
                f"  - {summary.document_id} ({summary.category}/{summary.document_type}): "
                f"{summary.page_count} pages -> {summary.section_count} sections"
            )
        else:
            print(
                f"  - {summary.document_id} ({summary.category}/{summary.document_type}): "
                f"{summary.page_count} pages -> {summary.sections_upserted} upserted, "
                f"{summary.orphans_deleted} orphans deleted"
            )

    print(
        f"Total extracted: {result['documents_processed']} document(s), "
        f"{result['sections_extracted']} section(s)."
    )
    if result["collection_counts"] is not None:
        counts = result["collection_counts"]
        print(
            "MongoDB Atlas counts: "
            f"legal_documents={counts['legal_documents']}, "
            f"legal_sections={counts['legal_sections']}."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
