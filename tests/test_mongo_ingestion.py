"""Unit tests for Story 2.3 Direct-to-Atlas idempotent ingestion."""

from __future__ import annotations

import subprocess
import sys
import unittest
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pymongo import ASCENDING, ReplaceOne

from src.ingestion import (
    INDEX_DOCUMENTS_ID,
    INDEX_SECTIONS_DOCUMENT_ID,
    INDEX_SECTIONS_ID,
    ExtractedDocument,
    ensure_ingestion_indexes,
    ingest,
    run_ingestion,
    upsert_extracted_document,
)
from src.models.legal_document import LegalDocument
from src.models.legal_section import LegalSection


@dataclass
class _FakeDeleteResult:
    deleted_count: int


class _FakeCollection:
    """In-memory stand-in for a PyMongo Collection supporting Story 2.3 ops."""

    def __init__(self, key_field: str) -> None:
        self.key_field = key_field
        self.rows: dict[str, dict[str, Any]] = {}
        self.indexes: list[dict[str, Any]] = []

    def create_index(self, keys: Any, *, unique: bool = False, name: str = "") -> str:
        self.indexes.append({"keys": keys, "unique": unique, "name": name})
        return name

    def replace_one(
        self, filter_doc: dict[str, Any], replacement: dict[str, Any], *, upsert: bool = False
    ) -> None:
        key = filter_doc[self.key_field]
        if key in self.rows or upsert:
            self.rows[key] = dict(replacement)

    def bulk_write(self, ops: list[ReplaceOne[dict[str, Any]]], *, ordered: bool = False) -> None:
        del ordered
        for op in ops:
            key = op._filter[self.key_field]
            self.rows[key] = dict(op._doc)

    def delete_many(self, filter_doc: dict[str, Any]) -> _FakeDeleteResult:
        doc_id = filter_doc.get("document_id")
        excluded = set(filter_doc.get("section_id", {}).get("$nin", []))
        to_delete = [
            key
            for key, row in self.rows.items()
            if row.get("document_id") == doc_id and row.get("section_id") not in excluded
        ]
        for key in to_delete:
            del self.rows[key]
        return _FakeDeleteResult(deleted_count=len(to_delete))

    def count_documents(self, filter_doc: dict[str, Any]) -> int:
        if not filter_doc:
            return len(self.rows)
        return sum(
            1
            for row in self.rows.values()
            if all(row.get(k) == v for k, v in filter_doc.items())
        )


def _sample_extracted(section_nums: list[int], *, content_suffix: str = "") -> ExtractedDocument:
    doc = LegalDocument(
        document_id="rti_act_2005",
        title="Right to Information Act, 2005",
        document_type="act",
        act_year=2005,
        source_url="https://www.indiacode.nic.in",
        source_name="India Code",
        download_date=datetime(2026, 12, 19),
        document_date=datetime(2025, 11, 18),
        reuse_permission="Public statutory text",
        language="en",
    )
    sections = [
        LegalSection(
            section_id=f"rti_act_2005__sec_{n}",
            document_id="rti_act_2005",
            section_number=f"Section {n}",
            section_title=f"Title {n}",
            content=f"Section {n} body{content_suffix}",
            page_number=n,
            language="en",
        )
        for n in section_nums
    ]
    return ExtractedDocument(
        document=doc,
        sections=sections,
        page_count=len(section_nums),
        category="rti",
        source_format="pdf",
    )


class MongoIngestionTests(unittest.TestCase):
    """Verify index setup, idempotent upserts, orphan cleanup, and dry-run safety."""

    def test_ensure_ingestion_indexes(self) -> None:
        docs_col = _FakeCollection("document_id")
        secs_col = _FakeCollection("section_id")

        ensure_ingestion_indexes(docs_col, secs_col)  # type: ignore[arg-type]

        self.assertEqual(
            docs_col.indexes,
            [
                {
                    "keys": [("document_id", ASCENDING)],
                    "unique": True,
                    "name": INDEX_DOCUMENTS_ID,
                }
            ],
        )
        self.assertEqual(
            secs_col.indexes,
            [
                {
                    "keys": [("section_id", ASCENDING)],
                    "unique": True,
                    "name": INDEX_SECTIONS_ID,
                },
                {
                    "keys": [("document_id", ASCENDING)],
                    "unique": False,
                    "name": INDEX_SECTIONS_DOCUMENT_ID,
                },
            ],
        )

    def test_upsert_is_idempotent_and_prunes_orphans(self) -> None:
        docs_col = _FakeCollection("document_id")
        secs_col = _FakeCollection("section_id")

        # Run 1: ingest sections 1, 2, 3.
        s1 = upsert_extracted_document(
            _sample_extracted([1, 2, 3]), docs_col, secs_col  # type: ignore[arg-type]
        )
        self.assertEqual(s1.sections_upserted, 3)
        self.assertEqual(s1.orphans_deleted, 0)
        self.assertEqual(docs_col.count_documents({}), 1)
        self.assertEqual(secs_col.count_documents({}), 3)

        # Run 2: repeat exact same extraction -> zero duplicates, zero orphans.
        s2 = upsert_extracted_document(
            _sample_extracted([1, 2, 3]), docs_col, secs_col  # type: ignore[arg-type]
        )
        self.assertEqual(s2.sections_upserted, 3)
        self.assertEqual(s2.orphans_deleted, 0)
        self.assertEqual(docs_col.count_documents({}), 1)
        self.assertEqual(secs_col.count_documents({}), 3)

        # Run 3: updated parser yields only sections 1 & 2 with updated text -> section 3 pruned.
        s3 = upsert_extracted_document(
            _sample_extracted([1, 2], content_suffix=" v2"),
            docs_col,  # type: ignore[arg-type]
            secs_col,  # type: ignore[arg-type]
        )
        self.assertEqual(s3.sections_upserted, 2)
        self.assertEqual(s3.orphans_deleted, 1)
        self.assertEqual(secs_col.count_documents({}), 2)
        self.assertIn("v2", secs_col.rows["rti_act_2005__sec_1"]["content"])
        self.assertNotIn("rti_act_2005__sec_3", secs_col.rows)

    def test_dry_run_makes_zero_db_calls(self) -> None:
        with patch("src.ingestion.ingest.verify_connection") as mock_verify:
            result = run_ingestion(dry_run=True)
            mock_verify.assert_not_called()

        self.assertTrue(result["dry_run"])
        self.assertEqual(result["documents_processed"], 5)
        self.assertEqual(result["sections_extracted"], 185)
        self.assertIsNone(result["collection_counts"])

    def test_run_ingestion_with_injected_collections_and_filter(self) -> None:
        docs_col = _FakeCollection("document_id")
        secs_col = _FakeCollection("section_id")

        first = run_ingestion(
            document_id="consumer_jurisdiction_rules_2021",
            documents_col=docs_col,  # type: ignore[arg-type]
            sections_col=secs_col,  # type: ignore[arg-type]
        )
        second = run_ingestion(
            document_id="consumer_jurisdiction_rules_2021",
            documents_col=docs_col,  # type: ignore[arg-type]
            sections_col=secs_col,  # type: ignore[arg-type]
        )

        self.assertFalse(first["dry_run"])
        self.assertEqual(first["collection_counts"], {"legal_documents": 1, "legal_sections": 5})
        self.assertEqual(second["collection_counts"], {"legal_documents": 1, "legal_sections": 5})

    def test_cli_dry_run_module_invocation(self) -> None:
        stdout = StringIO()
        with patch("sys.stdout", stdout):
            code = ingest.main(["--dry-run", "--document-id", "rti_rules_2012"])
        self.assertEqual(code, 0)
        self.assertIn("DRY RUN", stdout.getvalue())
        self.assertIn("rti_rules_2012", stdout.getvalue())

        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                "-m",
                "src.ingestion.ingest",
                "--dry-run",
                "--document-id",
                "consumer_jurisdiction_rules_2021",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("consumer_jurisdiction_rules_2021", proc.stdout)
        self.assertNotIn("RuntimeWarning", proc.stderr)


if __name__ == "__main__":
    unittest.main()
