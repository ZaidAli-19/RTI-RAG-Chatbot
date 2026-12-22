"""Offline schema validation tests for `data/evaluation/eval_dataset.json` (Story 7.1)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from src.ingestion.extractor import extract_all_sources
from src.ingestion.manifest import load_sources_manifest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATASET_PATH = _REPO_ROOT / "data" / "evaluation" / "eval_dataset.json"


class EvalDatasetSchemaTests(unittest.TestCase):
    """Validate Epic 7 dataset counts, schema fields, and corpus citations."""

    @classmethod
    def setUpClass(cls) -> None:
        with _DATASET_PATH.open("r", encoding="utf-8") as fh:
            cls.payload: dict[str, Any] = json.load(fh)
        cls.items: list[dict[str, Any]] = cls.payload["items"]
        bundles = extract_all_sources(load_sources_manifest())
        cls.sections_by_doc = {
            b.document.document_id: {s.section_number for s in b.sections}
            for b in bundles
        }

    def test_expected_counts_and_unique_ids(self) -> None:
        ids = [item["question_id"] for item in self.items]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate question_id found.")

        by_cat: dict[str, int] = {}
        for item in self.items:
            cat = item["category"]
            by_cat[cat] = by_cat.get(cat, 0) + 1

        self.assertEqual(by_cat.get("answerable"), 30)
        self.assertEqual(by_cat.get("unanswerable"), 10)
        self.assertGreaterEqual(by_cat.get("adversarial", 0), 5)

    def test_answerable_items_have_verified_corpus_citations(self) -> None:
        answerable = [item for item in self.items if item["category"] == "answerable"]
        all_known_sections = set().union(*self.sections_by_doc.values())
        hindi_count = 0

        for item in answerable:
            self.assertIn(item["language"], {"en", "hi"})
            if item["language"] == "hi":
                hindi_count += 1
            self.assertTrue(item["question"].strip())
            doc_id = item["expected_document_id"]
            self.assertIn(doc_id, self.sections_by_doc)
            self.assertTrue(item["expected_section_numbers"])
            for sec in item["expected_section_numbers"]:
                # Allow cross-document companion rule citations (e.g. Section 6 + Rule 3).
                self.assertIn(
                    sec,
                    all_known_sections,
                    f"Section '{sec}' missing from corpus ({item['question_id']}).",
                )

        self.assertGreaterEqual(hindi_count, 8)

    def test_unanswerable_and_adversarial_specify_expected_behavior(self) -> None:
        for item in self.items:
            if item["category"] in {"unanswerable", "adversarial"}:
                self.assertIn(item["language"], {"en", "hi"})
                self.assertTrue(item["question"].strip())
                self.assertTrue(item.get("expected_behavior"))


if __name__ == "__main__":
    unittest.main()
