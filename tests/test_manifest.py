"""Unit tests for `src.ingestion.manifest` and `src.ingestion` exports."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any

import src.ingestion as ingestion_pkg
from src.ingestion import manifest as manifest_mod
from src.models.legal_document import LegalDocument


def _make_entry(**overrides: Any) -> dict[str, Any]:
    """Return a valid manifest dictionary for testing."""
    entry: dict[str, Any] = {
        "document_id": "rti_act_2005",
        "category": "rti",
        "title": "Right to Information Act, 2005",
        "document_type": "act",
        "act_year": 2005,
        "source_url": "https://www.indiacode.nic.in",
        "source_name": "India Code (Ministry of Law and Justice, Govt. of India)",
        "download_date": "2026-12-19",
        "document_date": "2025-11-18",
        "reuse_permission": "Public statutory text — Government of India",
        "language": "en",
        "source_format": "pdf",
        "local_path": "rti/rti_act_2005.pdf",
    }
    entry.update(overrides)
    return entry


class ManifestTests(unittest.TestCase):
    """Verify manifest parsing, validation, path safety, and model conversion."""

    def _write_manifest(self, root: Path, payload: Any) -> Path:
        manifest_path = root / "sources_manifest.json"
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        return manifest_path

    def _touch(self, root: Path, relative_path: str) -> Path:
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"%PDF-1.4 mock")
        return target

    def test_package_exports(self) -> None:
        expected = {
            "DEFAULT_MANIFEST_FILENAME",
            "VALID_CATEGORIES",
            "VALID_DOCUMENT_TYPES",
            "VALID_SOURCE_FORMATS",
            "SourceEntry",
            "load_sources_manifest",
        }
        self.assertTrue(expected.issubset(set(ingestion_pkg.__all__)))
        for name in expected:
            self.assertIs(getattr(ingestion_pkg, name), getattr(manifest_mod, name))

    def test_valid_array_and_legal_document_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            self._touch(raw_dir, "rti/rti_act_2005.pdf")
            self._touch(raw_dir, "consumer/consumer_protection_act_2019.pdf")

            manifest_path = self._write_manifest(
                raw_dir,
                [
                    _make_entry(),
                    _make_entry(
                        document_id="consumer_protection_act_2019",
                        category="consumer",
                        title="Consumer Protection Act, 2019",
                        act_year=2019,
                        document_date="2026-09-01",
                        local_path="consumer/consumer_protection_act_2019.pdf",
                    ),
                ],
            )

            entries = manifest_mod.load_sources_manifest(
                manifest_path, verify_files=True, raw_dir=raw_dir
            )
            self.assertEqual(len(entries), 2)

            doc = entries[0].to_legal_document()
            self.assertIsInstance(doc, LegalDocument)
            self.assertEqual(doc.document_id, "rti_act_2005")
            self.assertEqual(doc.title, "Right to Information Act, 2005")
            self.assertEqual(doc.document_type, "act")
            self.assertEqual(doc.act_year, 2005)
            self.assertEqual(doc.download_date, datetime(2026, 12, 19))
            self.assertEqual(doc.document_date, datetime(2025, 11, 18))
            self.assertEqual(doc.language, "en")
            self.assertEqual(
                doc.reuse_permission,
                "Public statutory text — Government of India",
            )
            self.assertEqual(
                entries[0].resolve_local_path(raw_dir=raw_dir),
                (raw_dir / "rti/rti_act_2005.pdf").resolve(),
            )

    def test_valid_object_wrapper_with_live_html_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            manifest_path = self._write_manifest(
                raw_dir,
                {
                    "sources": [
                        _make_entry(
                            document_id="rti_faq_guidance",
                            document_type="guidance",
                            act_year=None,
                            document_date=None,
                            source_format="html",
                            local_path=None,
                            source_url="https://rtionline.gov.in/faq.php",
                        )
                    ]
                },
            )

            entries = manifest_mod.load_sources_manifest(
                manifest_path, verify_files=True, raw_dir=raw_dir
            )
            self.assertEqual(len(entries), 1)
            self.assertIsNone(entries[0].local_path)
            self.assertIsNone(entries[0].resolve_local_path(raw_dir=raw_dir))
            doc = entries[0].to_legal_document()
            self.assertIsNone(doc.act_year)
            self.assertIsNone(doc.document_date)

    def test_duplicate_document_id_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            manifest_path = self._write_manifest(
                raw_dir,
                [_make_entry(), _make_entry()],
            )
            with self.assertRaises(ValueError) as ctx:
                manifest_mod.load_sources_manifest(
                    manifest_path, verify_files=False, raw_dir=raw_dir
                )
            self.assertIn("Duplicate document_id", str(ctx.exception))

    def test_invalid_enums_and_fields_raise_value_error(self) -> None:
        bad_cases = [
            ("category", "tax", "category"),
            ("document_type", "circular", "document_type"),
            ("source_format", "docx", "source_format"),
            ("source_url", "ftp://example.com/file.pdf", "source_url"),
            ("download_date", "not-a-date", "download_date"),
            ("document_date", "2026-99-99", "document_date"),
            ("act_year", 1500, "act_year"),
            ("local_path", None, "local_path"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            for field, bad_value, expected_msg in bad_cases:
                with self.subTest(field=field, bad_value=bad_value):
                    manifest_path = self._write_manifest(
                        raw_dir, [_make_entry(**{field: bad_value})]
                    )
                    with self.assertRaises(ValueError) as ctx:
                        manifest_mod.load_sources_manifest(
                            manifest_path, verify_files=False, raw_dir=raw_dir
                        )
                    self.assertIn(expected_msg, str(ctx.exception))

    def test_missing_required_keys_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            entry = _make_entry()
            del entry["source_url"]
            del entry["language"]
            manifest_path = self._write_manifest(raw_dir, [entry])
            with self.assertRaises(ValueError) as ctx:
                manifest_mod.load_sources_manifest(
                    manifest_path, verify_files=False, raw_dir=raw_dir
                )
            message = str(ctx.exception)
            self.assertIn("source_url", message)
            self.assertIn("language", message)

    def test_path_traversal_and_absolute_paths_rejected(self) -> None:
        unsafe_paths = [
            "../secret.pdf",
            "rti/../../outside.pdf",
            "rti\\..\\..\\outside.pdf",
            "/etc/passwd",
            "C:\\Windows\\System32\\config.pdf",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            for unsafe in unsafe_paths:
                with self.subTest(local_path=unsafe):
                    manifest_path = self._write_manifest(
                        raw_dir, [_make_entry(local_path=unsafe)]
                    )
                    with self.assertRaises(ValueError) as ctx:
                        manifest_mod.load_sources_manifest(
                            manifest_path, verify_files=False, raw_dir=raw_dir
                        )
                    self.assertIn("local_path", str(ctx.exception))

    def test_missing_raw_files_reported_when_verify_files_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            manifest_path = self._write_manifest(
                raw_dir,
                [
                    _make_entry(
                        document_id="rti_act_2005",
                        local_path="rti/missing_rti.pdf",
                    ),
                    _make_entry(
                        document_id="consumer_protection_act_2019",
                        category="consumer",
                        local_path="consumer/missing_cpa.pdf",
                    ),
                ],
            )
            with self.assertRaises(FileNotFoundError) as ctx:
                manifest_mod.load_sources_manifest(
                    manifest_path, verify_files=True, raw_dir=raw_dir
                )
            message = str(ctx.exception)
            self.assertIn("rti_act_2005", message)
            self.assertIn("consumer_protection_act_2019", message)

            # Should succeed when file existence verification is skipped.
            entries = manifest_mod.load_sources_manifest(
                manifest_path, verify_files=False, raw_dir=raw_dir
            )
            self.assertEqual(len(entries), 2)

    def test_missing_or_malformed_manifest_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                manifest_mod.load_sources_manifest(
                    raw_dir / "does_not_exist.json", raw_dir=raw_dir
                )

            bad_json = raw_dir / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                manifest_mod.load_sources_manifest(bad_json, raw_dir=raw_dir)

            empty_list = self._write_manifest(raw_dir, [])
            with self.assertRaises(ValueError):
                manifest_mod.load_sources_manifest(empty_list, raw_dir=raw_dir)

            non_dict_entry = self._write_manifest(raw_dir, ["not-an-object"])
            with self.assertRaises(ValueError):
                manifest_mod.load_sources_manifest(non_dict_entry, raw_dir=raw_dir)

    def test_repo_manifest_loads_and_verifies_raw_pdfs(self) -> None:
        entries = manifest_mod.load_sources_manifest(verify_files=True)
        ids = [entry.document_id for entry in entries]
        self.assertIn("rti_act_2005", ids)
        self.assertIn("consumer_protection_act_2019", ids)
        for entry in entries:
            doc = entry.to_legal_document()
            self.assertIsInstance(doc, LegalDocument)


if __name__ == "__main__":
    unittest.main()
