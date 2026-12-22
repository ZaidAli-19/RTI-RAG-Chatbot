"""Offline unit tests for Story 6.2 deterministic RTI draft generator."""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from app.app import (
    build_app,
    handle_clear_rti_draft,
    handle_fee_status_change,
    handle_generate_rti_draft,
)
from app.rti_draft import (
    DRAFT_WATERMARK,
    DRAFT_WATERMARK_HI,
    FEE_STATUS_BPL,
    FEE_STATUS_FEE_PAYING,
    FEE_STATUS_LABEL_BPL,
    FEE_STATUS_LABEL_FEE_PAYING,
    RTIDraftInput,
    generate_rti_draft,
)
from src.llm.models import HINDI_DISCLAIMER_NOTE, MANDATORY_DISCLAIMER

_REPO_ROOT = Path(__file__).resolve().parent.parent
_HARDCODED_FEE_RE = re.compile(r"(?:₹|rs\.?|inr)\s*\d+", re.IGNORECASE)


def _sample_input(**overrides: object) -> RTIDraftInput:
    base: dict[str, object] = {
        "applicant_name": "Aarav Sharma",
        "applicant_address": "Flat 101, Example Residency, New Delhi - 110001",
        "applicant_contact": "aarav.example@invalid",
        "public_authority": "Example Municipal Corporation",
        "pio_address": "CPIO, Civic Centre, Example Road, New Delhi - 110002",
        "subject": "Road repair work details for Ward 12",
        "information_sought": (
            "1. Copy of approved work order.\n"
            "2. Actual completion date and inspection report."
        ),
        "period_covered": "01 Jan 2025 – 31 Dec 2025",
        "fee_status": FEE_STATUS_FEE_PAYING,
        "payment_details": "",
        "preferred_format": "Certified photocopies",
        "language": "en",
    }
    base.update(overrides)
    return RTIDraftInput(**base)  # type: ignore[arg-type]


class RTIDraftGenerationTests(unittest.TestCase):
    """Verify deterministic English & Hindi draft content, watermarks, and disclaimers."""

    def test_english_fee_paying_draft_contains_required_elements(self) -> None:
        draft = generate_rti_draft(_sample_input())
        self.assertTrue(draft.startswith(DRAFT_WATERMARK))
        self.assertEqual(draft.count(DRAFT_WATERMARK), 2)
        self.assertTrue(draft.endswith(f"{MANDATORY_DISCLAIMER}."))
        self.assertIn("Section 6(1) of the Right to Information Act, 2005", draft)
        self.assertIn("Aarav Sharma", draft)
        self.assertIn("Example Municipal Corporation", draft)
        self.assertIn("CPIO, Civic Centre", draft)
        self.assertIn("1. Copy of approved work order.", draft)
        self.assertIn("01 Jan 2025 – 31 Dec 2025", draft)
        self.assertIn("Certified photocopies", draft)
        self.assertIn("[INSERT PAYMENT DETAILS]", draft)
        self.assertIn("Pre-Submission Checklist:", draft)
        self.assertIsNone(_HARDCODED_FEE_RE.search(draft))

    def test_english_custom_payment_details_included(self) -> None:
        draft = generate_rti_draft(
            _sample_input(payment_details="IPO Receipt Ref #EXAMPLE-001")
        )
        self.assertIn("IPO Receipt Ref #EXAMPLE-001", draft)
        self.assertNotIn("[INSERT PAYMENT DETAILS]", draft)
        self.assertIsNone(_HARDCODED_FEE_RE.search(draft))

    def test_hindi_bpl_draft_contains_distinct_exemption_and_watermarks(self) -> None:
        draft = generate_rti_draft(
            _sample_input(language="hi", fee_status=FEE_STATUS_BPL)
        )
        self.assertTrue(draft.startswith(DRAFT_WATERMARK))
        self.assertEqual(draft.count(DRAFT_WATERMARK), 2)
        self.assertEqual(draft.count(DRAFT_WATERMARK_HI), 2)
        self.assertIn("Section 6(1)", draft)
        self.assertIn("Right to Information Act, 2005", draft)
        self.assertIn("BPL", draft)
        self.assertIn("छूट का दावा", draft)
        self.assertNotIn("[INSERT PAYMENT DETAILS]", draft)
        self.assertIn(HINDI_DISCLAIMER_NOTE, draft)
        self.assertTrue(draft.endswith(f"{MANDATORY_DISCLAIMER}."))
        self.assertIsNone(_HARDCODED_FEE_RE.search(draft))

    def test_fee_paying_and_bpl_wording_are_distinct(self) -> None:
        fee_draft = generate_rti_draft(_sample_input(fee_status=FEE_STATUS_FEE_PAYING))
        bpl_draft = generate_rti_draft(_sample_input(fee_status=FEE_STATUS_BPL))
        self.assertIn("Payment Details / Mode:", fee_draft)
        self.assertNotIn("Below Poverty Line (BPL)", fee_draft)
        self.assertIn("Below Poverty Line (BPL)", bpl_draft)
        self.assertNotIn("Payment Details / Mode:", bpl_draft)

    def test_accepts_ui_labels_for_language_and_fee_status(self) -> None:
        details = _sample_input(
            language="Hindi",
            fee_status=FEE_STATUS_LABEL_BPL,
        )
        self.assertEqual(details.language, "hi")
        self.assertEqual(details.fee_status, FEE_STATUS_BPL)

        fee_details = _sample_input(
            language="English",
            fee_status=FEE_STATUS_LABEL_FEE_PAYING,
        )
        self.assertEqual(fee_details.language, "en")
        self.assertEqual(fee_details.fee_status, FEE_STATUS_FEE_PAYING)


class RTIDraftValidationTests(unittest.TestCase):
    """Verify required field and enum validation produces clear ValueErrors."""

    def test_missing_required_fields_raise_clear_errors(self) -> None:
        required_cases = [
            ("applicant_name", "Applicant Name"),
            ("applicant_address", "Applicant Postal Address"),
            ("public_authority", "Public Authority Name"),
            ("pio_address", "PIO Designation / Office Address"),
            ("information_sought", "Specific Information Sought"),
        ]
        for field_name, expected_label in required_cases:
            with self.subTest(field=field_name):
                with self.assertRaises(ValueError) as ctx:
                    _sample_input(**{field_name: "   \n  "})
                self.assertIn(expected_label, str(ctx.exception))

    def test_invalid_language_and_fee_status_raise(self) -> None:
        with self.assertRaises(ValueError):
            _sample_input(language="French")
        with self.assertRaises(ValueError):
            _sample_input(fee_status="free_forever")


class RTIDraftNoRepoWriteAndUITests(unittest.TestCase):
    """Verify zero repo writes and clean Gradio tab integration."""

    def test_generation_writes_no_files_under_data_or_app(self) -> None:
        data_dir = _REPO_ROOT / "data"
        app_dir = _REPO_ROOT / "app"
        before_data = set(data_dir.rglob("*")) if data_dir.exists() else set()
        before_app = set(app_dir.rglob("*"))

        _ = generate_rti_draft(_sample_input(language="en"))
        _ = generate_rti_draft(_sample_input(language="hi", fee_status=FEE_STATUS_BPL))

        after_data = set(data_dir.rglob("*")) if data_dir.exists() else set()
        after_app = set(app_dir.rglob("*"))
        self.assertEqual(before_data, after_data)
        self.assertEqual(before_app, after_app)

    def test_ui_handler_exports_temp_txt_outside_repo(self) -> None:
        draft_text, file_path, status = handle_generate_rti_draft(
            "English",
            "Aarav Sharma",
            "Flat 101, Example Residency, New Delhi",
            "",
            "Example Authority",
            "CPIO, Example Office",
            "",
            "1. Copy of circular.",
            "",
            FEE_STATUS_LABEL_FEE_PAYING,
            "",
            "",
            write_file=True,
        )
        try:
            self.assertIn("Section 6(1)", draft_text)
            self.assertIn("Draft ready", status)
            self.assertIsNotNone(file_path)
            resolved = Path(file_path).resolve()  # type: ignore[arg-type]
            self.assertTrue(resolved.exists())
            self.assertNotIn(_REPO_ROOT.resolve(), resolved.parents)
            self.assertEqual(resolved.read_text(encoding="utf-8"), draft_text)
        finally:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)

    def test_ui_handler_reports_validation_errors_cleanly(self) -> None:
        draft_text, file_path, status = handle_generate_rti_draft(
            "English",
            "",
            "Address",
            "",
            "Authority",
            "PIO",
            "",
            "Info",
            "",
            FEE_STATUS_LABEL_FEE_PAYING,
            "",
            "",
            write_file=False,
        )
        self.assertEqual(draft_text, "")
        self.assertIsNone(file_path)
        self.assertIn("Applicant Name", status)

    def test_fee_status_toggle_and_clear(self) -> None:
        self.assertTrue(handle_fee_status_change(FEE_STATUS_LABEL_FEE_PAYING)["visible"])
        self.assertFalse(handle_fee_status_change(FEE_STATUS_LABEL_BPL)["visible"])
        cleared = handle_clear_rti_draft()
        self.assertEqual(len(cleared), 15)
        self.assertEqual(cleared[0], "English")

    def test_build_app_includes_both_tabs(self) -> None:
        demo = build_app(pipeline=MagicMock())
        config = demo.get_config_file()
        names = [
            str(comp.get("props", {}).get("label") or comp.get("props", {}).get("value") or "")
            for comp in config.get("components", [])
        ]
        self.assertIn("Ask Citizen Rights Guide", names)
        self.assertIn("Generate RTI Draft", names)


if __name__ == "__main__":
    unittest.main()
