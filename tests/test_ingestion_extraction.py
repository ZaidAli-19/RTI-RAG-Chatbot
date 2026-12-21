"""Unit tests for Story 2.2 PDF, HTML, section parsing, and in-memory extraction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import src.ingestion as ingestion_pkg
from src.ingestion import (
    PageText,
    SourceEntry,
    WebSectionBlock,
    clean_page_text,
    extract_all_sources,
    extract_html_blocks,
    extract_pdf_pages,
    extract_source,
    extract_webpage_blocks,
    load_sources_manifest,
    make_section_id,
    parse_act_pages,
    parse_guidance_blocks,
    strip_amendment_markers,
)
from src.models.legal_document import LegalDocument
from src.models.legal_section import LegalSection


class _FakePdfPage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _FakePdfReader:
    def __init__(self, pages: list[str], *, is_encrypted: bool = False) -> None:
        self.pages = [_FakePdfPage(p) for p in pages]
        self.is_encrypted = is_encrypted


class PdfExtractorTests(unittest.TestCase):
    """Verify PDF page cleaning, watermark/footnote stripping, and error guards."""

    def test_clean_page_strips_page_num_watermark_and_footnotes_preserves_numbers(self) -> None:
        raw = (
            "5 \n"
            "1. Short title, extent and commencement.—(1) This Act extends to India 1***.\n"
            "(2) Response must be sent within 30 days or 48 hours for Rs. 10 fee.\n"
            " \n"
            "1. The words \"except Jammu and Kashmir\" omitted by Act 34 of 2019 (w.e.f. 31-10-2019).\n"
            "IndiaCode"
        )
        cleaned = clean_page_text(raw, 5)
        self.assertNotIn("IndiaCode", cleaned)
        self.assertNotIn("Act 34 of 2019", cleaned)
        self.assertFalse(cleaned.startswith("5\n"))
        self.assertIn("30 days", cleaned)
        self.assertIn("48 hours", cleaned)
        self.assertIn("Rs. 10", cleaned)

    def test_extract_pdf_pages_strips_repeated_running_header(self) -> None:
        reader = _FakePdfReader(
            [
                "1\nSAMPLE ACT HEADER\nFirst page body text.\nIndiaCode",
                "2\nSAMPLE ACT HEADER\nSecond page body text.\nIndiaCode",
                "3\nSAMPLE ACT HEADER\nThird page body text.\nIndiaCode",
            ]
        )
        pages = extract_pdf_pages("dummy.pdf", reader=reader)
        self.assertEqual([p.page_number for p in pages], [1, 2, 3])
        for page in pages:
            self.assertNotIn("SAMPLE ACT HEADER", page.text)
            self.assertNotIn("IndiaCode", page.text)
        self.assertIn("First page body text.", pages[0].text)

    def test_extract_pdf_pages_rejects_encrypted_and_empty_pdfs(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            extract_pdf_pages("locked.pdf", reader=_FakePdfReader(["secret"], is_encrypted=True))
        self.assertIn("encrypted", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            extract_pdf_pages("scanned.pdf", reader=_FakePdfReader(["   ", "IndiaCode"]))
        self.assertIn("zero extractable text", str(ctx.exception))

        with self.assertRaises(FileNotFoundError):
            extract_pdf_pages(Path("does_not_exist_12345.pdf"))


class WebExtractorTests(unittest.TestCase):
    """Verify HTML boilerplate removal, heading blocks, lists, tables, and HTTP fetch."""

    def test_extract_html_blocks_strips_boilerplate_and_preserves_structure(self) -> None:
        html = """
        <html>
          <head><title>RTI FAQ</title><script>alert(1)</script><style>body{}</style></head>
          <body>
            <header><nav><a href="/">Home</a></nav></header>
            <main>
              <h1>How to File an RTI</h1>
              <p>Submit an application with a fee of Rs. 10.</p>
              <ul>
                <li>State your question clearly.</li>
                <li>Provide contact details.</li>
              </ul>
              <h2>Timelines</h2>
              <table>
                <tr><th>Request Type</th><th>Limit</th></tr>
                <tr><td>Normal</td><td>30 days</td></tr>
                <tr><td>Life or Liberty</td><td>48 hours</td></tr>
              </table>
            </main>
            <aside>Sidebar ads</aside>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        """
        blocks = extract_html_blocks(html)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].heading, "How to File an RTI")
        self.assertEqual(blocks[0].level, 1)
        self.assertIn("Rs. 10", blocks[0].text)
        self.assertIn("- State your question clearly.", blocks[0].text)
        self.assertEqual(blocks[1].heading, "Timelines")
        self.assertIn("Normal | 30 days", blocks[1].text)
        self.assertIn("Life or Liberty | 48 hours", blocks[1].text)

        all_text = " ".join(b.text for b in blocks)
        for noise in ("alert(1)", "Home", "Sidebar ads", "Copyright 2026"):
            self.assertNotIn(noise, all_text)

    def test_extract_webpage_blocks_local_file_and_mock_http(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html_path = Path(tmp) / "faq.html"
            html_path.write_text("<h2>Fee</h2><p>Pay Rs. 10 online.</p>", encoding="utf-8")
            blocks = extract_webpage_blocks(local_path=html_path)
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0].heading, "Fee")

        mock_response = MagicMock()
        mock_response.text = "<h2>Appeal</h2><p>File within 30 days.</p>"
        mock_response.raise_for_status.return_value = None
        mock_session = MagicMock()
        mock_session.get.return_value = mock_response

        blocks = extract_webpage_blocks(
            source_url="https://example.gov.in/rti-faq",
            session=mock_session,
        )
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].heading, "Appeal")
        mock_session.get.assert_called_once()
        _, kwargs = mock_session.get.call_args
        self.assertIn("User-Agent", kwargs["headers"])
        self.assertGreater(kwargs["timeout"], 0)

    def test_extract_html_blocks_rejects_empty_html(self) -> None:
        with self.assertRaises(ValueError):
            extract_html_blocks("   ")
        with self.assertRaises(ValueError):
            extract_html_blocks("<nav>Only nav</nav><script>x()</script>")


class SectionParserTests(unittest.TestCase):
    """Verify TOC skipping, cross-reference safety, alphanumeric sections, and schedules."""

    def test_parse_act_pages_skips_toc_objects_and_handles_edge_cases(self) -> None:
        pages = [
            PageText(
                page_number=1,
                text=(
                    "ARRANGEMENT OF SECTIONS\n"
                    "1. Short title\n"
                    "2. Definitions\n"
                    "2A. Inserted clause\n"
                    "6. Request for information\n"
                ),
            ),
            PageText(
                page_number=2,
                text=(
                    "BE it enacted by Parliament in the Seventieth Year of the Republic of India as follows:—\n"
                    "CHAPTER I\n"
                    "PRELIMINARY\n"
                    "1. Short title.—(1) This Act extends to India 1***.\n"
                    "2. Definitions.—In this Act, \"fee\" means Rs. 10.\n"
                    "2A. Special digital\n"
                    "request procedure.—(1) A citizen may apply under section 6 online.\n"
                    "3. Right to information.—Subject to this Act, every citizen has the right.\n"
                    "CHAPTER II\n"
                    "OBLIGATIONS\n"
                    "4. Time limit.—(1) Provide information within 30 days, or 48 hours for life or liberty.\n"
                    "THE FIRST SCHEDULE\n"
                    "EXEMPT ORGANISATIONS\n"
                    "(See section 4)\n"
                    "1. Intelligence Bureau.\n"
                    "7. 2***.\n"
                    "3[2. Special [Frontier] Force.]\n"
                    "STATEMENT OF OBJECTS AND REASONS\n"
                    "1. This Bill seeks to improve transparency.\n"
                    "2. It introduces electronic filing.\n"
                ),
            ),
        ]

        sections = parse_act_pages(pages, document_id="sample_act", language="en")
        numbers = [s.section_number for s in sections]
        self.assertEqual(
            numbers,
            ["Section 1", "Section 2", "Section 2A", "Section 3", "Section 4", "First Schedule"],
        )

        by_num = {s.section_number: s for s in sections}
        # TOC must be ignored -> all enacted sections start on page 2.
        self.assertEqual(by_num["Section 1"].page_number, 2)
        self.assertNotIn("1***", by_num["Section 1"].content)
        # Multi-line wrapped title & cross-reference safety on "under section 6".
        self.assertEqual(by_num["Section 2A"].section_title, "Special digital request procedure")
        self.assertEqual(by_num["Section 2A"].section_id, "sample_act__sec_2a")
        self.assertIn("under section 6 online", by_num["Section 2A"].content)
        # Chapter heading should not dangle inside Section 3.
        self.assertNotIn("CHAPTER II", by_num["Section 3"].content)
        self.assertNotIn("OBLIGATIONS", by_num["Section 3"].content)
        # Schedule items must not become bogus sections, and amended text must remain.
        self.assertEqual(by_num["First Schedule"].section_id, "sample_act__first_schedule")
        self.assertIn("[Frontier]", by_num["First Schedule"].content)
        self.assertIn("\n[2. Special", by_num["First Schedule"].content)
        self.assertIn("7.", by_num["First Schedule"].content)
        self.assertNotIn("7..", by_num["First Schedule"].content)
        # Statement of Objects must never leak into any section.
        self.assertFalse(any("Bill seeks to improve" in s.content for s in sections))

    def test_strip_amendment_markers_preserves_ellipses_and_bracketed_text(self) -> None:
        raw = "I, ....................., 1*** appoint 3[Frontier] Force 1[ 2[(1A) Rule]]."
        cleaned = strip_amendment_markers(raw)
        self.assertIn(".....................", cleaned)
        self.assertIn("[Frontier]", cleaned)
        self.assertIn("[(1A) Rule]", cleaned)
        self.assertNotIn("1***", cleaned)
        self.assertNotIn("3[", cleaned)

    def test_parse_guidance_blocks_builds_valid_sections(self) -> None:
        blocks = [
            WebSectionBlock(heading="Filing", text="Use the online RTI portal.", level=2),
            WebSectionBlock(heading="Fees", text="Standard fee is Rs. 10.", level=2),
        ]
        sections = parse_guidance_blocks(blocks, document_id="rti_faq", language="en")
        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0].section_id, "rti_faq__guidance_1")
        self.assertEqual(sections[0].section_number, "Guidance 1")
        self.assertEqual(sections[0].section_title, "Filing")
        self.assertIsNone(sections[0].page_number)

    def test_make_section_id_slugs(self) -> None:
        self.assertEqual(make_section_id("rti_act_2005", "Section 6"), "rti_act_2005__sec_6")
        self.assertEqual(make_section_id("rti_act_2005", "Section 19A"), "rti_act_2005__sec_19a")
        self.assertEqual(make_section_id("rti_act_2005", "Second Schedule"), "rti_act_2005__second_schedule")


class ExtractorOrchestratorTests(unittest.TestCase):
    """Verify in-memory orchestration with zero disk writes to `data/processed/`."""

    def test_extract_source_pdf_and_html_in_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            pdf_file = raw_dir / "rti" / "act.pdf"
            pdf_file.parent.mkdir(parents=True, exist_ok=True)
            pdf_file.write_bytes(b"%PDF-1.4 stub")

            pdf_entry = SourceEntry(
                document_id="test_rti",
                category="rti",
                title="Test RTI Act",
                document_type="act",
                act_year=2005,
                source_url="https://www.indiacode.nic.in",
                source_name="India Code",
                download_date="2026-12-21",
                language="en",
                source_format="pdf",
                local_path="rti/act.pdf",
            )
            fake_reader = _FakePdfReader(
                [
                    "1\nBE it enacted by Parliament as follows:—\n"
                    "1. Title.—(1) Test Act.\n"
                    "2. Request.—(1) Submit request with Rs. 10.\nIndiaCode"
                ]
            )
            extracted = extract_source(pdf_entry, raw_dir=raw_dir, pdf_reader=fake_reader)
            self.assertIsInstance(extracted.document, LegalDocument)
            self.assertEqual(extracted.page_count, 1)
            self.assertEqual(extracted.section_count, 2)
            self.assertTrue(all(isinstance(s, LegalSection) for s in extracted.sections))

            html_file = raw_dir / "consumer" / "guide.html"
            html_file.parent.mkdir(parents=True, exist_ok=True)
            html_file.write_text("<h1>Consumer Help</h1><p>Call 1915.</p>", encoding="utf-8")
            html_entry = SourceEntry(
                document_id="consumer_guide",
                category="consumer",
                title="Consumer Guide",
                document_type="guidance",
                source_url="https://consumerhelpline.gov.in",
                source_name="Dept of Consumer Affairs",
                download_date="2026-12-21",
                language="en",
                source_format="html",
                local_path="consumer/guide.html",
            )
            extracted_html = extract_source(html_entry, raw_dir=raw_dir)
            self.assertEqual(extracted_html.page_count, 0)
            self.assertEqual(extracted_html.section_count, 1)
            self.assertEqual(extracted_html.sections[0].section_title, "Consumer Help")

    def test_extract_all_sources_unknown_document_id_raises(self) -> None:
        entry = SourceEntry(
            document_id="only_one",
            category="rti",
            title="Only One",
            document_type="guidance",
            source_url="https://example.gov.in",
            source_name="Gov",
            download_date="2026-12-21",
            language="en",
            source_format="html",
            local_path=None,
        )
        with self.assertRaises(ValueError) as ctx:
            extract_all_sources([entry], document_id="missing_id")
        self.assertIn("missing_id", str(ctx.exception))

    def test_real_repo_pdfs_extract_deterministically_and_completely(self) -> None:
        entries = load_sources_manifest(verify_files=True)
        run_one = {d.document.document_id: d for d in extract_all_sources(entries)}
        run_two = {d.document.document_id: d for d in extract_all_sources(entries)}

        self.assertEqual(run_one["rti_act_2005"].page_count, 25)
        self.assertEqual(run_one["rti_act_2005"].section_count, 33)
        self.assertEqual(run_one["consumer_protection_act_2019"].page_count, 42)
        self.assertEqual(run_one["consumer_protection_act_2019"].section_count, 107)

        for doc_id in run_one:
            self.assertEqual(
                [s.to_dict() for s in run_one[doc_id].sections],
                [s.to_dict() for s in run_two[doc_id].sections],
            )
            for section in run_one[doc_id].sections:
                self.assertNotIn("indiacode", section.content.lower())
                self.assertNotIn("statement of objects", section.content.lower())


if __name__ == "__main__":
    unittest.main()
