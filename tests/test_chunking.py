"""Unit tests for Story 3.1 section-based chunking and isolation assertions."""

from __future__ import annotations

import unittest

from src.ingestion import (
    STRATEGY_FIXED_500_100,
    STRATEGY_SECTION_BASED,
    assert_section_isolation,
    chunk_sections_fixed_size,
    chunk_sections_section_based,
    estimate_tokens,
    extract_all_sources,
    load_sources_manifest,
    measure_section_mixing,
)
from src.models.document_chunk import DocumentChunk
from src.models.legal_section import LegalSection


def _make_section(
    section_id: str,
    content: str,
    *,
    document_id: str = "sample_act",
    section_number: str = "Section 1",
    page_number: int = 1,
    language: str = "en",
) -> LegalSection:
    return LegalSection(
        section_id=section_id,
        document_id=document_id,
        section_number=section_number,
        section_title=f"Title for {section_number}",
        content=content,
        page_number=page_number,
        language=language,
    )


class SectionBasedChunkingTests(unittest.TestCase):
    """Verify single-chunk preservation, oversized splitting, purity, and determinism."""

    def test_short_sections_remain_single_isolated_chunks(self) -> None:
        sections = [
            _make_section(
                "sample_act__sec_6",
                "Section 6. Request.—(1) Submit request with Rs. 10 fee.",
                section_number="Section 6",
                page_number=9,
            ),
            _make_section(
                "sample_act__sec_7",
                "Section 7. Disposal.—(1) Respond within 30 days or 48 hours for life or liberty.",
                section_number="Section 7",
                page_number=10,
            ),
        ]

        chunks = chunk_sections_section_based(sections, max_tokens=800)
        self.assertEqual(len(chunks), 2)

        self.assertEqual(chunks[0].chunk_id, "sample_act__sec_6__chunk_0")
        self.assertEqual(chunks[0].section_id, "sample_act__sec_6")
        self.assertEqual(chunks[0].document_id, "sample_act")
        self.assertEqual(chunks[0].chunk_index, 0)
        self.assertEqual(chunks[0].page_number, 9)
        self.assertEqual(chunks[0].language, "en")
        self.assertEqual(chunks[0].chunking_strategy, STRATEGY_SECTION_BASED)
        self.assertIsNone(chunks[0].embedding)

        self.assertEqual(chunks[1].chunk_id, "sample_act__sec_7__chunk_0")
        self.assertNotIn("Rs. 10", chunks[1].content)
        self.assertNotIn("30 days", chunks[0].content)

    def test_oversized_definitions_section_splits_along_clauses(self) -> None:
        clauses = [
            f"({i}) \"term_{i}\" means the statutory definition covering consumer rights, "
            f"remedies, complaints, services, and timelines including 30 days for item {i}."
            for i in range(1, 31)
        ]
        big_content = "Section 2. Definitions.—In this Act, unless the context otherwise requires,—\n" + "\n".join(clauses)
        section = _make_section(
            "consumer_protection_act_2019__sec_2",
            big_content,
            document_id="consumer_protection_act_2019",
            section_number="Section 2",
            page_number=6,
        )

        chunks = chunk_sections_section_based([section], max_tokens=150)
        self.assertGreater(len(chunks), 3)

        for expected_idx, chunk in enumerate(chunks):
            self.assertIsInstance(chunk, DocumentChunk)
            self.assertEqual(chunk.chunk_index, expected_idx)
            self.assertEqual(
                chunk.chunk_id,
                f"consumer_protection_act_2019__sec_2__chunk_{expected_idx}",
            )
            self.assertEqual(chunk.section_id, "consumer_protection_act_2019__sec_2")
            self.assertEqual(chunk.document_id, "consumer_protection_act_2019")
            self.assertEqual(chunk.page_number, 6)
            self.assertEqual(chunk.language, "en")
            self.assertEqual(chunk.chunking_strategy, STRATEGY_SECTION_BASED)
            self.assertIsNone(chunk.embedding)
            self.assertLessEqual(estimate_tokens(chunk.content), 150)

        # Ensure definitions are not silently dropped.
        combined = " ".join(c.content for c in chunks)
        self.assertIn('"term_1"', combined)
        self.assertIn('"term_30"', combined)

    def test_overlap_paragraphs_preserves_section_isolation(self) -> None:
        clauses = [
            f"({i}) Clause number {i} specifies filing deadlines and Rs. {i * 10} limits."
            for i in range(1, 15)
        ]
        section = _make_section("sample_act__sec_2", "\n".join(clauses), section_number="Section 2")
        chunks = chunk_sections_section_based(
            [section], max_tokens=80, overlap_paragraphs=1
        )
        self.assertGreater(len(chunks), 1)
        assert_section_isolation(chunks, [section])

    def test_assert_section_isolation_catches_violations(self) -> None:
        sec_a = _make_section("doc__sec_1", "Alpha rule about 30 days.", section_number="Section 1")
        sec_b = _make_section("doc__sec_2", "Beta rule about Rs. 10.", section_number="Section 2")
        sections = [sec_a, sec_b]

        # Cross-section mixing
        mixed_chunk = DocumentChunk(
            chunk_id="doc__sec_1__chunk_0",
            document_id="sample_act",
            section_id="doc__sec_1",
            content="Alpha rule about 30 days. Beta rule about Rs. 10.",
            chunk_index=0,
            page_number=1,
            language="en",
            chunking_strategy=STRATEGY_SECTION_BASED,
        )
        with self.assertRaises(ValueError) as ctx:
            assert_section_isolation([mixed_chunk], sections)
        self.assertIn("cross-section mixing", str(ctx.exception))

        # Mismatched document_id
        wrong_doc = DocumentChunk(
            chunk_id="doc__sec_1__chunk_0",
            document_id="other_act",
            section_id="doc__sec_1",
            content="Alpha rule about 30 days.",
            chunk_index=0,
            page_number=1,
            language="en",
            chunking_strategy=STRATEGY_SECTION_BASED,
        )
        with self.assertRaises(ValueError):
            assert_section_isolation([wrong_doc], sections)

        # Missing section_id
        no_sec = DocumentChunk(
            chunk_id="doc__sec_1__chunk_0",
            document_id="sample_act",
            section_id=None,
            content="Alpha rule about 30 days.",
            chunk_index=0,
            page_number=1,
            language="en",
            chunking_strategy=STRATEGY_SECTION_BASED,
        )
        with self.assertRaises(ValueError):
            assert_section_isolation([no_sec], sections)

        # Duplicate chunk_id
        valid = DocumentChunk(
            chunk_id="doc__sec_1__chunk_0",
            document_id="sample_act",
            section_id="doc__sec_1",
            content="Alpha rule about 30 days.",
            chunk_index=0,
            page_number=1,
            language="en",
            chunking_strategy=STRATEGY_SECTION_BASED,
        )
        with self.assertRaises(ValueError):
            assert_section_isolation([valid, valid], sections)

    def test_invalid_parameters_and_duplicate_sections_rejected(self) -> None:
        sec = _make_section("doc__sec_1", "Valid body.")
        with self.assertRaises(ValueError):
            chunk_sections_section_based([sec], max_tokens=0)
        with self.assertRaises(ValueError):
            chunk_sections_section_based([sec], overlap_paragraphs=-1)
        with self.assertRaises(ValueError):
            chunk_sections_section_based([sec, sec])

    def test_real_corpus_chunks_deterministically_with_full_isolation(self) -> None:
        docs = extract_all_sources(load_sources_manifest(verify_files=True))
        all_sections = [sec for doc in docs for sec in doc.sections]

        run_one = chunk_sections_section_based(all_sections, max_tokens=800)
        run_two = chunk_sections_section_based(all_sections, max_tokens=800)

        self.assertEqual(
            [c.to_dict() for c in run_one],
            [c.to_dict() for c in run_two],
        )
        self.assertGreater(len(run_one), len(all_sections))

        # CPA Section 2 (Definitions) and RTI Section 2 (Definitions) must split cleanly.
        cpa_sec2_chunks = [
            c for c in run_one if c.section_id == "consumer_protection_act_2019__sec_2"
        ]
        rti_sec2_chunks = [
            c for c in run_one if c.section_id == "rti_act_2005__sec_2"
        ]
        self.assertGreater(len(cpa_sec2_chunks), 3)
        self.assertGreater(len(rti_sec2_chunks), 1)
        self.assertTrue(all(c.embedding is None for c in run_one))
        self.assertTrue(all(c.chunking_strategy == STRATEGY_SECTION_BASED for c in run_one))
        # Verify every single chunk stays within max_tokens.
        for chunk in run_one:
            self.assertLessEqual(
                estimate_tokens(chunk.content),
                800,
                msg=f"{chunk.chunk_id} exceeded 800 estimated tokens",
            )


class FixedSizeChunkingTests(unittest.TestCase):
    """Verify Story 3.2 sliding-window sizing, overlap, doc isolation, and mixing metrics."""

    def test_window_size_and_exact_overlap_stride(self) -> None:
        # 1200 simple word tokens -> windows [0:500], [400:900], [800:1200] (stride=400).
        words = [f"w{i}" for i in range(1200)]
        sec = _make_section("doc_a__sec_1", " ".join(words), document_id="doc_a", page_number=3)

        chunks = chunk_sections_fixed_size([sec], chunk_size=500, overlap=100)
        self.assertEqual(len(chunks), 3)

        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.chunk_id, f"doc_a__fixed_500_100__chunk_{idx}")
            self.assertEqual(chunk.chunking_strategy, STRATEGY_FIXED_500_100)
            self.assertEqual(chunk.chunk_index, idx)
            self.assertEqual(chunk.document_id, "doc_a")
            self.assertEqual(chunk.section_id, "doc_a__sec_1")
            self.assertEqual(chunk.page_number, 3)
            self.assertIsNone(chunk.embedding)
            self.assertLessEqual(estimate_tokens(chunk.content), 500)

        t0 = chunks[0].content.split()
        t1 = chunks[1].content.split()
        t2 = chunks[2].content.split()
        self.assertEqual(len(t0), 500)
        self.assertEqual(len(t1), 500)
        self.assertEqual(len(t2), 400)
        # Exact 100-token overlap between adjacent windows.
        self.assertEqual(t0[-100:], t1[:100])
        self.assertEqual(t1[-100:], t2[:100])

    def test_short_document_produces_single_chunk(self) -> None:
        sec = _make_section("doc_a__sec_1", "Short statutory text with Rs. 10.", document_id="doc_a")
        chunks = chunk_sections_fixed_size([sec], chunk_size=500, overlap=100)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content, "Short statutory text with Rs. 10.")

    def test_invalid_parameters_raise_value_error(self) -> None:
        sec = _make_section("doc_a__sec_1", "Body text.", document_id="doc_a")
        for bad_size, bad_overlap in [(0, 0), (-5, 0), (100, -1), (100, 100), (100, 150)]:
            with self.subTest(chunk_size=bad_size, overlap=bad_overlap):
                with self.assertRaises(ValueError):
                    chunk_sections_fixed_size(
                        [sec], chunk_size=bad_size, overlap=bad_overlap
                    )

    def test_distinct_documents_never_merge_and_section_mixing_is_measured(self) -> None:
        doc_a_s1 = _make_section(
            "doc_a__sec_1", " ".join(f"a{i}" for i in range(300)), document_id="doc_a", section_number="Section 1", page_number=1
        )
        doc_a_s2 = _make_section(
            "doc_a__sec_2", " ".join(f"b{i}" for i in range(300)), document_id="doc_a", section_number="Section 2", page_number=2
        )
        doc_b_s1 = _make_section(
            "doc_b__sec_1", " ".join(f"c{i}" for i in range(200)), document_id="doc_b", section_number="Section 1", page_number=1
        )
        sections = [doc_a_s1, doc_a_s2, doc_b_s1]

        fixed_chunks = chunk_sections_fixed_size(sections, chunk_size=500, overlap=100)
        doc_a_chunks = [c for c in fixed_chunks if c.document_id == "doc_a"]
        doc_b_chunks = [c for c in fixed_chunks if c.document_id == "doc_b"]
        self.assertEqual(len(doc_a_chunks), 2)
        self.assertEqual(len(doc_b_chunks), 1)
        # Never mix doc_a and doc_b tokens.
        self.assertFalse(any("c0" in c.content for c in doc_a_chunks))
        self.assertFalse(any("a0" in c.content for c in doc_b_chunks))

        report = measure_section_mixing(fixed_chunks, sections, chunk_size=500, overlap=100)
        self.assertEqual(report["total_chunks"], 3)
        self.assertEqual(report["mixed_section_chunks"], 1)
        self.assertEqual(report["single_section_chunks"], 2)
        first_chunk_meta = report["per_chunk"][0]  # type: ignore[index]
        self.assertEqual(first_chunk_meta["source_section_ids"], ["doc_a__sec_1", "doc_a__sec_2"])

        # Compare against section_based strategy -> 0% mixing!
        sec_chunks = chunk_sections_section_based(sections, max_tokens=800)
        sec_report = measure_section_mixing(sec_chunks, sections)
        self.assertEqual(sec_report["mixed_section_chunks"], 0)
        self.assertEqual(sec_report["mixing_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
