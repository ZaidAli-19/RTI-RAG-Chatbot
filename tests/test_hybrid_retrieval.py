"""Offline unit tests for BM25 and hybrid retrieval (Story 4.3)."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import src.retrieval as retrieval_pkg
from src.models.document_chunk import DocumentChunk
from src.models.legal_document import LegalDocument
from src.models.legal_section import LegalSection
from src.retrieval import (
    DEFAULT_REFUSAL_MESSAGE,
    BM25Retriever,
    HybridRetriever,
    RetrievalResponse,
    RetrievedChunk,
    reciprocal_rank_fusion,
    tokenize_legal_text,
    weighted_score_fusion,
)


class HybridRetrievalTests(unittest.TestCase):
    """Verify legal tokenization, BM25 ranking, RRF fusion, and refusal safety."""

    def setUp(self) -> None:
        self.rti_doc = LegalDocument(
            document_id="rti_act_2005",
            title="Right to Information Act, 2005",
            document_type="act",
            act_year=2005,
            source_url="https://www.indiacode.nic.in/handle/123456789/2065",
            source_name="India Code",
            download_date=datetime(2026, 1, 10, tzinfo=timezone.utc),
            document_date=datetime(2005, 6, 15, tzinfo=timezone.utc),
            language="en",
        )
        self.cpa_doc = LegalDocument(
            document_id="cpa_2019",
            title="Consumer Protection Act, 2019",
            document_type="act",
            act_year=2019,
            source_url="https://www.indiacode.nic.in/handle/123456789/15256",
            source_name="India Code",
            download_date=datetime(2026, 1, 10, tzinfo=timezone.utc),
            document_date=datetime(2019, 8, 9, tzinfo=timezone.utc),
            language="en",
        )
        self.sec_6 = LegalSection(
            section_id="rti_act_2005_sec_6",
            document_id="rti_act_2005",
            section_number="6",
            section_title="Request for obtaining information",
            content="A person may make a request under Section 6(1) to the Public Information Officer.",
            page_number=7,
            language="en",
        )
        self.sec_7 = LegalSection(
            section_id="rti_act_2005_sec_7",
            document_id="rti_act_2005",
            section_number="7",
            section_title="Disposal of request",
            content="Information shall be provided within 30 days, or 48 hours for life or liberty.",
            page_number=8,
            language="en",
        )
        self.sec_35 = LegalSection(
            section_id="cpa_2019_sec_35",
            document_id="cpa_2019",
            section_number="35",
            section_title="Manner in which complaint shall be made",
            content="A consumer complaint may be filed electronically before the District Commission.",
            page_number=21,
            language="en",
        )
        self.chunks = [
            DocumentChunk(
                chunk_id="rti_6_0",
                document_id="rti_act_2005",
                section_id="rti_act_2005_sec_6",
                content=self.sec_6.content,
                chunk_index=0,
                page_number=7,
                language="en",
                chunking_strategy="section_based",
            ),
            DocumentChunk(
                chunk_id="rti_7_0",
                document_id="rti_act_2005",
                section_id="rti_act_2005_sec_7",
                content=self.sec_7.content,
                chunk_index=0,
                page_number=8,
                language="en",
                chunking_strategy="section_based",
            ),
            DocumentChunk(
                chunk_id="cpa_35_0",
                document_id="cpa_2019",
                section_id="cpa_2019_sec_35",
                content=self.sec_35.content,
                chunk_index=0,
                page_number=21,
                language="en",
                chunking_strategy="section_based",
            ),
        ]
        self.docs_by_id = {
            "rti_act_2005": self.rti_doc,
            "cpa_2019": self.cpa_doc,
        }
        self.secs_by_id = {
            "rti_act_2005_sec_6": self.sec_6,
            "rti_act_2005_sec_7": self.sec_7,
            "cpa_2019_sec_35": self.sec_35,
        }

    def _make_retrieved(
        self,
        chunk_id: str,
        score: float,
        *,
        document_id: str = "rti_act_2005",
        method: str = "vector",
    ) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            section_id=f"{document_id}_sec_6",
            content=f"Content for {chunk_id}",
            chunk_index=0,
            page_number=7,
            language="en",
            chunking_strategy="section_based",
            score=score,
            document_title="Right to Information Act, 2005",
            document_date=self.rti_doc.document_date,
            act_year=2005,
            source_url=self.rti_doc.source_url,
            section_number="6",
            section_title="Request for obtaining information",
            retrieval_method=method,
            dense_score=score if method == "vector" else None,
            bm25_score=score if method == "bm25" else None,
        )

    def test_package_exports(self) -> None:
        for name in (
            "BM25Retriever",
            "HybridRetriever",
            "tokenize_legal_text",
            "reciprocal_rank_fusion",
            "weighted_score_fusion",
        ):
            self.assertIn(name, retrieval_pkg.__all__)

    def test_tokenize_legal_text_preserves_numbers_and_devanagari(self) -> None:
        self.assertEqual(
            tokenize_legal_text("Section 6(1) — within 30 days or 48 hours"),
            ["section", "6", "1", "within", "30", "days", "or", "48", "hours"],
        )
        self.assertEqual(
            tokenize_legal_text("u/s 19(1), RTI_Act_2005!"),
            ["u", "s", "19", "1", "rti", "act", "2005"],
        )
        hi_tokens = tokenize_legal_text("आरटीआई धारा 6 के तहत 30 दिन")
        self.assertEqual(hi_tokens, ["आरटीआई", "धारा", "6", "के", "तहत", "30", "दिन"])
        self.assertEqual(
            tokenize_legal_text(
                "How do I file the RTI application?", remove_stopwords=True
            ),
            ["file", "rti", "application"],
        )

        with self.assertRaises(ValueError):
            tokenize_legal_text(123)  # type: ignore[arg-type]

    def test_bm25_ranking_filtering_and_metadata(self) -> None:
        retriever = BM25Retriever(
            self.chunks,
            documents_by_id=self.docs_by_id,
            sections_by_id=self.secs_by_id,
        )
        self.assertEqual(retriever.chunk_count, 3)

        # Exact legal timeline & section terms rank expected chunk #1.
        hits_time = retriever.retrieve("48 hours life or liberty", top_k=3)
        self.assertGreaterEqual(len(hits_time), 1)
        self.assertEqual(hits_time[0].chunk_id, "rti_7_0")
        self.assertEqual(hits_time[0].section_number, "7")
        self.assertEqual(hits_time[0].document_date, self.rti_doc.document_date)
        self.assertEqual(hits_time[0].retrieval_method, "bm25")
        self.assertEqual(hits_time[0].bm25_score, hits_time[0].score)

        hits_sec = retriever.retrieve("Section 6(1) request", top_k=3)
        self.assertEqual(hits_sec[0].chunk_id, "rti_6_0")

        # Document filter restricts results to requested statute.
        cpa_only = retriever.retrieve("request complaint", top_k=5, document_id="cpa_2019")
        self.assertTrue(all(h.document_id == "cpa_2019" for h in cpa_only))

        # Devanagari-only query against English corpus returns zero non-zero matches.
        self.assertEqual(retriever.retrieve("मेरा पासपोर्ट नवीनीकरण"), [])
        zero_included = retriever.retrieve(
            "मेरा पासपोर्ट नवीनीकरण", top_k=2, include_zero_scores=True
        )
        self.assertEqual(len(zero_included), 2)
        self.assertTrue(all(h.score == 0.0 for h in zero_included))

    def test_bm25_from_mongodb_and_validation_errors(self) -> None:
        chunks_col = MagicMock()
        docs_col = MagicMock()
        secs_col = MagicMock()
        chunks_col.find.return_value = [c.to_dict() for c in self.chunks]
        docs_col.find.return_value = [self.rti_doc.to_dict(), self.cpa_doc.to_dict()]
        secs_col.find.return_value = [
            self.sec_6.to_dict(),
            self.sec_7.to_dict(),
            self.sec_35.to_dict(),
        ]

        bm25 = BM25Retriever.from_mongodb(
            chunks_col=chunks_col,
            documents_col=docs_col,
            sections_col=secs_col,
        )
        chunks_col.find.assert_called_once_with(
            {"chunking_strategy": "section_based"}, {"_id": 0, "embedding": 0}
        )
        self.assertEqual(bm25.chunk_count, 3)

        # Validation checks
        with self.assertRaises(ValueError):
            BM25Retriever([])
        with self.assertRaises(ValueError):
            BM25Retriever(
                [
                    DocumentChunk(
                        chunk_id="punct",
                        document_id="rti_act_2005",
                        content="... --- !!!",
                        chunk_index=0,
                        language="en",
                        chunking_strategy="section_based",
                    )
                ]
            )
        with self.assertRaises(ValueError):
            BM25Retriever(self.chunks, b=1.5)
        with self.assertRaises(ValueError):
            BM25Retriever(self.chunks).retrieve("query", top_k=0)

        # Missing parent document when metadata map is explicitly provided raises ValueError.
        bad_bm25 = BM25Retriever(self.chunks, documents_by_id={})
        with self.assertRaises(ValueError):
            bad_bm25.retrieve("Section 6")

    def test_reciprocal_rank_fusion_math_dedup_and_tie_breaking(self) -> None:
        dense = [
            self._make_retrieved("a", 0.92, method="vector"),
            self._make_retrieved("b", 0.85, method="vector"),
            # Duplicate should be suppressed keeping rank 2.
            self._make_retrieved("b", 0.40, method="vector"),
        ]
        bm25 = [
            self._make_retrieved("b", 5.0, method="bm25"),
            self._make_retrieved("c", 3.5, method="bm25"),
        ]

        fused = reciprocal_rank_fusion(
            dense, bm25, rrf_k=60, dense_weight=1.0, bm25_weight=1.0, top_k=5
        )
        by_id = {c.chunk_id: c for c in fused}
        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0].chunk_id, "b")
        self.assertAlmostEqual(by_id["b"].score, 1 / 62 + 1 / 61, places=10)
        self.assertAlmostEqual(by_id["a"].score, 1 / 61, places=10)
        self.assertAlmostEqual(by_id["c"].score, 1 / 62, places=10)
        self.assertEqual(by_id["b"].dense_score, 0.85)
        self.assertEqual(by_id["b"].bm25_score, 5.0)
        self.assertEqual(by_id["b"].retrieval_method, "hybrid_rrf")

        # Deterministic tie-breaking: same RRF score breaks by higher dense score, then chunk_id.
        tied_dense = [
            self._make_retrieved("z", 0.80, method="vector"),
            self._make_retrieved("m", 0.90, method="vector"),
        ]
        tied_bm25 = [
            self._make_retrieved("m", 2.0, method="bm25"),
            self._make_retrieved("z", 2.0, method="bm25"),
        ]
        tied_fused = reciprocal_rank_fusion(tied_dense, tied_bm25, rrf_k=60, top_k=2)
        self.assertEqual([c.chunk_id for c in tied_fused], ["m", "z"])

        # Weight sensitivity: higher BM25 weight promotes BM25 rank 1.
        weighted_rrf = reciprocal_rank_fusion(
            [self._make_retrieved("d1", 0.9, method="vector")],
            [self._make_retrieved("k1", 4.0, method="bm25")],
            rrf_k=60,
            dense_weight=0.5,
            bm25_weight=2.0,
            top_k=2,
        )
        self.assertEqual([c.chunk_id for c in weighted_rrf], ["k1", "d1"])

        with self.assertRaises(ValueError):
            reciprocal_rank_fusion(dense, bm25, rrf_k=0)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion(dense, bm25, dense_weight=-1.0)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion(dense, bm25, top_k=0)

    def test_weighted_score_fusion_normalizes_and_validates(self) -> None:
        dense = [
            self._make_retrieved("a", 0.9, method="vector"),
            self._make_retrieved("b", 0.7, method="vector"),
        ]
        bm25 = [
            self._make_retrieved("b", 4.0, method="bm25"),
            self._make_retrieved("c", 2.0, method="bm25"),
        ]
        fused = weighted_score_fusion(dense, bm25, dense_weight=0.7, bm25_weight=0.3, top_k=3)
        by_id = {c.chunk_id: c for c in fused}
        self.assertAlmostEqual(by_id["a"].score, 0.7, places=10)
        self.assertAlmostEqual(by_id["b"].score, 0.3, places=10)
        self.assertAlmostEqual(by_id["c"].score, 0.0, places=10)
        self.assertEqual(by_id["a"].retrieval_method, "hybrid_weighted")

        # Uniform single-item score list normalizes safely to 1.0 when > 0.
        single = weighted_score_fusion(
            [self._make_retrieved("only", 0.85, method="vector")], [], top_k=1
        )
        self.assertAlmostEqual(single[0].score, 0.7, places=10)

        with self.assertRaises(ValueError):
            weighted_score_fusion(dense, bm25, dense_weight=0.0, bm25_weight=0.0)
        with self.assertRaises(ValueError):
            weighted_score_fusion(dense, bm25, dense_weight=math.nan)

    def test_hybrid_retriever_refuses_when_dense_refuses_even_with_bm25_overlap(self) -> None:
        vector_mock = MagicMock()
        vector_mock.retrieve.return_value = RetrievalResponse(
            query="What is the act for the passport?",
            results=[],
            max_score=0.52,
            threshold=0.70,
            is_refused=True,
            refusal_message=DEFAULT_REFUSAL_MESSAGE,
            retrieval_method="vector",
        )
        bm25 = BM25Retriever(
            self.chunks,
            documents_by_id=self.docs_by_id,
            sections_by_id=self.secs_by_id,
        )
        hybrid = HybridRetriever(vector_mock, bm25, rrf_k=60)

        resp = hybrid.retrieve("What is the act for the passport?", top_k=3)
        self.assertTrue(resp.is_refused)
        self.assertEqual(resp.results, [])
        self.assertAlmostEqual(resp.max_score, 0.52)
        self.assertEqual(resp.threshold, 0.70)
        self.assertEqual(resp.refusal_message, DEFAULT_REFUSAL_MESSAGE)
        self.assertEqual(resp.retrieval_method, "hybrid_rrf")

    def test_hybrid_retriever_runs_both_signals_before_dense_threshold_refusal(self) -> None:
        dense_hits = [self._make_retrieved("rti_6_0", 0.65, method="vector")]
        vector_mock = MagicMock()
        vector_mock.similarity_threshold = 0.68
        vector_mock.refusal_message = DEFAULT_REFUSAL_MESSAGE
        vector_mock.retrieve.return_value = RetrievalResponse(
            query="What is the act for the passport?",
            results=dense_hits,
            max_score=0.65,
            threshold=0.0,
            is_refused=False,
            refusal_message=None,
            retrieval_method="vector",
        )
        bm25 = BM25Retriever(
            self.chunks,
            documents_by_id=self.docs_by_id,
            sections_by_id=self.secs_by_id,
        )
        hybrid = HybridRetriever(vector_mock, bm25, rrf_k=60)

        with patch.object(bm25, "retrieve", wraps=bm25.retrieve) as spy_bm25:
            resp = hybrid.retrieve("What is the act for the passport?", top_k=3)

        # Both vector and BM25 contributed before the final dense-score refusal.
        vector_mock.retrieve.assert_called_once()
        self.assertEqual(
            vector_mock.retrieve.call_args.kwargs["similarity_threshold"], 0.0
        )
        spy_bm25.assert_called_once()
        self.assertTrue(resp.is_refused)
        self.assertEqual(resp.results, [])
        self.assertAlmostEqual(resp.max_score, 0.65)
        self.assertAlmostEqual(resp.threshold, 0.68)
        self.assertEqual(resp.retrieval_method, "hybrid_rrf")

    def test_hybrid_retriever_fuses_and_preserves_hindi_dense_ranking(self) -> None:
        dense_hits = [
            self._make_retrieved("rti_7_0", 0.88, method="vector"),
            self._make_retrieved("rti_6_0", 0.81, method="vector"),
        ]
        vector_mock = MagicMock()
        vector_mock.retrieve.return_value = RetrievalResponse(
            query="आरटीआई का जवाब कितने दिनों में?",
            results=dense_hits,
            max_score=0.88,
            threshold=0.70,
            is_refused=False,
            refusal_message=None,
            retrieval_method="vector",
        )
        bm25 = BM25Retriever(
            self.chunks,
            documents_by_id=self.docs_by_id,
            sections_by_id=self.secs_by_id,
        )
        hybrid = HybridRetriever(vector_mock, bm25, rrf_k=60)

        resp = hybrid.retrieve("आरटीआई का जवाब कितने दिनों में?", top_k=2)
        self.assertFalse(resp.is_refused)
        self.assertAlmostEqual(resp.max_score, 0.88)
        self.assertEqual([c.chunk_id for c in resp.results], ["rti_7_0", "rti_6_0"])

        # Weighted fusion mode and validation checks
        resp_weighted = hybrid.retrieve(
            "आरटीआई का जवाब कितने दिनों में?", top_k=2, fusion_method="weighted"
        )
        self.assertEqual(resp_weighted.retrieval_method, "hybrid_weighted")
        with self.assertRaises(ValueError):
            hybrid.retrieve("valid query", fusion_method="invalid")
        with self.assertRaises(ValueError):
            hybrid.retrieve("valid query", top_k=5, candidate_k=2)


if __name__ == "__main__":
    unittest.main()
