"""Offline unit tests for `src.retrieval` (Story 4.2)."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import src.retrieval as retrieval_pkg
from src.retrieval import (
    DEFAULT_REFUSAL_MESSAGE,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_VECTOR_INDEX_NAME,
    RetrievalResponse,
    RetrievedChunk,
    VectorRetriever,
    build_vector_search_pipeline,
    hydrate_parent_metadata,
)


class VectorRetrievalTests(unittest.TestCase):
    """Verify `$vectorSearch` pipeline, metadata hydration, and refusal gates."""

    def setUp(self) -> None:
        self.rti_doc = {
            "document_id": "rti_act_2005",
            "title": "Right to Information Act, 2005",
            "document_type": "act",
            "act_year": 2005,
            "source_url": "https://www.indiacode.nic.in/handle/123456789/2065",
            "source_name": "India Code",
            "download_date": datetime(2026, 1, 10, tzinfo=timezone.utc),
            "document_date": datetime(2005, 6, 15, tzinfo=timezone.utc),
            "language": "en",
        }
        self.cpa_doc = {
            "document_id": "cpa_2019",
            "title": "Consumer Protection Act, 2019",
            "document_type": "act",
            "act_year": 2019,
            "source_url": "https://www.indiacode.nic.in/handle/123456789/15256",
            "source_name": "India Code",
            "download_date": datetime(2026, 1, 10, tzinfo=timezone.utc),
            "document_date": datetime(2019, 8, 9, tzinfo=timezone.utc),
            "language": "en",
        }
        self.rti_sec_7 = {
            "section_id": "rti_act_2005_sec_7",
            "document_id": "rti_act_2005",
            "section_number": "7",
            "section_title": "Disposal of request",
            "content": "The Public Information Officer shall provide information within thirty days.",
            "page_number": 8,
            "language": "en",
        }
        self.cpa_sec_35 = {
            "section_id": "cpa_2019_sec_35",
            "document_id": "cpa_2019",
            "section_number": "35",
            "section_title": "Manner in which complaint shall be made",
            "content": "A complaint may be filed electronically with the District Commission.",
            "page_number": 21,
            "language": "en",
        }

    def _make_hit(
        self,
        *,
        chunk_id: str,
        document_id: str,
        section_id: str | None,
        content: str,
        score: float,
        chunk_index: int = 0,
        page_number: int = 8,
        language: str = "en",
        chunking_strategy: str = "section_based",
    ) -> dict:
        return {
            "chunk_id": chunk_id,
            "document_id": document_id,
            "section_id": section_id,
            "content": content,
            "chunk_index": chunk_index,
            "page_number": page_number,
            "language": language,
            "chunking_strategy": chunking_strategy,
            "score": score,
        }

    def test_package_exports(self) -> None:
        expected = {
            "DEFAULT_CHUNKING_STRATEGY",
            "DEFAULT_REFUSAL_MESSAGE",
            "DEFAULT_SIMILARITY_THRESHOLD",
            "DEFAULT_VECTOR_INDEX_NAME",
            "RetrievalResponse",
            "RetrievedChunk",
            "VectorRetriever",
            "build_vector_search_pipeline",
            "hydrate_parent_metadata",
        }
        self.assertTrue(expected.issubset(set(retrieval_pkg.__all__)))
        self.assertEqual(DEFAULT_VECTOR_INDEX_NAME, "document_chunks_vector_index")
        self.assertEqual(DEFAULT_REFUSAL_MESSAGE, "not found in the documents")

    def test_build_pipeline_defaults_allow_cross_lingual_retrieval(self) -> None:
        pipeline = build_vector_search_pipeline([0.1, 0.2, 0.3], top_k=4, num_candidates=40)
        self.assertEqual(len(pipeline), 2)

        vs = pipeline[0]["$vectorSearch"]
        self.assertEqual(vs["index"], DEFAULT_VECTOR_INDEX_NAME)
        self.assertEqual(vs["path"], "embedding")
        self.assertEqual(vs["queryVector"], [0.1, 0.2, 0.3])
        self.assertEqual(vs["numCandidates"], 40)
        self.assertEqual(vs["limit"], 4)
        # Default language=None allows Hindi queries to match stored English chunks.
        self.assertEqual(vs["filter"], {"chunking_strategy": "section_based"})
        self.assertNotIn("language", vs["filter"])

        proj = pipeline[1]["$project"]
        self.assertEqual(proj["_id"], 0)
        self.assertNotIn("embedding", proj)
        self.assertEqual(proj["score"], {"$meta": "vectorSearchScore"})
        for field in (
            "chunk_id",
            "document_id",
            "section_id",
            "content",
            "chunk_index",
            "page_number",
            "language",
            "chunking_strategy",
        ):
            self.assertEqual(proj[field], 1)

    def test_build_pipeline_filters_and_no_filter(self) -> None:
        filtered = build_vector_search_pipeline(
            [1, 0],
            top_k=3,
            num_candidates=30,
            chunking_strategy="section_based",
            language="en",
            document_id="rti_act_2005",
        )
        self.assertEqual(
            filtered[0]["$vectorSearch"]["filter"],
            {
                "chunking_strategy": "section_based",
                "language": "en",
                "document_id": "rti_act_2005",
            },
        )
        self.assertEqual(filtered[0]["$vectorSearch"]["queryVector"], [1.0, 0.0])

        unfiltered = build_vector_search_pipeline(
            [0.5],
            top_k=1,
            num_candidates=1,
            chunking_strategy=None,
            language="  ",
            document_id=None,
        )
        self.assertNotIn("filter", unfiltered[0]["$vectorSearch"])

    def test_build_pipeline_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_vector_search_pipeline([])
        with self.assertRaises(ValueError):
            build_vector_search_pipeline([0.1, math.nan])
        with self.assertRaises(ValueError):
            build_vector_search_pipeline([0.1, math.inf])
        with self.assertRaises(ValueError):
            build_vector_search_pipeline([0.1, True])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            build_vector_search_pipeline([0.1], top_k=0, num_candidates=10)
        with self.assertRaises(ValueError):
            build_vector_search_pipeline([0.1], top_k=True, num_candidates=10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_vector_search_pipeline([0.1], top_k=5, num_candidates=4)
        with self.assertRaises(ValueError):
            build_vector_search_pipeline([0.1], index_name="   ")

    def test_hydrate_parent_metadata_batch_and_sorting(self) -> None:
        docs_col = MagicMock()
        sections_col = MagicMock()
        docs_col.find.return_value = [self.rti_doc, self.cpa_doc]
        sections_col.find.return_value = [self.rti_sec_7, self.cpa_sec_35]

        hits = [
            self._make_hit(
                chunk_id="c2",
                document_id="cpa_2019",
                section_id="cpa_2019_sec_35",
                content="Complaint may be filed electronically.",
                score=0.78,
                page_number=21,
            ),
            self._make_hit(
                chunk_id="c1",
                document_id="rti_act_2005",
                section_id="rti_act_2005_sec_7",
                content="Information provided within thirty days.",
                score=0.91,
                page_number=8,
            ),
        ]

        results = hydrate_parent_metadata(
            hits, documents_col=docs_col, sections_col=sections_col
        )
        docs_col.find.assert_called_once_with(
            {"document_id": {"$in": ["cpa_2019", "rti_act_2005"]}}, {"_id": 0}
        )
        sections_col.find.assert_called_once_with(
            {"section_id": {"$in": ["cpa_2019_sec_35", "rti_act_2005_sec_7"]}},
            {"_id": 0},
        )
        self.assertEqual([r.chunk_id for r in results], ["c1", "c2"])

        first = results[0]
        self.assertEqual(first.document_title, "Right to Information Act, 2005")
        self.assertEqual(first.document_date, self.rti_doc["document_date"])
        self.assertEqual(first.act_year, 2005)
        self.assertEqual(first.source_url, self.rti_doc["source_url"])
        self.assertEqual(first.section_number, "7")
        self.assertEqual(first.section_title, "Disposal of request")
        self.assertEqual(first.dense_score, 0.91)
        self.assertEqual(first.retrieval_method, "vector")

        serialized = first.to_dict()
        self.assertEqual(serialized["document_date"], self.rti_doc["document_date"].isoformat())
        self.assertEqual(serialized["section_number"], "7")

    def test_hydrate_parent_metadata_missing_parent_raises(self) -> None:
        docs_col = MagicMock()
        sections_col = MagicMock()
        docs_col.find.return_value = []
        sections_col.find.return_value = []

        hit = self._make_hit(
            chunk_id="orphan_doc",
            document_id="missing_doc",
            section_id=None,
            content="Orphan content",
            score=0.85,
        )
        with self.assertRaises(ValueError) as ctx:
            hydrate_parent_metadata([hit], documents_col=docs_col, sections_col=sections_col)
        self.assertIn("Missing parent LegalDocument", str(ctx.exception))

        docs_col.find.return_value = [self.rti_doc]
        sections_col.find.return_value = []
        hit_missing_sec = self._make_hit(
            chunk_id="orphan_sec",
            document_id="rti_act_2005",
            section_id="missing_sec",
            content="Orphan section content",
            score=0.85,
        )
        with self.assertRaises(ValueError) as ctx:
            hydrate_parent_metadata(
                [hit_missing_sec], documents_col=docs_col, sections_col=sections_col
            )
        self.assertIn("Missing parent LegalSection", str(ctx.exception))

    def test_hydrate_parent_metadata_allows_null_section_id(self) -> None:
        docs_col = MagicMock()
        sections_col = MagicMock()
        docs_col.find.return_value = [self.rti_doc]

        hit = self._make_hit(
            chunk_id="preamble_0",
            document_id="rti_act_2005",
            section_id=None,
            content="Preamble text",
            score=0.80,
        )
        results = hydrate_parent_metadata(
            [hit], documents_col=docs_col, sections_col=sections_col
        )
        sections_col.find.assert_not_called()
        self.assertEqual(len(results), 1)
        self.assertIsNone(results[0].section_id)
        self.assertIsNone(results[0].section_number)
        self.assertIsNone(results[0].section_title)

    def test_retriever_refuses_empty_and_below_threshold_without_hydration(self) -> None:
        embedder = MagicMock()
        embedder.embed_query.return_value = [0.2, 0.4]
        chunks_col = MagicMock()
        docs_col = MagicMock()
        sections_col = MagicMock()

        retriever = VectorRetriever(
            embedding_client=embedder,
            chunks_col=chunks_col,
            documents_col=docs_col,
            sections_col=sections_col,
            similarity_threshold=0.75,
        )

        # Case 1: Empty Atlas results
        chunks_col.aggregate.return_value = []
        resp_empty = retriever.retrieve("  How do I renew my passport?  ")
        embedder.embed_query.assert_called_with("How do I renew my passport?")
        self.assertTrue(resp_empty.is_refused)
        self.assertEqual(resp_empty.results, [])
        self.assertEqual(resp_empty.max_score, 0.0)
        self.assertEqual(resp_empty.threshold, 0.75)
        self.assertEqual(resp_empty.refusal_message, DEFAULT_REFUSAL_MESSAGE)
        docs_col.find.assert_not_called()
        sections_col.find.assert_not_called()

        # Case 2: Below threshold
        chunks_col.aggregate.return_value = [
            self._make_hit(
                chunk_id="low_1",
                document_id="rti_act_2005",
                section_id="rti_act_2005_sec_7",
                content="Thirty days reply.",
                score=0.61,
            ),
            self._make_hit(
                chunk_id="low_2",
                document_id="cpa_2019",
                section_id="cpa_2019_sec_35",
                content="Complaint filing.",
                score=0.749,
            ),
        ]
        resp_low = retriever.retrieve("What is the income tax slab?")
        self.assertTrue(resp_low.is_refused)
        self.assertEqual(resp_low.results, [])
        self.assertAlmostEqual(resp_low.max_score, 0.749)
        self.assertEqual(resp_low.refusal_message, DEFAULT_REFUSAL_MESSAGE)
        docs_col.find.assert_not_called()
        sections_col.find.assert_not_called()

    def test_retriever_accepts_above_and_exact_threshold_and_supports_hindi(self) -> None:
        embedder = MagicMock()
        embedder.embed_query.return_value = [0.5, 0.5]
        chunks_col = MagicMock()
        docs_col = MagicMock()
        sections_col = MagicMock()

        chunks_col.aggregate.return_value = [
            self._make_hit(
                chunk_id="c_low",
                document_id="cpa_2019",
                section_id="cpa_2019_sec_35",
                content="Complaint may be filed electronically.",
                score=0.72,
            ),
            self._make_hit(
                chunk_id="c_top",
                document_id="rti_act_2005",
                section_id="rti_act_2005_sec_7",
                content="Information shall be provided within thirty days.",
                score=0.80,
            ),
        ]
        docs_col.find.return_value = [self.rti_doc, self.cpa_doc]
        sections_col.find.return_value = [self.rti_sec_7, self.cpa_sec_35]

        retriever = VectorRetriever(
            embedding_client=embedder,
            chunks_col=chunks_col,
            documents_col=docs_col,
            sections_col=sections_col,
            similarity_threshold=0.80,
        )

        # Exact threshold (max_score == 0.80) is accepted, and Hindi query uses no language filter.
        hindi_query = "आरटीआई का जवाब कितने दिनों में मिलना चाहिए?"
        resp = retriever.retrieve(hindi_query, top_k=3, document_id="rti_act_2005")

        embedder.embed_query.assert_called_once_with(hindi_query)
        sent_pipeline = chunks_col.aggregate.call_args[0][0]
        self.assertEqual(
            sent_pipeline[0]["$vectorSearch"]["filter"],
            {"chunking_strategy": "section_based", "document_id": "rti_act_2005"},
        )
        self.assertEqual(sent_pipeline[0]["$vectorSearch"]["numCandidates"], 50)
        self.assertEqual(sent_pipeline[0]["$vectorSearch"]["limit"], 3)

        self.assertFalse(resp.is_refused)
        self.assertIsNone(resp.refusal_message)
        self.assertEqual(resp.max_score, 0.80)
        self.assertEqual([r.chunk_id for r in resp.results], ["c_top", "c_low"])
        self.assertEqual(resp.results[0].section_number, "7")
        self.assertEqual(resp.results[0].document_date, self.rti_doc["document_date"])

        # Per-call threshold override does not mutate instance default.
        resp_strict = retriever.retrieve(hindi_query, similarity_threshold=0.90)
        self.assertTrue(resp_strict.is_refused)
        self.assertEqual(retriever.similarity_threshold, 0.80)

    def test_retriever_invalid_parameters_and_response_contract(self) -> None:
        embedder = MagicMock()
        retriever = VectorRetriever(
            embedding_client=embedder,
            chunks_col=MagicMock(),
            documents_col=MagicMock(),
            sections_col=MagicMock(),
        )

        for bad_threshold in (-0.01, 1.01, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                VectorRetriever(
                    embedding_client=embedder,
                    similarity_threshold=bad_threshold,  # type: ignore[arg-type]
                )
            with self.assertRaises(ValueError):
                retriever.retrieve("Valid query?", similarity_threshold=bad_threshold)  # type: ignore[arg-type]

        for blank_query in ("", "   "):
            with self.assertRaises(ValueError):
                retriever.retrieve(blank_query)

        with self.assertRaises(ValueError):
            retriever.retrieve("Valid query?", top_k=0)
        with self.assertRaises(ValueError):
            retriever.retrieve("Valid query?", top_k=5, num_candidates=3)

        # Inconsistent refused RetrievalResponse is rejected by dataclass validation.
        dummy_chunk = RetrievedChunk(
            chunk_id="c1",
            document_id="rti_act_2005",
            content="text",
            chunk_index=0,
            language="en",
            chunking_strategy="section_based",
            score=0.8,
            document_title="RTI Act, 2005",
            source_url="https://example.com",
        )
        with self.assertRaises(ValueError):
            RetrievalResponse(
                query="q",
                results=[dummy_chunk],
                max_score=0.8,
                threshold=DEFAULT_SIMILARITY_THRESHOLD,
                is_refused=True,
                refusal_message=DEFAULT_REFUSAL_MESSAGE,
            )
        with self.assertRaises(ValueError):
            RetrievalResponse(
                query="q",
                results=[],
                max_score=0.0,
                threshold=DEFAULT_SIMILARITY_THRESHOLD,
                is_refused=True,
                refusal_message=None,
            )

    def test_expand_legal_acronyms_improves_embedding_query_only(self) -> None:
        from src.retrieval.models import expand_legal_acronyms

        self.assertEqual(
            expand_legal_acronyms("RTI filing process"),
            "Right to Information (RTI) filing process",
        )
        self.assertEqual(
            expand_legal_acronyms("How to file RTI under Right to Information Act?"),
            "How to file RTI under Right to Information Act?",
        )
        self.assertEqual(
            expand_legal_acronyms("CPA complaint fee"),
            "Consumer Protection Act (CPA) complaint fee",
        )
        self.assertEqual(
            expand_legal_acronyms("How do I renew my passport?"),
            "How do I renew my passport?",
        )

        embedder = MagicMock()
        embedder.embed_query.return_value = [0.2, 0.3, 0.4]
        chunks_col = MagicMock()
        chunks_col.aggregate.return_value = [
            {
                "chunk_id": "rti_7_0",
                "document_id": "rti_act_2005",
                "section_id": "rti_act_2005_sec_7",
                "content": "The Public Information Officer shall provide information within thirty days.",
                "chunk_index": 0,
                "page_number": 8,
                "language": "en",
                "chunking_strategy": "section_based",
                "score": 0.72,
            }
        ]
        docs_col = MagicMock()
        docs_col.find.return_value = [self.rti_doc]
        secs_col = MagicMock()
        secs_col.find.return_value = [self.rti_sec_7]

        retriever = VectorRetriever(
            embedding_client=embedder,
            chunks_col=chunks_col,
            documents_col=docs_col,
            sections_col=secs_col,
            similarity_threshold=0.68,
        )
        resp = retriever.retrieve("RTI filing process")
        embedder.embed_query.assert_called_once_with(
            "Right to Information (RTI) filing process"
        )
        self.assertEqual(resp.query, "RTI filing process")

    def test_missing_voyage_client_raises_actionable_import_error(self) -> None:
        retriever = VectorRetriever(
            chunks_col=MagicMock(),
            documents_col=MagicMock(),
            sections_col=MagicMock(),
        )
        err = ModuleNotFoundError(
            "No module named 'src.embeddings.voyage_client'",
            name="src.embeddings.voyage_client",
        )
        with patch("src.retrieval.vector_retriever.importlib.import_module", side_effect=err):
            with self.assertRaises(ImportError) as ctx:
                retriever.retrieve("What is the RTI fee?")
        self.assertIn("Story 3.4", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
