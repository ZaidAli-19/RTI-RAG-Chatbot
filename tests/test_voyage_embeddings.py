"""Unit tests for Story 3.4 Voyage AI client and idempotent chunk embedding pipeline."""

from __future__ import annotations

import subprocess
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from pymongo import ReplaceOne

from src.embeddings import (
    DEFAULT_VOYAGE_MODEL,
    VoyageEmbeddingClient,
    VoyageEmbeddingError,
    embed_and_store_chunks,
    ensure_chunk_indexes,
    persist_section_based_chunks,
)
from src.ingestion.chunking import STRATEGY_FIXED_500_100, STRATEGY_SECTION_BASED
from src.models.document_chunk import DocumentChunk


@dataclass
class _FakeResponse:
    embeddings: list[list[float]]


@dataclass
class _FakeDeleteResult:
    deleted_count: int


class _FakeRateLimitError(Exception):
    http_status = 429


class _FakeAuthError(Exception):
    http_status = 401


class _FakeCursor(list):
    def sort(self, spec: Any) -> "_FakeCursor":
        del spec
        return self


class _FakeCollection:
    def __init__(self, key_field: str) -> None:
        self.key_field = key_field
        self.rows: dict[str, dict[str, Any]] = {}
        self.indexes: list[dict[str, Any]] = []

    def create_index(self, keys: Any, *, unique: bool = False, name: str = "") -> str:
        self.indexes.append({"keys": keys, "unique": unique, "name": name})
        return name

    def find(self, query: dict[str, Any], projection: dict[str, Any] | None = None) -> _FakeCursor:
        del projection
        matched = []
        for row in self.rows.values():
            ok = True
            for k, v in query.items():
                if isinstance(v, dict):
                    if "$in" in v and row.get(k) not in v["$in"]:
                        ok = False
                    if "$ne" in v and row.get(k) == v["$ne"]:
                        ok = False
                elif row.get(k) != v:
                    ok = False
            if ok:
                matched.append(dict(row))
        return _FakeCursor(matched)

    def bulk_write(self, ops: list[ReplaceOne[dict[str, Any]]], *, ordered: bool = False) -> None:
        del ordered
        for op in ops:
            key = op._filter[self.key_field]
            self.rows[key] = dict(op._doc)

    def delete_many(self, query: dict[str, Any]) -> _FakeDeleteResult:
        doc_id = query.get("document_id")
        strategy = query.get("chunking_strategy")
        excluded = set(query.get("chunk_id", {}).get("$nin", []))
        to_delete = [
            key
            for key, row in self.rows.items()
            if row.get("document_id") == doc_id
            and (strategy is None or row.get("chunking_strategy") == strategy)
            and row.get("chunk_id") not in excluded
        ]
        for key in to_delete:
            del self.rows[key]
        return _FakeDeleteResult(deleted_count=len(to_delete))

    def count_documents(self, query: dict[str, Any]) -> int:
        return len(self.find(query))


class VoyageEmbeddingClientTests(unittest.TestCase):
    """Verify batching, input_type forwarding, retries, and vector validation."""

    def test_batching_ordering_and_input_types(self) -> None:
        fake_sdk = MagicMock()
        fake_sdk.embed.side_effect = [
            _FakeResponse([[1.0, 0.0, 0.5], [2.0, 0.0, 0.5]]),
            _FakeResponse([[3.0, 0.0, 0.5]]),
            _FakeResponse([[9.0, 1.0, 0.0]]),
        ]
        client = VoyageEmbeddingClient(client=fake_sdk, model="voyage-4")

        doc_vecs = client.embed_documents(["a", "b", "c"], batch_size=2)
        self.assertEqual(doc_vecs, [[1.0, 0.0, 0.5], [2.0, 0.0, 0.5], [3.0, 0.0, 0.5]])
        self.assertEqual(client.embedding_dimension, 3)

        first_call = fake_sdk.embed.call_args_list[0]
        self.assertEqual(first_call.args[0], ["a", "b"])
        self.assertEqual(first_call.kwargs["model"], "voyage-4")
        self.assertEqual(first_call.kwargs["input_type"], "document")

        q_vec = client.embed_query("What is the RTI fee?")
        self.assertEqual(q_vec, [9.0, 1.0, 0.0])
        self.assertEqual(fake_sdk.embed.call_args_list[2].kwargs["input_type"], "query")

    def test_retry_backoff_and_exhaustion(self) -> None:
        sleeps: list[float] = []
        fake_sdk = MagicMock()
        fake_sdk.embed.side_effect = [
            _FakeRateLimitError("429"),
            _FakeRateLimitError("429"),
            _FakeResponse([[0.1, 0.2]]),
        ]
        client = VoyageEmbeddingClient(
            client=fake_sdk,
            max_retries=2,
            rate_limit_backoff_seconds=20.0,
            sleep_fn=sleeps.append,
        )
        vecs = client.embed_documents(["hello"])
        self.assertEqual(vecs, [[0.1, 0.2]])
        self.assertEqual(sleeps, [20.0, 40.0])

        # Exhausted retries raise VoyageEmbeddingError.
        failing_sdk = MagicMock()
        failing_sdk.embed.side_effect = _FakeRateLimitError("429")
        failing_client = VoyageEmbeddingClient(
            client=failing_sdk, max_retries=1, initial_backoff_seconds=0.1, sleep_fn=lambda _: None
        )
        with self.assertRaises(VoyageEmbeddingError):
            failing_client.embed_documents(["hello"])

        # Non-retryable auth error fails immediately without sleeping.
        auth_sdk = MagicMock()
        auth_sdk.embed.side_effect = _FakeAuthError("bad key secret_token")
        auth_sleeps: list[float] = []
        auth_client = VoyageEmbeddingClient(
            client=auth_sdk, max_retries=3, sleep_fn=auth_sleeps.append
        )
        with self.assertRaises(VoyageEmbeddingError) as ctx:
            auth_client.embed_documents(["hello"])
        self.assertEqual(auth_sleeps, [])
        self.assertNotIn("secret_token", str(ctx.exception))

    def test_rejects_empty_text_nan_and_dimension_mismatch(self) -> None:
        client = VoyageEmbeddingClient(client=MagicMock())
        with self.assertRaises(ValueError):
            client.embed_documents(["ok", "   "])
        self.assertEqual(client.embed_documents([]), [])

        nan_sdk = MagicMock()
        nan_sdk.embed.return_value = _FakeResponse([[0.1, float("nan")]])
        with self.assertRaises(VoyageEmbeddingError):
            VoyageEmbeddingClient(client=nan_sdk).embed_documents(["bad"])

        dim_sdk = MagicMock()
        dim_sdk.embed.side_effect = [
            _FakeResponse([[1.0, 2.0]]),
            _FakeResponse([[1.0, 2.0, 3.0]]),
        ]
        dim_client = VoyageEmbeddingClient(client=dim_sdk)
        with self.assertRaises(VoyageEmbeddingError):
            dim_client.embed_documents(["a", "b"], batch_size=1)


class EmbedChunksPipelineTests(unittest.TestCase):
    """Verify idempotent persistence, strategy guard, orphan cleanup, and dry-run safety."""

    def _seed_sections(self, secs_col: _FakeCollection) -> None:
        for n in (1, 2):
            sid = f"rti_act_2005__sec_{n}"
            secs_col.rows[sid] = {
                "section_id": sid,
                "document_id": "rti_act_2005",
                "section_number": f"Section {n}",
                "section_title": f"Title {n}",
                "content": f"Section {n}. Title {n}.—Body text for section {n}.",
                "page_number": n,
                "language": "en",
            }

    def test_persist_rejects_non_section_based_and_null_embedding(self) -> None:
        chunks_col = _FakeCollection("chunk_id")
        fixed = DocumentChunk(
            chunk_id="rti__fixed__0",
            document_id="rti_act_2005",
            section_id="rti_act_2005__sec_1",
            content="text",
            chunk_index=0,
            page_number=1,
            language="en",
            chunking_strategy=STRATEGY_FIXED_500_100,
            embedding=[0.1, 0.2],
        )
        with self.assertRaises(ValueError):
            persist_section_based_chunks([fixed], chunks_col, processed_document_ids=["rti_act_2005"])  # type: ignore[arg-type]

        null_emb = DocumentChunk(
            chunk_id="rti__sec_1__chunk_0",
            document_id="rti_act_2005",
            section_id="rti_act_2005__sec_1",
            content="text",
            chunk_index=0,
            page_number=1,
            language="en",
            chunking_strategy=STRATEGY_SECTION_BASED,
            embedding=None,
        )
        with self.assertRaises(ValueError):
            persist_section_based_chunks([null_emb], chunks_col, processed_document_ids=["rti_act_2005"])  # type: ignore[arg-type]

    def test_end_to_end_idempotent_upsert_skip_force_and_orphan_cleanup(self) -> None:
        secs_col = _FakeCollection("section_id")
        chunks_col = _FakeCollection("chunk_id")
        self._seed_sections(secs_col)

        fake_sdk = MagicMock()
        fake_sdk.embed.side_effect = lambda texts, **kw: _FakeResponse(
            [[float(i + 1), 0.5] for i in range(len(texts))]
        )
        client = VoyageEmbeddingClient(client=fake_sdk, model=DEFAULT_VOYAGE_MODEL)

        # Run 1: embeds both sections and creates indexes.
        r1 = embed_and_store_chunks(
            sections_col=secs_col,  # type: ignore[arg-type]
            chunks_col=chunks_col,  # type: ignore[arg-type]
            embedding_client=client,
            verify_db=False,
        )
        self.assertEqual(len(chunks_col.indexes), 5)
        self.assertEqual(r1.chunks_embedded, 2)
        self.assertEqual(r1.chunks_skipped, 0)
        self.assertEqual(r1.collection_count, 2)
        self.assertEqual(r1.embedding_dimension, 2)

        # Run 2 (no --force): unchanged content skipped (0 extra API calls).
        r2 = embed_and_store_chunks(
            sections_col=secs_col,  # type: ignore[arg-type]
            chunks_col=chunks_col,  # type: ignore[arg-type]
            embedding_client=client,
            verify_db=False,
        )
        self.assertEqual(r2.chunks_embedded, 0)
        self.assertEqual(r2.chunks_skipped, 2)
        self.assertEqual(r2.collection_count, 2)

        # Run 3 (--force): re-embeds both, zero duplicates.
        r3 = embed_and_store_chunks(
            force=True,
            sections_col=secs_col,  # type: ignore[arg-type]
            chunks_col=chunks_col,  # type: ignore[arg-type]
            embedding_client=client,
            verify_db=False,
        )
        self.assertEqual(r3.chunks_embedded, 2)
        self.assertEqual(r3.collection_count, 2)

        # Run 4: section 2 removed -> stale orphan chunk pruned cleanly.
        del secs_col.rows["rti_act_2005__sec_2"]
        r4 = embed_and_store_chunks(
            sections_col=secs_col,  # type: ignore[arg-type]
            chunks_col=chunks_col,  # type: ignore[arg-type]
            embedding_client=client,
            verify_db=False,
        )
        self.assertEqual(r4.orphans_deleted, 1)
        self.assertEqual(r4.collection_count, 1)

    def test_batch_checkpoint_saves_progress_and_delays_between_batches(self) -> None:
        secs_col = _FakeCollection("section_id")
        chunks_col = _FakeCollection("chunk_id")
        self._seed_sections(secs_col)

        # Fail on batch 2 -> batch 1 must already be checkpointed in chunks_col.
        fake_sdk = MagicMock()
        fake_sdk.embed.side_effect = [
            _FakeResponse([[1.0, 0.5]]),
            _FakeRateLimitError("429"),
        ]
        client = VoyageEmbeddingClient(client=fake_sdk, max_retries=0)
        sleeps: list[float] = []
        progress: list[str] = []

        with self.assertRaises(VoyageEmbeddingError):
            embed_and_store_chunks(
                batch_size=1,
                batch_delay=22.0,
                sections_col=secs_col,  # type: ignore[arg-type]
                chunks_col=chunks_col,  # type: ignore[arg-type]
                embedding_client=client,
                verify_db=False,
                sleep_fn=sleeps.append,
                progress_fn=progress.append,
            )

        self.assertEqual(chunks_col.count_documents({}), 1)
        self.assertEqual(sleeps, [22.0])
        self.assertEqual(len(progress), 1)

    def test_dry_run_makes_zero_api_or_write_calls(self) -> None:
        secs_col = _FakeCollection("section_id")
        self._seed_sections(secs_col)
        fake_sdk = MagicMock()
        client = VoyageEmbeddingClient(client=fake_sdk)

        summary = embed_and_store_chunks(
            dry_run=True,
            sections_col=secs_col,  # type: ignore[arg-type]
            embedding_client=client,
            verify_db=False,
        )
        self.assertTrue(summary.dry_run)
        self.assertEqual(summary.chunks_generated, 2)
        self.assertEqual(summary.chunks_embedded, 0)
        self.assertGreater(summary.estimated_tokens, 0)
        fake_sdk.embed.assert_not_called()

    def test_cli_help_runs_cleanly_without_runtime_warning(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-m", "src.embeddings.embed_chunks", "--help"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--dry-run", proc.stdout)
        self.assertNotIn("RuntimeWarning", proc.stderr)


if __name__ == "__main__":
    unittest.main()
