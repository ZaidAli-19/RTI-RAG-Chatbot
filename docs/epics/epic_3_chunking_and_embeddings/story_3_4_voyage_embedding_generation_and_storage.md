# Story 3.4: Voyage AI Embedding Generation & Storage

**Epic:** Epic 3 — Chunking Experiments & Embedding Pipeline  
**Status:** Planned (Pending Review)

---

## User Story
As a RAG engineer, I want a reliable, batched Voyage AI embedding client and an idempotent indexing pipeline that embeds our primary `section_based` `DocumentChunk` records and persists them into MongoDB Atlas `document_chunks` so the corpus is ready for Atlas Vector Search.

---

## Scope & Boundaries
- **In Scope:**
  - Selecting and documenting the multilingual-capable Voyage AI embedding model (e.g., `voyage-multilingual-2` or currently recommended multilingual Voyage model — confirmed against live Voyage AI API / docs before locking in) and recording its exact output vector dimension (`embedding_dim`).
  - Building `src/embeddings/voyage_client.py` using the `voyageai` SDK with `input_type` support (`"document"` for corpus chunks, `"query"` for user questions), batching, exponential backoff retry, and rate-limit handling.
  - Building an idempotent chunk-embedding & MongoDB persistence script (`src/embeddings/embed_chunks.py`) that loads `legal_sections` from MongoDB Atlas, runs `section_based` chunking (Story 3.1), generates Voyage AI embeddings, populates `DocumentChunk.embedding`, ensures indexes, and upserts **only `section_based` chunks** into `document_chunks` (with `--dry-run` preview support).
  - Unit tests (`tests/test_voyage_embeddings.py`) using mocked Voyage AI and PyMongo clients (zero live API calls or DB writes in unit tests).
- **Out of Scope:** Persisting `fixed_500_100` chunks to MongoDB Atlas (remains in-memory for experiment notebooks only), validating Hindi cross-lingual quality with 10 queries (Story 3.5), or creating the Atlas Vector Search index (Story 4.1).

---

## Files Created & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/embeddings/voyage_client.py` | Python module | Wraps `voyageai.Client` using `VOYAGE_API_KEY` from `src/config.py`. Provides batched `embed_documents(...)` (`input_type="document"`) and `embed_query(...)` (`input_type="query"`), dimension verification, and retry/backoff for transient rate limits or network errors. |
| `src/embeddings/embed_chunks.py` | Python module + CLI | End-to-end idempotent pipeline (`python -m src.embeddings.embed_chunks`) reading `legal_sections` from Atlas, creating `section_based` `DocumentChunk`s, generating embeddings in batches, verifying uniform non-empty float vectors, ensuring unique indexes, and upserting into `document_chunks` with stale-chunk cleanup and `--dry-run` support. |
| `src/embeddings/__init__.py` | Package init *(updated)* | Exports `VoyageEmbeddingClient`, default model constant, and embedding pipeline helpers cleanly. |
| `tests/test_voyage_embeddings.py` | Unit tests | Tests batching, `input_type` forwarding, retry/rate-limit handling, dimension mismatch errors, idempotent upserts, stale-chunk cleanup, and `--dry-run` safety using mocks. |

---

## Prerequisites
- Story 1.2 & Story 1.4 completed (`VOYAGE_API_KEY` and `MONGODB_URI` configured in `.env`; live Atlas connection verified).
- Story 3.1 & Story 3.3 completed (`section_based` chunking implemented and tuned).
- Dependency already installed in `.venv`: `voyageai` (`0.6.1`).

---

## Detailed Tasks

### T3.4.1 — Select Voyage AI Multilingual Model & Confirm Vector Dimension
- Verify available multilingual-capable Voyage AI models accessible with the project's `VOYAGE_API_KEY` (specifically checking `voyage-multilingual-2`, plus newer Voyage multilingual offerings if supported by `voyageai 0.6.1`).
- Confirm and record:
  - Exact model name (e.g., `DEFAULT_VOYAGE_MODEL = "voyage-multilingual-2"` — configurable via parameter / optional env var without hardcoding secrets).
  - Exact output vector dimension (e.g., `1024`) returned by a live smoke test.
  - Max batch size & per-request token limits (important for free-tier rate limits / TPM).
- Note: **Do not finalize** the Atlas Vector Search index (Story 4.1) until Story 3.5 validates Hindi-to-English retrieval quality with this model.

### T3.4.2 — Implement Voyage AI Batch Embedding Client (`src/embeddings/voyage_client.py`)
- Read `VOYAGE_API_KEY` via `src/config.get_required_env("VOYAGE_API_KEY")` (never log or expose the key).
- Implement `VoyageEmbeddingClient`:
  - `embed_texts(texts: list[str], *, input_type: str = "document", batch_size: int = 32) -> list[list[float]]`
    - Rejects empty strings clearly before calling the API.
    - Splits inputs into batches respecting `batch_size`.
    - Handles HTTP 429 / transient rate-limit / temporary server errors with bounded exponential backoff retries and informative error messages.
    - Preserves strict 1-to-1 ordering between input texts and returned vectors.
    - Verifies every returned vector is non-empty, finite (`math.isfinite`), and has consistent dimension across the batch.
  - Convenience wrappers:
    - `embed_documents(texts: list[str], ...) -> list[list[float]]` (`input_type="document"`)
    - `embed_query(query: str) -> list[float]` (`input_type="query"`)
  - Expose `embedding_dimension` property (recorded from confirmed model spec or first verified response).
  - Allow injecting a mock client object for clean offline unit testing.

### T3.4.3 — Populate `DocumentChunk.embedding` & Persist `section_based` Chunks to MongoDB Atlas
- Implement `src/embeddings/embed_chunks.py` (`python -m src.embeddings.embed_chunks`):
  - Ensure indexes on `document_chunks`:
    - Unique index on `chunk_id`.
    - Non-unique indexes on `document_id`, `section_id`, `chunking_strategy`, and `language`.
  - Load `LegalSection` records from MongoDB Atlas `legal_sections` (with optional `--document-id` filter).
  - Generate `section_based` chunks via `chunk_sections_section_based(...)` and run `assert_section_isolation(...)`.
  - **Enforce storage decision:** Raise an error if any chunk passed to persistence does not have `chunking_strategy == "section_based"`. (`fixed_500_100` chunks stay strictly in memory for notebooks.)
  - In `--dry-run` mode: print document count, section count, chunk count, estimated total tokens, and selected model name — making **zero** Voyage AI API calls and **zero** MongoDB writes.
  - Skip-or-recompute option (e.g., `--force` flag to re-embed all chunks when switching models; otherwise upsert cleanly).
  - Embed chunk texts via `VoyageEmbeddingClient.embed_documents(...)`, attach vectors to `DocumentChunk.embedding`, validate every `DocumentChunk` via `to_dict()`, and upsert idempotently using `ReplaceOne({"chunk_id": chunk.chunk_id}, chunk.to_dict(), upsert=True)`.
  - Delete stale orphaned `section_based` chunks for each processed `document_id` whose `chunk_id` is no longer produced (preventing outdated chunks after chunker parameter updates).
  - Log a summary: processed documents, chunk count, embedding model name, confirmed vector dimension, and final `document_chunks` collection count.

### T3.4.4 — Unit Tests (`tests/test_voyage_embeddings.py`)
- Test batch splitting, exact ordering preservation, and `input_type="document"` vs. `"query"` forwarding.
- Test retry/backoff on simulated rate-limit exceptions and clear failure once max retries are exhausted.
- Test validation rejection for mismatched vector dimensions, empty text input, or `NaN`/`Inf` values.
- Test `embed_chunks` idempotent upsert, stale-chunk cleanup, rejection of non-`section_based` chunks, and `--dry-run` safety using mocked PyMongo collections.

---

## Acceptance Criteria
1. Exact Voyage AI multilingual model name and output vector dimension are confirmed and recorded.
2. `src/embeddings/voyage_client.py` batches requests, sets `input_type` appropriately (`"document"` / `"query"`), handles rate limits with retries, and validates returned vector dimensions.
3. Running `python -m src.embeddings.embed_chunks` persists **only** `section_based` chunks into `citizen_rights_guide.document_chunks`, each with a non-null, finite float `embedding` of uniform dimension.
4. Re-running `embed_chunks` produces zero duplicate `chunk_id`s in `document_chunks`.
5. All unit tests in `tests/test_voyage_embeddings.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_voyage_embeddings.py`.
- Run `.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks --dry-run` to inspect chunk count and token estimate before spending API quota.
- Run `.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks` against live Voyage AI & MongoDB Atlas; verify collection count, uniform `len(embedding)`, zero `null` embeddings, and confirm all stored chunks have `chunking_strategy == "section_based"`.
