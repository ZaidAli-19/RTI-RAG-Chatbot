# Story 3.2: Fixed-Size Chunking (Experimental Comparison)

**Epic:** Epic 3 — Chunking Experiments & Embedding Pipeline  
**Status:** Planned (Pending Review)

---

## User Story
As a RAG engineer, I want a fixed-size baseline chunker (`500` tokens, `100` overlap) running in memory so we can empirically compare its retrieval accuracy and section-boundary purity against our primary section-based chunking strategy.

---

## Scope & Boundaries
- **In Scope:**
  - Implementing a fixed-size sliding-window chunker (`chunk_size=500`, `overlap=100`, `chunking_strategy="fixed_500_100"`) inside `src/ingestion/chunking.py` (or dedicated helper function) producing validated `DocumentChunk` objects.
  - Preserving `document_id`, `page_number`, `language`, and identifiable section metadata (`section_id` when the chunk originates from a single section, or primary/starting `section_id` with full overlapping section IDs tracked for evaluation analysis).
  - Running strictly **in memory** for notebook comparison experiments (never persisted to MongoDB Atlas `document_chunks` and never exposed as a UI toggle).
  - Unit tests (`tests/test_chunking.py`) validating window size, overlap stride, edge cases, and metadata completeness.
- **Out of Scope:** Storing `fixed_500_100` chunks in MongoDB Atlas `document_chunks`, embedding persistence to Atlas (Story 3.4 stores **only** `section_based` chunks per architectural decision), or notebook plotting/analysis (Story 3.3).

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/ingestion/chunking.py` | Python module *(updated)* | Adds `STRATEGY_FIXED_500_100 = "fixed_500_100"` and `chunk_sections_fixed_size(...)` using a sliding window (`chunk_size=500`, `overlap=100`) with full section-overlap tracking for benchmarking. |
| `src/ingestion/__init__.py` | Package init *(updated)* | Exports `STRATEGY_FIXED_500_100` and `chunk_sections_fixed_size` cleanly for experiment notebooks. |
| `tests/test_chunking.py` | Unit tests *(updated)* | Verifies token window size, exact overlap behavior (`stride = 400`), short-document handling, invalid-parameter guards (`overlap >= chunk_size`), and cross-section overlap diagnostics. |

---

## Prerequisites
- Story 3.1 completed (`src/ingestion/chunking.py` with shared token estimator and `DocumentChunk` conventions).
- `LegalSection` records available from MongoDB Atlas (`legal_sections`) or synthetic fixtures in tests.
- Note: Do **not** import `langchain-text-splitters`; implement the sliding window directly in pure Python.

---

## Detailed Tasks

### T3.2.1 — Implement Fixed-Size Chunker (`chunk_size=500`, `overlap=100`)
- Define constant `STRATEGY_FIXED_500_100: str = "fixed_500_100"`.
- Implement `chunk_sections_fixed_size(sections: list[LegalSection], *, chunk_size: int = 500, overlap: int = 100) -> list[DocumentChunk]`:
  - Validate `chunk_size > 0`, `overlap >= 0`, and `overlap < chunk_size` (raise `ValueError` otherwise).
  - Group `sections` by `document_id` preserving statutory order (do **not** mix two different Acts/documents in one chunk).
  - Build a token stream per document that tracks for every token its source `section_id` and `page_number`.
  - Slide a window of `chunk_size` tokens with step `stride = chunk_size - overlap` (`400` tokens by default).
  - For each window, create a `DocumentChunk`:
    - `chunk_id`: `f"{document_id}__fixed_500_100__chunk_{chunk_index}"` (deterministic).
    - `document_id`: parent document ID.
    - `section_id`: the single originating `section_id` if the window falls inside one section, or the **starting / primary** `section_id` when the window spans multiple sections (since `DocumentChunk.section_id` is `Optional[str]`).
    - `page_number`: starting `page_number` of the window (when available).
    - `chunk_index`: `0`-based sequential index per document.
    - `language`: document language code.
    - `chunking_strategy`: `"fixed_500_100"`.
    - `embedding`: `None` (embeddings for baseline comparison are generated in memory inside `03_embedding_retrieval.ipynb`, never written to Atlas).
- Also provide a lightweight companion helper (e.g., `measure_section_mixing(...) -> dict`) returning exact per-chunk `source_section_ids: list[str]` so Story 3.3 (`02_chunking_experiments.ipynb`) can quantify how many `fixed_500_100` chunks cross a section boundary without modifying the `DocumentChunk` schema.

### T3.2.2 — Unit Tests (`tests/test_chunking.py`)
- Test exact window length (`<= 500` tokens) and exact overlap continuity (`100` shared tokens between adjacent chunks).
- Test that a document shorter than `500` tokens produces exactly 1 chunk.
- Test that invalid arguments (`chunk_size <= 0`, `overlap < 0`, `overlap >= chunk_size`) raise `ValueError`.
- Test that two distinct `document_id`s are never merged into one fixed-size chunk.
- Test that cross-section windows preserve valid `section_id` metadata and are accurately counted as mixed-section chunks by the diagnostic helper.

---

## Acceptance Criteria
1. `chunk_sections_fixed_size()` produces validated `DocumentChunk` records with `chunking_strategy="fixed_500_100"`, `chunk_size=500`, `overlap=100`, and `embedding=None`.
2. Two distinct documents (`document_id`) are never mixed in the same chunk.
3. Cross-section overlap can be accurately measured for comparison in `notebooks/02_chunking_experiments.ipynb`.
4. `fixed_500_100` chunks remain strictly in memory and are **not** written to MongoDB Atlas `document_chunks`.
5. All unit tests in `tests/test_chunking.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_chunking.py`.
- Confirm the `document_chunks` MongoDB collection is untouched by this story.
