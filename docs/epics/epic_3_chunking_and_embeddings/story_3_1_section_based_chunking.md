# Story 3.1: Section-Based Chunking (Primary Strategy)

**Epic:** Epic 3 — Chunking Experiments & Embedding Pipeline  
**Status:** Planned (Pending Review)

---

## User Story
As a RAG engineer, I want section-isolated `DocumentChunk` records generated from `LegalSection` objects stored in MongoDB Atlas so every citation accurately reads `"Section N"` and no chunk ever blends rules from two different statutory sections.

---

## Scope & Boundaries
- **In Scope:**
  - Implementing a deterministic section-based chunker (`src/ingestion/chunking.py`) that produces validated `DocumentChunk` instances with `chunking_strategy="section_based"`.
  - Keeping short and standard-sized statutory sections as a single chunk.
  - Sub-splitting oversized sections (e.g., Consumer Protection Act **Section 2 — Definitions**, ~25,856 chars / ~6,464 tokens spanning pp. 6–14; RTI Act **Section 2 — Definitions**, ~4,421 chars / ~1,105 tokens) strictly **within the same `section_id`** along clause/subsection/paragraph boundaries while preserving `document_id`, `section_id`, `page_number`, and `language`.
  - Enforcing strict boundary assertions so no chunk ever combines text from two distinct `LegalSection` records.
  - Unit tests (`tests/test_chunking.py`) covering normal sections, oversized section splitting, metadata preservation, determinism, and cross-section isolation (with zero database or API calls).
- **Out of Scope:** Fixed-size `500`/`100` experimental chunking (Story 3.2), notebook analysis (Story 3.3), generating Voyage AI embeddings or persisting chunks to MongoDB Atlas (Story 3.4), or touching `data/processed/`.

---

## Files Created & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/ingestion/chunking.py` | Python module | Implements the primary section-based chunker (`chunk_sections_section_based(...)`) and shared chunking helpers (deterministic token estimator, clean boundary splitter, cross-section purity assertions) producing validated `DocumentChunk` objects. |
| `src/ingestion/__init__.py` | Package init *(updated)* | Exports public section-based chunking functions and strategy constants (e.g., `STRATEGY_SECTION_BASED = "section_based"`). |
| `tests/test_chunking.py` | Unit tests | Tests short sections, oversized section sub-splitting (CPA Section 2–style definition blocks), deterministic `chunk_id` / `chunk_index` generation, metadata preservation, and zero cross-section mixing offline. |

---

## Prerequisites
- Epic 1 completed (`src/models/legal_section.py`, `src/models/document_chunk.py`).
- Epic 2 completed (`legal_documents` and `legal_sections` populated and audited in MongoDB Atlas via `notebooks/01_document_exploration.ipynb`).
- Note: Do **not** import `langchain-text-splitters` (present transitively in `.venv` via `voyageai`) or any orchestration framework; implement splitting directly in pure Python.

---

## Detailed Tasks

### T3.1.1 — Implement Section-Based Chunker (`src/ingestion/chunking.py`)
- Define constant `STRATEGY_SECTION_BASED: str = "section_based"`.
- Implement a lightweight, dependency-free token estimator helper (e.g., whitespace/regex-based token approximation documented clearly, used consistently across Stories 3.1–3.3).
- Implement `chunk_sections_section_based(sections: list[LegalSection], *, max_tokens: int = 800, overlap_paragraphs: int = 0) -> list[DocumentChunk]`:
  - Assign deterministic `chunk_id`s: `f"{section.section_id}__chunk_{chunk_index}"` (e.g., `"rti_act_2005__sec_6__chunk_0"`).
  - Use `0`-based `chunk_index` reset per `section_id`.
  - Keep `embedding=None` until populated by Voyage AI in Story 3.4.
  - Set `chunking_strategy="section_based"` and preserve `document_id`, `section_id`, `page_number`, and `language`.
  - Ensure every generated chunk passes `DocumentChunk(...)` validation.
  - Prefix optional split metadata context safely or keep clean statutory text without losing leading `"Section N"` / subsection markers when a long section is split into multiple chunks (document the choice explicitly).

### T3.1.2 — Handle Oversized Sections at Paragraph / Subsection Boundaries
- Keep any section with estimated tokens `<= max_tokens` as a **single chunk**.
- Split oversized sections strictly within that single `LegalSection` in priority order:
  1. Paragraph breaks (`\n\n`).
  2. Numbered/lettered statutory clause or subsection boundaries (e.g., `(1)`, `(2)`, `(a)`, `(i)` — critical for CPA Section 2 Definitions).
  3. Sentence boundaries as a fallback if a single clause still exceeds `max_tokens`.
- Preserve `document_id`, `section_id`, `page_number`, and `language` on every resulting sub-chunk. *(If a section spans multiple pages, record the section's starting `page_number` unless per-sub-chunk page mapping is available.)*
- Preserve legal numbers, deadlines, fees, and bracketed amended text (`[...]`) intact—never split mid-number or mid-sentence when a cleaner boundary exists.

### T3.1.3 — Enforce Strict Section-Isolation Assertions
- Add an explicit validator helper `assert_section_isolation(chunks: list[DocumentChunk], sections: list[LegalSection]) -> None`:
  - Verifies every chunk has a non-null `section_id` referencing an existing `LegalSection`.
  - Verifies every chunk's `document_id` matches its parent `LegalSection.document_id`.
  - Verifies every chunk's text (accounting for whitespace normalization) is a strict substring / ordered slice of **only** its single parent `LegalSection.content`—never combining text from two distinct `LegalSection`s.
  - Verifies no duplicate `chunk_id`s exist across the returned chunk list.
- Call this assertion inside the chunker (or verification helper) before returning chunks for persistence.

### T3.1.4 — Unit Tests (`tests/test_chunking.py`)
- Test short and normal sections stay as single chunks with `chunk_index=0`.
- Test an oversized multi-clause definitions section (modeled after CPA Section 2) splits cleanly into multiple chunks all sharing the exact same `section_id`, `document_id`, `page_number`, and `language`, with sequential `chunk_index` (`0, 1, 2, ...`).
- Test that `assert_section_isolation(...)` passes on valid output and raises `AssertionError` / `ValueError` if a chunk mixes content from two sections or has a mismatched `document_id`.
- Test deterministic re-runs produce identical `chunk_id`s and chunk contents.

---

## Acceptance Criteria
1. `chunk_sections_section_based()` generates validated `DocumentChunk` records with `chunking_strategy="section_based"` and `embedding=None`.
2. Short sections remain single chunks; oversized sections (including CPA Section 2 and RTI Section 2) split cleanly along paragraph/subsection/clause boundaries without exceeding the configured token ceiling (except when an indivisible line forces fallback).
3. Zero chunks combine text from two distinct `LegalSection` records, verified by `assert_section_isolation()`.
4. Re-running the chunker on the same input produces identical `chunk_id`s, `chunk_index` values, and text.
5. All unit tests in `tests/test_chunking.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_chunking.py`.
- Confirm zero database writes and zero Voyage AI API calls occur inside `src/ingestion/chunking.py` and its unit tests.
