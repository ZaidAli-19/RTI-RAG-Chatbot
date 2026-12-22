# Story 4.3: BM25 & Hybrid Retrieval Comparison

**Epic:** Epic 4 — Retrieval & MongoDB Atlas Vector Search  
**Status:** Implemented (Offline Unit Tests Passing; Live Notebook Execution Pending `.env` + `main` Merge)

---

## User Story
As a researcher, I want a `rank-bm25` keyword retriever and hybrid fusion (Atlas Vector Search + BM25) so we can empirically compare vector-only vs. hybrid retrieval and `section_based` vs. `fixed_500_100` chunking inside `notebooks/03_embedding_retrieval.ipynb` before wiring the winning retriever into Epic 5 and Epic 6.

---

## Scope & Boundaries
- **In Scope:**
  - Implementing a BM25 lexical retriever (`src/retrieval/bm25_retriever.py`) using `rank-bm25` (`BM25Okapi`) with legal-text-friendly tokenization (preserving exact section numbers like `"6"`, `"19"`, `"30"`, `"48"`, and alphanumeric legal terms).
  - Implementing hybrid fusion (`src/retrieval/hybrid_retriever.py`) combining dense Atlas Vector Search and BM25 using Reciprocal Rank Fusion (RRF) as the primary scale-invariant method (plus optional weighted normalized-score comparison helper for experiments), while preserving dense-similarity threshold refusal safety.
  - Expanding `notebooks/03_embedding_retrieval.ipynb` to compare all 4 combinations (**Vector-only vs. Hybrid** × **`section_based` vs. in-memory `fixed_500_100`**) using Hit Rate@3, MRR, and qualitative exact-term/section-number queries.
  - Unit tests (`tests/test_hybrid_retrieval.py`) validating tokenization, BM25 ranking, RRF fusion math, tie-breaking, duplicate suppression, and refusal gating offline.
- **Out of Scope:** Writing `fixed_500_100` chunks or embeddings into MongoDB Atlas (baseline stays strictly in memory inside the notebook), calling Google Gemini (Epic 5), Gradio UI changes (Epic 6), or the final 45-question evaluation suite (Epic 7 — `notebooks/04_evaluation.ipynb`).

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/retrieval/bm25_retriever.py` | Python module | Builds an in-memory `rank_bm25.BM25Okapi` index over `DocumentChunk` records (or MongoDB-loaded `section_based` chunks), with transparent legal-text tokenization and parent-metadata attachment returning `list[RetrievedChunk]`. |
| `src/retrieval/hybrid_retriever.py` | Python module | Combines dense `VectorRetriever` results and `BM25Retriever` results via Reciprocal Rank Fusion (`rrf_k=60`, configurable) — plus optional min-max weighted linear combination — and preserves the dense similarity threshold refusal check so off-topic queries cannot slip past RRF scoring. |
| `src/retrieval/__init__.py` | Package init *(updated)* | Exports `BM25Retriever`, `HybridRetriever`, `tokenize_legal_text`, and `reciprocal_rank_fusion`. |
| `notebooks/03_embedding_retrieval.ipynb` | Jupyter notebook *(updated)* | Adds the BM25 and hybrid comparison experiment matrix across both chunking strategies (`section_based` vs. in-memory `fixed_500_100`), plots Hit Rate@3 and MRR, calibrates an initial pre-LLM similarity threshold, and records the winning retrieval config for Epic 5. |
| `tests/test_hybrid_retrieval.py` | Unit tests | Tests tokenization of legal terms/numbers, BM25 exact-match ranking, RRF fusion correctness, candidate deduplication, and dense-threshold refusal behavior offline. |

---

## Prerequisites
- Story 3.2 completed (`chunk_sections_fixed_size` available for in-memory baseline comparison).
- Story 3.5 completed (10 Hindi test queries + English reference queries already established in `notebooks/03_embedding_retrieval.ipynb`).
- Story 4.2 completed (`src/retrieval/models.py` and `src/retrieval/vector_retriever.py`).
- Dependency already installed in `.venv`: `rank-bm25` (`0.2.2`).

---

## Detailed Tasks

### T4.3.1 — Implement BM25 Lexical Retriever (`src/retrieval/bm25_retriever.py`)
- Implement `tokenize_legal_text(text: str) -> list[str]`:
  - Lowercases text and preserves alphanumeric tokens including legal numbers and section identifiers (e.g., `"Section 6(1)"` -> tokens retaining `"section"`, `"6"`, `"1"`; `"48 hours"` -> `"48"`, `"hours"`).
  - Handles Devanagari / Unicode word characters safely without crashing (acknowledging that BM25 mainly boosts **exact English / numeric / Latin** queries while dense multilingual vectors handle Hindi-to-English matching).
- Implement `BM25Retriever`:
  - Accepts `chunks: list[DocumentChunk]` and optional parent metadata maps (`documents_by_id`, `sections_by_id`) — or a convenience constructor loading `section_based` chunks from MongoDB Atlas once at startup.
  - Builds `BM25Okapi(tokenized_corpus)` in memory.
  - `retrieve(query: str, *, top_k: int = 10, document_id: str | None = None) -> list[RetrievedChunk]` returns results sorted by descending BM25 score (excluding zero-score docs unless fewer than needed, documented clearly).
  - Rejects empty corpus or invalid `top_k < 1` clearly.

### T4.3.2 — Implement Hybrid Fusion (`src/retrieval/hybrid_retriever.py`)
- Implement `reciprocal_rank_fusion(dense_results, bm25_results, *, rrf_k: int = 60, dense_weight: float = 1.0, bm25_weight: float = 1.0, top_k: int = 5) -> list[RetrievedChunk]`:
  - Deduplicates candidates by `chunk_id`.
  - Computes `score = dense_weight / (rrf_k + dense_rank) + bm25_weight / (rrf_k + bm25_rank)` (`1`-based ranks; absent list contributes `0.0`).
  - Deterministic tie-breaking (e.g., higher dense similarity score first, then `chunk_id`).
- *(Optional experimental helper)* Implement `weighted_score_fusion(...)` using min-max normalized scores so the notebook can contrast RRF vs. linear score blending.
- Implement `HybridRetriever`:
  - Queries both `VectorRetriever` (with expanded `candidate_k`, e.g., `max(top_k * 3, 15)`) and `BM25Retriever`.
  - **Critical Refusal Safety:** Evaluate the **dense similarity threshold** against the raw Atlas `max_score` (from `VectorRetriever`) *before* returning fused results — never apply a threshold directly to rank-based RRF scores, because RRF scores depend only on rank position even for completely off-topic queries!
  - If `dense_response.is_refused` is `True`, return `RetrievalResponse(..., is_refused=True, refusal_message="not found in the documents")` immediately.
  - Note bilingual behavior: for **Hindi** queries against an **English** corpus, BM25 will typically return near-zero lexical matches (unless numbers like `"6"`, `"19"`, `"30"` appear), so RRF gracefully preserves dense cross-lingual vector ranking instead of corrupting it.

### T4.3.3 — Compare Vector-Only vs. Hybrid & Chunking Strategies in `notebooks/03_embedding_retrieval.ipynb`
Expand `notebooks/03_embedding_retrieval.ipynb` with a controlled **2 × 2 comparison experiment** (plus a mini English query set including exact section-number & fee/timeline queries):
1. **`section_based` + Atlas Vector Search** (dense only)
2. **`section_based` + Hybrid (Atlas Vector Search + BM25 RRF)**
3. **`fixed_500_100` (in-memory) + Dense Vector Search** (`numpy` / `scikit-learn` cosine similarity — embeddings computed in memory or cached in notebook memory, **never** written to Atlas)
4. **`fixed_500_100` (in-memory) + Hybrid (Dense + BM25 RRF)**

Measure and plot (`pandas` + `matplotlib`):
- **Hit Rate@3** and **MRR** for English queries (especially exact section queries like `"Section 6"`, `"Section 19"`, `"30 days"`, `"48 hours"`), Hindi queries (from Story 3.5), and combined scores.
- Score distribution separating **in-scope** (English & Hindi) vs. **out-of-scope** queries on the Atlas `[0, 1]` cosine scale — record an evidence-based initial `similarity_threshold` for Epic 5.
- Qualitative error analysis: where hybrid helps (exact legal terms / section numbers), where `section_based` outperforms `fixed_500_100` (clean single-section citations without blended text), and any Hindi edge cases.
- **Architecture Decision Cell:** Record which retrieval configuration (`vector_only` vs. `hybrid` + `section_based`) proceeds into Epic 5 and Epic 6.

### T4.3.4 — Unit Tests (`tests/test_hybrid_retrieval.py`)
- Test `tokenize_legal_text()` keeps section numbers/timelines (`"Section 6(1)"`, `"30 days"`, `"48 hours"`) and handles Devanagari input cleanly.
- Test `BM25Retriever` ranks an exact-term/section match above unrelated chunks and honors optional `document_id` filtering.
- Test `reciprocal_rank_fusion()` math on overlapping and disjoint lists, candidate deduplication by `chunk_id`, weight sensitivity, and deterministic tie-breaking.
- Test `HybridRetriever` refuses off-topic queries when the underlying `VectorRetriever` flags `is_refused=True` (even if BM25 returns lexical overlaps like `"the"` or `"act"`).

---

## Acceptance Criteria
1. `src/retrieval/bm25_retriever.py` and `src/retrieval/hybrid_retriever.py` exist with zero LLM calls and zero wrapper frameworks.
2. `HybridRetriever` preserves the pre-LLM dense similarity threshold refusal guardrail (never thresholding raw RRF scores).
3. `notebooks/03_embedding_retrieval.ipynb` cleanly runs the 2 × 2 comparison (**Vector vs. Hybrid** × **`section_based` vs. in-memory `fixed_500_100`**), visualizes Hit Rate@3 and MRR, and documents an evidence-based initial threshold and winning retriever config.
4. `fixed_500_100` baseline data is never written to MongoDB Atlas `document_chunks`.
5. All unit tests in `tests/test_hybrid_retrieval.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_hybrid_retrieval.py`.
- Execute `notebooks/03_embedding_retrieval.ipynb` top-to-bottom in `.venv` and confirm zero cell errors and rendered comparison tables/charts.
