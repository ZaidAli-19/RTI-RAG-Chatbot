# Story 4.2: Dense Retrieval & Pre-LLM Similarity Threshold

**Epic:** Epic 4 — Retrieval & MongoDB Atlas Vector Search  
**Status:** Implemented (Offline Unit Tests Passing; Live Atlas Smoke Test Pending `.env` + `main` Merge)

---

## User Story
As a RAG engineer, I want native MongoDB Atlas `$vectorSearch` retrieval enriched with parent document/section metadata and guarded by a strict pre-LLM similarity cutoff so off-topic or unanswerable questions are refused immediately without calling Google Gemini.

---

## Scope & Boundaries
- **In Scope:**
  - Defining typed retrieval result models (`RetrievedChunk`, `RetrievalResponse`) inside `src/retrieval/`.
  - Implementing the MongoDB Atlas `$vectorSearch` aggregation query builder (`src/retrieval/vector_retriever.py`) returning top-k results with `vectorSearchScore`, chunk text, and joined parent `LegalDocument` (`title`, `document_date`, `source_url`, `act_year`) and `LegalSection` (`section_number`, `section_title`) metadata.
  - Supporting optional pre-filters (`language`, `chunking_strategy="section_based"`, `document_id`).
  - Implementing a configurable pre-LLM similarity threshold guardrail: if no chunks are returned or `max_score < min_similarity_threshold`, immediately return a structured refusal (`is_refused=True`, `refusal_message="not found in the documents"`) without invoking Gemini.
  - Unit tests (`tests/test_vector_retrieval.py`) validating pipeline construction, metadata hydration, filter handling, and threshold refusal offline using mocked PyMongo & Voyage AI clients.
- **Out of Scope:** Calling Google Gemini (Epic 5), BM25 or hybrid fusion (Story 4.3), Gradio UI wiring (Epic 6), or full 45-question threshold tuning (Epic 7 — initial calibration is done in `03_embedding_retrieval.ipynb`).

---

## Files Created & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/retrieval/models.py` | Python module | Shared dataclasses (`RetrievedChunk`, `RetrievalResponse`) used by dense vector retrieval (Story 4.2), BM25, and hybrid retrieval (Story 4.3) so downstream Gemini generation (Epic 5) consumes one consistent contract. |
| `src/retrieval/vector_retriever.py` | Python module | Builds `$vectorSearch` aggregation pipelines, embeds user queries via `VoyageEmbeddingClient.embed_query(...)`, hydrates parent `legal_documents` and `legal_sections` metadata, and enforces the pre-LLM similarity threshold check. |
| `src/retrieval/__init__.py` | Package init *(updated)* | Exports `RetrievedChunk`, `RetrievalResponse`, `VectorRetriever`, `DEFAULT_VECTOR_INDEX_NAME`, and `DEFAULT_REFUSAL_MESSAGE`. |
| `tests/test_vector_retrieval.py` | Unit tests | Tests `$vectorSearch` stage structure, optional metadata filters, Atlas score extraction, parent metadata enrichment (including `document_date` and `section_number`), empty results, and pre-LLM threshold refusal offline. |

---

## Prerequisites
- Story 3.4 completed (`src/embeddings/voyage_client.py` and embedded `section_based` chunks in Atlas).
- Story 4.1 completed (`document_chunks_vector_index` is `READY` in MongoDB Atlas).
- Note: Atlas Vector Search `cosine` similarity scores are scaled to **`[0, 1]`** via `(1 + cos(a, b)) / 2`, whereas raw `numpy`/`scikit-learn` cosine similarity is in **`[-1, 1]`**. Document this clearly so the threshold is calibrated on the exact Atlas scale.

---

## Detailed Tasks

### T4.2.1 — Implement `$vectorSearch` Query Builder & Metadata Hydration
- Create `src/retrieval/models.py`:
  - `RetrievedChunk`: `chunk_id`, `document_id`, `section_id`, `content`, `chunk_index`, `page_number`, `language`, `chunking_strategy`, `score`, `document_title`, `document_date`, `act_year`, `source_url`, `section_number`, `section_title`, plus optional `retrieval_method` / component scores (supporting Story 4.3 cleanly).
  - `RetrievalResponse`: `query`, `results: list[RetrievedChunk]`, `max_score: float`, `threshold: float`, `is_refused: bool`, `refusal_message: Optional[str]`, `retrieval_method: str`.
- Create `src/retrieval/vector_retriever.py`:
  - Define constant `DEFAULT_VECTOR_INDEX_NAME = "document_chunks_vector_index"` and `DEFAULT_REFUSAL_MESSAGE = "not found in the documents"`.
  - Implement `build_vector_search_pipeline(query_vector, *, top_k=5, num_candidates=50, index_name=DEFAULT_VECTOR_INDEX_NAME, chunking_strategy="section_based", language=None, document_id=None) -> list[dict]`:
    - `$vectorSearch` stage on `path="embedding"`, validating `num_candidates >= top_k` and non-empty `query_vector`.
    - Adds `filter` object only when filter fields are specified (`chunking_strategy`, `language`, `document_id`). Note: default `language=None` so Hindi queries match stored English chunks (`language="en"`) cross-lingually unless a caller explicitly filters by language.
    - `$project` stage returning chunk fields (excluding raw `embedding` array to save bandwidth) and `score: {"$meta": "vectorSearchScore"}`.
  - Hydrate parent metadata in batch from `legal_documents` and `legal_sections` (or via `$lookup` stages — batch lookup by unique `document_id` / `section_id` keeps pipelines readable and easy to unit-test) so every `RetrievedChunk` carries `document_title`, `document_date`, `act_year`, `source_url`, `section_number`, and `section_title`.
  - Validate `top_k >= 1` and handle missing parent metadata gracefully (raise clear error or flag warning rather than silently returning `"Section Unknown"`).

### T4.2.2 — Implement Configurable Pre-LLM Similarity Threshold Guardrail
- Accept `similarity_threshold: float` (default read from a documented constant, validated in `[0.0, 1.0]`, tunable per experiment in `03_embedding_retrieval.ipynb` and `04_evaluation.ipynb`).
- In `VectorRetriever.retrieve(query: str, *, top_k: int = 5, similarity_threshold: float | None = None, ...) -> RetrievalResponse`:
  - Reject blank queries cleanly (`ValueError`).
  - Embed query via `VoyageEmbeddingClient.embed_query(query)` (`input_type="query"`).
  - Execute `$vectorSearch` aggregation and compute `max_score = max((r.score for r in results), default=0.0)`.
  - **Refusal check:** If `results` is empty **or** `max_score < threshold`:
    - Return `RetrievalResponse(..., results=[], max_score=max_score, threshold=threshold, is_refused=True, refusal_message="not found in the documents")`.
    - Guarantee that downstream LLM code checks `is_refused` and **never** calls Gemini on refused queries.
  - Otherwise return `RetrievalResponse(..., is_refused=False, refusal_message=None)` ordered by descending `score`.
  - *(Note: When inspecting scores across in-scope English, in-scope Hindi, and out-of-scope queries in Story 4.3, pick a conservative initial threshold reflecting Atlas's `[0, 1]` cosine scale.)*

### T4.2.3 — Unit Tests (`tests/test_vector_retrieval.py`)
- Test `$vectorSearch` pipeline builder generates exact expected keys (`index`, `path`, `queryVector`, `numCandidates`, `limit`, optional `filter`, `$project` excluding `embedding` and projecting `vectorSearchScore`).
- Test default `language=None` allows cross-lingual Hindi-to-English retrieval, and explicit `document_id` / `language` filters attach cleanly.
- Test parent `LegalDocument` and `LegalSection` metadata hydration populates `document_date`, `document_title`, `section_number`, and `section_title`.
- Test empty result list and below-threshold `max_score` return `is_refused=True` with `refusal_message="not found in the documents"` and empty `results`.
- Test above-threshold results return `is_refused=False` ordered by descending similarity score.
- Test invalid parameters (`top_k < 1`, `num_candidates < top_k`, `similarity_threshold` outside `[0, 1]`, blank query) raise `ValueError`.

---

## Acceptance Criteria
1. `src/retrieval/vector_retriever.py` executes native MongoDB Atlas `$vectorSearch` queries without loading the full vector array back over the wire.
2. Every returned `RetrievedChunk` includes `score`, `content`, `page_number`, `section_number`, `section_title`, `document_title`, `document_date`, and `source_url`.
3. Cross-lingual Hindi queries match English chunks by default (`language=None`).
4. Any query with zero results or `max_score < similarity_threshold` immediately returns `is_refused=True` and `"not found in the documents"` with zero Gemini API calls.
5. All unit tests in `tests/test_vector_retrieval.py` pass in `.venv`, and a live smoke test confirms expected matches on RTI & Consumer Protection queries.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_vector_retrieval.py`.
- Run a quick live read-only smoke query in `.venv` against MongoDB Atlas (1 in-scope English RTI query, 1 in-scope Hindi query, and 1 off-topic query) confirming citations/dates populate and the off-topic query scores below threshold.
