# Story 3.5: Hindi Embedding Validation

**Epic:** Epic 3 — Chunking Experiments & Embedding Pipeline  
**Status:** Completed (Verified Live — `voyage-4`, `1024` dims locked in)

---

## User Story
As a researcher, I want to verify our selected Voyage AI embedding model's Hindi-to-English cross-lingual cosine similarity retrieval on 10 real RTI and Consumer Protection queries before locking in the model and creating the MongoDB Atlas Vector Search index.

---

## Scope & Boundaries
- **In Scope:**
  - Authoring 10 realistic citizen queries in **Hindi (`hi`)** covering both Right to Information (RTI) and Consumer Protection topics (with known expected statutory sections).
  - Running Hindi-to-English cross-lingual cosine similarity retrieval in `notebooks/03_embedding_retrieval.ipynb` against the English (`language="en"`) `section_based` chunks stored in MongoDB Atlas (plus optional English-query paired comparison to measure any cross-lingual score gap).
  - Verifying whether the selected Voyage AI model retrieves the expected legal sections in top-k results, and recording a clear **go / switch-model** decision before Story 4.1 creates the Atlas Vector Search index.
- **Out of Scope:** Atlas Vector Search `$vectorSearch` index creation (Story 4.1), BM25/hybrid retrieval benchmarking (Story 4.3 — which expands the same notebook `03_embedding_retrieval.ipynb`), LLM answer generation in Hindi (Epic 5), or the full 45-question evaluation benchmark (Epic 7).

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `notebooks/03_embedding_retrieval.ipynb` | Jupyter notebook *(initial section)* | Loads embedded `section_based` chunks from MongoDB Atlas, embeds 10 Hindi test queries directly in Hindi (no pre-translation), computes cosine similarity via `numpy`/`scikit-learn`, reports top-3 retrieved sections & score distributions, and compares against equivalent English queries. |

---

## Prerequisites
- Story 3.4 completed (`section_based` chunks embedded with the candidate Voyage AI multilingual model and stored in `citizen_rights_guide.document_chunks`).
- `VOYAGE_API_KEY` and `MONGODB_URI` configured in `.env`.
- Selected Indian language confirmed as **Hindi (`hi`)** (no pre-translation step before retrieval per `.agent/context.md`).

---

## Detailed Tasks

### T3.5.1 — Author 10 Hindi Test Queries (RTI + Consumer Protection)
Create a structured query table inside `notebooks/03_embedding_retrieval.ipynb` containing **10 Hindi queries** (5 RTI + 5 Consumer Protection) paired with:
- `query_id` (`hi_q1` .. `hi_q10`)
- `domain` (`"rti"` or `"consumer"`)
- `query_hi` (natural citizen question in Devanagari Hindi)
- `query_en_reference` (English equivalent used **only** as an experimental baseline to measure any cross-lingual similarity gap — **not** fed to the Hindi retrieval pipeline)
- `expected_document_id` and `expected_section_numbers` (verified against actual MongoDB Atlas `legal_sections`, never guessed from memory)
- Coverage should include procedural, fee/penalty, deadline/timeline, appeal, and jurisdiction questions (e.g., filing an RTI, 30-day/48-hour reply rule, first appeal, consumer definition, filing a consumer complaint, Commission jurisdiction/appeals).
- *(Optional sanity check)* Include 2 off-topic Hindi queries (e.g., income tax / passport) to preview separation between in-scope and out-of-scope similarity scores.

### T3.5.2 — Validate Hindi-to-English Cross-Lingual Retrieval
In `notebooks/03_embedding_retrieval.ipynb`:
1. Load all `section_based` chunk embeddings and metadata from `document_chunks`, joined with `legal_sections` (`section_number`, `section_title`) and `legal_documents` (`title`, `document_date`).
2. Embed the 10 Hindi queries **directly in Hindi** using `VoyageEmbeddingClient.embed_query(...)` (`input_type="query"`). Do **not** translate them before embedding.
3. Compute cosine similarity between each Hindi query vector and all stored English chunk vectors using `numpy` / `scikit-learn`.
4. Display a results table for each query showing:
   - Top-3 retrieved `(document_id, section_number, section_title, cosine_score)` + snippet preview
   - Whether an expected section appeared in Top-1 / Top-3
   - Rank of the first relevant section (for computing quick Hit Rate@3 & MRR)
5. Compare Hindi-query scores vs. English-reference-query scores (mean Top-1 cosine similarity, Hit Rate@3, MRR) and plot a score comparison chart (`matplotlib`).
6. Also check **in-language** sanity (e.g., Hindi query vs. a small Hindi test phrase pair) to confirm the model properly embeds Devanagari script.
7. **Decision Gate (Markdown cell):**
   - Record the final verdict:
     - **PASS:** Keep the confirmed Voyage AI model name and exact vector dimension, and proceed to Story 4.1 (create MongoDB Atlas Vector Search index).
     - **FAIL / WEAK:** Evaluate an alternate Voyage multilingual model before creating the Atlas index (avoiding index deletion/recreation later).

---

## Acceptance Criteria
1. 10 natural Hindi test queries (5 RTI, 5 Consumer Protection) with verified ground-truth `document_id` and `section_number` are documented in `notebooks/03_embedding_retrieval.ipynb`.
2. Hindi queries are embedded **directly in Hindi** with zero pre-translation step.
3. Top-3 retrieval results, cosine similarity scores, Hit Rate@3, MRR, and Hindi-vs-English score comparison are rendered cleanly in the notebook.
4. A clear **go / switch-model** decision (with confirmed model name and vector dimension) is documented before starting Story 4.1.
5. All executed cells in the Hindi validation section run with zero errors.

---

## Verification
- Execute the Hindi validation section of `notebooks/03_embedding_retrieval.ipynb` in `.venv`.
- Confirm expected statutory sections are verified directly against `legal_sections` in MongoDB Atlas.
- Review the score gap between in-scope Hindi queries, English queries, and off-topic sanity queries to inform Story 4.2's similarity threshold.
