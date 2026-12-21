# Story 3.3: Chunking Comparison Notebook

**Epic:** Epic 3 — Chunking Experiments & Embedding Pipeline  
**Status:** Planned (Pending Review)

---

## User Story
As a researcher, I want a reproducible notebook comparing chunk counts, token length distributions, overlap behavior, and section-boundary preservation across `section_based` and `fixed_500_100` chunking so our chunking choice is backed by real corpus evidence before embedding generation.

---

## Scope & Boundaries
- **In Scope:**
  - Populating `notebooks/02_chunking_experiments.ipynb` to load `legal_documents` and `legal_sections` directly from MongoDB Atlas (no `data/processed/*.json` dependency).
  - Running both `section_based` (Story 3.1) and `fixed_500_100` (Story 3.2) chunkers **in memory**.
  - Computing summary statistics tables (`pandas`), visualizations (`matplotlib`), section-boundary purity metrics, metadata completeness checks, and qualitative spot-checks on critical RTI & Consumer Protection sections.
  - Recording a clear markdown recommendation justifying `section_based` as the primary strategy persisted to Atlas.
- **Out of Scope:** Calling Voyage AI APIs (Story 3.4), writing either chunk set to MongoDB Atlas `document_chunks`, or measuring retrieval metrics (`Hit Rate@3`, `MRR` — handled in `03_embedding_retrieval.ipynb` and `04_evaluation.ipynb`).

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `notebooks/02_chunking_experiments.ipynb` | Jupyter notebook | Loads live `LegalDocument` and `LegalSection` records from MongoDB Atlas, runs both chunking strategies in memory, compares length distributions/overlap/section purity/metadata completeness with tables and plots, and inspects concrete statutory examples. |

---

## Prerequisites
- Epic 2 completed (`legal_documents` and `legal_sections` populated in MongoDB Atlas).
- Stories 3.1 and 3.2 completed (`src/ingestion/chunking.py`).
- Dependencies already installed in `.venv`: `pandas`, `numpy`, `matplotlib`, `jupyter`, `ipykernel`.

---

## Detailed Tasks

### T3.3.1 — Implement `notebooks/02_chunking_experiments.ipynb`
Implement well-structured, reproducible notebook cells covering:
1. **Data Loading (Direct from Atlas):**
   - Connect via `src/database/mongodb_client.py` and load all `legal_documents` and `legal_sections` into validated domain objects (closing client cleanly when done).
   - Display document and section counts per Act.
2. **Run Both Strategies In Memory:**
   - Generate `section_based_chunks = chunk_sections_section_based(sections)`.
   - Generate `fixed_chunks = chunk_sections_fixed_size(sections, chunk_size=500, overlap=100)`.
   - Run `assert_section_isolation(section_based_chunks, sections)` and confirm zero violations.
3. **Quantitative Comparison Table (`pandas.DataFrame`):**
   - Compare overall and per-document metrics for `section_based` vs. `fixed_500_100`:
     - Total chunk count
     - Min / Median / Mean / P90 / Max estimated tokens & characters
     - Number and percentage of chunks crossing two or more statutory sections (section-mixing rate)
     - Metadata completeness (`document_id`, `section_id`, `page_number`, `language` non-null percentages)
     - Duplicate `chunk_id` count (must be `0`)
4. **Visualizations (`matplotlib`):**
   - Token length distribution histogram / boxplot comparing `section_based` vs. `fixed_500_100` side by side (per Act or combined).
   - Bar chart comparing section-isolated vs. cross-section-mixed chunks for both strategies.
5. **Qualitative & Edge-Case Spot-Checks:**
   - Inspect **oversized section splitting**: verify how Consumer Protection Act **Section 2 (Definitions)** and RTI Act **Section 2 (Definitions)** split under `section_based` (all sub-chunks retain `section_id`, clean clause boundaries).
   - Inspect **procedural & numerical sections**: RTI **Sections 6, 7, 19** (`30 days`, `48 hours`, appeal timelines) and CPA **Sections 34, 35, 41** — show how `fixed_500_100` may split across sections or separate a rule from its `"Section N"` heading, while `section_based` keeps each section cleanly citable.
   - Verify overlap behavior on consecutive `fixed_500_100` chunks (print overlapping token tail/head counts).
6. **Decision Summary (Markdown):**
   - Record why `section_based` is selected for MongoDB Atlas persistence (`document_chunks`), while `fixed_500_100` remains an in-memory baseline for retrieval comparison in `03_embedding_retrieval.ipynb`.
   - Note any tuning applied (e.g., chosen `max_tokens` threshold for splitting oversized sections).

---

## Acceptance Criteria
1. `notebooks/02_chunking_experiments.ipynb` executes cleanly top-to-bottom in `.venv` with zero cell errors.
2. Notebook queries MongoDB Atlas directly (no dependency on `data/processed/*.json`).
3. Side-by-side comparison table and plots cover chunk counts, token distributions, overlap behavior, metadata completeness, and section-mixing rate.
4. Spot-checks explicitly inspect oversized sections (e.g., CPA Section 2) and key procedural sections (e.g., RTI Sections 6, 7, 19).
5. Zero documents are written to `document_chunks` during this notebook.

---

## Verification
- Execute all cells of `notebooks/02_chunking_experiments.ipynb` via `.venv` (`jupyter nbconvert --to notebook --execute --inplace` or Jupyter Lab) and confirm zero errors and rendered plots/tables.
