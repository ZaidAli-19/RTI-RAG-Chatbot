# Story 7.3: Model Card & Final `README.md` Update

**Epic:** Epic 7 — Evaluation, Model Card & Final Documentation  
**Status:** Planned (Pending Review)

---

## User Story
As a maintainer, I want `models/model_card.md` and `README.md` to accurately reflect the finished system, exact model choices, measured evaluation metrics, known limitations, and run instructions so anyone reviewing or running the project gets completely truthful, reproducible documentation.

---

## Scope & Boundaries
- **In Scope:**
  - Writing `models/model_card.md` documenting the exact Voyage AI embedding model + dimension, Google Gemini model (free-tier note), data sources with provenance/dates, actual evaluation scores from `notebooks/04_evaluation.ipynb`, failure modes, data gaps, privacy considerations, and responsible-use boundaries.
  - Updating `README.md` to move completed components from **"Planned"** to **"Implemented"**, sync architectural notes (specifically replacing outdated `data/processed/` descriptions with the actual Direct-to-Atlas pipeline and `section_based`-only Atlas storage decision), document `.env` setup + Atlas Vector Search index (`docs/atlas_vector_search_index.json`), and provide exact end-to-end run/test instructions.
  - *(Optional sync)* Updating `.agent/context.md` and checking off completed tasks in `docs/epics/epics_and_stories.md`.
- **Out of Scope:** Adding new application features, modifying retrieval/LLM code, or inventing/rounding up evaluation numbers not produced by `notebooks/04_evaluation.ipynb`.

---

## Files Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `models/model_card.md` | Model Card | Authoritative transparency document detailing selected models, corpus provenance, real benchmark scores, Hindi quality review, failure modes, and responsible-use boundaries. |
| `README.md` | Project README | User- and evaluator-facing entry point reflecting the final implemented architecture, setup steps (`.env`, Atlas index, ingestion, embedding, Gradio launch), test commands, and legal disclaimer. |
| `docs/epics/epics_and_stories.md` *(optional sync)* | Roadmap | Checks off completed epic tasks once verified. |
| `.agent/context.md` *(optional sync)* | Agent Context | Marks Epics 1–7 final status and locks final model names/metrics. |

---

## Prerequisites
- Epics 1–6 implemented and verified.
- Story 7.2 completed (`notebooks/04_evaluation.ipynb` executed with real measured metrics; human faithfulness audit & native-speaker Hindi ratings either completed or explicitly flagged as pending if still awaiting review).

---

## Detailed Tasks

### T7.3.1 — Write `models/model_card.md`
Populate `models/model_card.md` with accurate, evidence-backed sections:
1. **System Overview & Intended Use:** Citizen Rights Guide (Project 5B) — general procedural information on Indian RTI & Consumer Protection law in English (`en`) and Hindi (`hi`). Not legal advice; not for predicting dispute outcomes.
2. **Selected Models & Retrieval Configuration:**
   - **Embedding Model:** Exact confirmed Voyage AI multilingual model name, output dimension, `input_type` settings (`"document"` / `"query"`), and Hindi validation summary (Story 3.5).
   - **Vector Store & Retrieval:** MongoDB Atlas Vector Search (`document_chunks_vector_index`, `cosine`, `section_based`-only chunks) + winning mode (Vector-only vs. Hybrid BM25 RRF) + exact calibrated pre-LLM similarity threshold.
   - **LLM Generator:** Exact confirmed Google Gemini model name (noting Google AI Studio free-tier usage, temperature, and no custom endpoint URL required).
   - **No Wrapper Frameworks:** Direct Python using `pymongo`, `voyageai`, `google-genai`, `rank-bm25`, and `gradio`.
3. **Training / Indexed Data Sources & Provenance:**
   - Exact list of every ingested document from `data/raw/sources_manifest.json` (`title`, `source_name`, `source_url`, `act_year`, `document_date`, `download_date`, `reuse_permission`, `language`).
   - Explicit note on known corpus gaps (e.g., if the `₹10` RTI Rules, 2012 fee or State-specific RTI rules are not indexed).
4. **Evaluation Results (Copied Verbatim from `04_evaluation.ipynb`):**
   - Hit Rate@3 and MRR (`section_based` vs. `fixed_500_100`, Vector vs. Hybrid)
   - Correct Refusal Rate (`X / 10` unanswerable, broken down by pre-LLM vs. post-LLM)
   - Adversarial / Guardrail Pass Rate (`X / 5` prompt-injection/off-instruction attempts)
   - Faithfulness Audit summary (`X / 30` — verified claims & statutory numbers)
   - Native-Speaker Hindi Rating summary (mean scores + reviewer notes, or explicitly marked `"Pending"` if not yet completed)
5. **Known Failure Modes & Limitations:**
   - Specific query patterns that failed retrieval or generation (from `04_evaluation.ipynb`).
   - Cross-lingual edge cases (Hindi phrasing vs. English legal jargon; BM25 near-zero contribution for Devanagari text).
   - Static snapshot limitation (answers reflect laws only as of each document's `document_date`).
   - Free-tier API privacy boundary (do not enter real personal/confidential citizen data).
6. **Responsible Use & Disclaimers:**
   - Mandatory disclaimer (`"This is general information, not legal advice"`).
   - Refusal policy for out-of-scope questions, prompt injections, and dispute-outcome predictions.
   - Draft-only watermark policy for RTI application generator (Story 6.2).

### T7.3.2 — Update `README.md`
Update `README.md` cleanly to match reality:
- Move all completed modules/notebooks/UI components from **"Planned"** to **"Implemented"** (leave any unbuilt stretch feature clearly labeled if skipped).
- Sync directory tree & pipeline description to the actual implemented architecture (**Direct-to-Atlas ingestion** with no `data/processed/*.json`, **`section_based`-only** Atlas storage, `fixed_500_100` in-memory notebook baseline).
- Document exact setup & run commands (Windows PowerShell `.venv` syntax matching existing docs):
  1. Virtual environment & `pip install -r requirements.txt`
  2. `.env` variables (`GEMINI_API_KEY`, optional `GEMINI_MODEL`, `VOYAGE_API_KEY`, `MONGODB_URI`, `MONGODB_DATABASE`)
  3. Raw document placement & manifest (`data/raw/sources_manifest.json`)
  4. Ingestion CLI (`.\.venv\Scripts\python.exe -m src.ingestion.ingest`)
  5. Embedding CLI (`.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks`)
  6. Atlas Vector Search index creation referencing `docs/atlas_vector_search_index.json`
  7. Launching Gradio app (`.\.venv\Scripts\python.exe app/app.py`)
  8. Running offline unit tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests`)
- Add a concise **Evaluation Summary** table linking to `notebooks/04_evaluation.ipynb` and `models/model_card.md`.
- Keep the clear legal disclaimer prominent.

---

## Acceptance Criteria
1. `models/model_card.md` contains exact model names, confirmed dimensions, data provenance/dates, verbatim measured evaluation metrics from `04_evaluation.ipynb`, known failure modes, data gaps, and responsible-use boundaries.
2. `README.md` accurately separates implemented vs. unbuilt features, matches the Direct-to-Atlas architecture, and provides tested copy-paste setup/run/test commands.
3. Zero fabricated metrics, broken internal links, or references to removed dependencies (`chromadb`) or unused paths remain inaccurate.

---

## Verification
- Cross-check every metric in `models/model_card.md` and `README.md` against `notebooks/04_evaluation.ipynb` outputs.
- Verify all local markdown links and CLI commands listed in `README.md` match actual file paths and module entry points.
- Run `.\.venv\Scripts\python.exe -m unittest discover -s tests` to confirm the full offline test suite passes before final submission.
