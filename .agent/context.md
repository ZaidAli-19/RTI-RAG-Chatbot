# Agent Working Context & Architectural Decisions

> **Purpose:** Persistent context and decision log across chat sessions for **Citizen Rights Guide (Project 5B: RTI & Consumer Protection RAG Chatbot)**. Update this file whenever an epic/story completes or an architectural decision changes.

---

## 1. Current Status
- **Epic 1 (Foundation, Config, Models, MongoDB Atlas Client):** **Completed** (verified against live MongoDB Atlas cluster `citizen_rights_guide`).
  - `src/config.py`
  - `src/models/` (`dataclasses`: `LegalDocument`, `LegalSection`, `DocumentChunk`, `_validation.py`)
  - `src/database/mongodb_client.py` (collections: `legal_documents`, `legal_sections`, `document_chunks`)
- **Epic 2 (Document Collection & Ingestion Pipeline):** **In Progress (Stories 2.1–2.2 Completed; Story 2.3 Not Started Yet).**
  - **Story 2.1 (`src/ingestion/manifest.py`, `src/ingestion/__init__.py`, `data/raw/sources_manifest.json`, `tests/test_manifest.py`):** Completed & verified (5 official PDFs in `data/raw/`):
    - `rti_act_2005` → `data/raw/rti/RTI Act 2005.pdf` (`document_date`: `2025-11-18`) — 25 pp. → **33** `LegalSection`s
    - `rti_rules_2012` → `data/raw/rti/RTIRules_2012_English_0.pdf` (`document_date`: `2012-07-31`) — 4 pp. → **16** `LegalSection`s (`Rule 1`–`15` + `Format of Appeal`)
    - `consumer_protection_act_2019` → `data/raw/consumer/Consumer Protection Act 2019.pdf` (`document_date`: `2026-09-01`) — 42 pp. → **107** `LegalSection`s
    - `consumer_commissions_rules_2020` → `data/raw/consumer/Consumer Protection (Consumer Disputes Redressal Commissions).pdf` (`document_date`: `2020-07-15`) — 18 pp., bilingual stripped → **24** English `LegalSection`s (`Rule 1`–`18` + `Schedule-I` + `General Rules - Rule 1`–`5`)
    - `consumer_jurisdiction_rules_2021` → `data/raw/consumer/Consumer Protection (Jurisdiction of the District Commission, the State Commission and the National Commission) Rules, 2021.pdf` (`document_date`: `2021-12-30`) — 1 p., bilingual stripped → **5** English `LegalSection`s (`Rule 1`–`5`)
  - **Story 2.2 (`src/ingestion/pdf_extractor.py`, `section_parser.py`, `extractor.py`, `tests/test_ingestion_extraction.py`):** Completed & verified in memory (zero `data/processed/` writes; `web_extractor.py` removed per PDF-only decision; deterministic Hindi Devanagari stripping + `assert_no_devanagari` guard; total **185 pure-English `LegalSection`s** across 5 PDFs).
  - Remaining story spec:
    - `docs/epics/epic_2_document_ingestion/story_2_3_document_exploration_and_mongodb_ingestion.md` *(implemented locally — `src/ingestion/ingest.py`, `notebooks/01_document_exploration.ipynb`, `tests/test_mongo_ingestion.py`; pending live Atlas IP allowlist/cluster connectivity to run twice + execute notebook).*
- **Epic 3 (Chunking Experiments & Embedding Pipeline):** **Completed (Stories 3.1–3.5 verified).**
  - **Story 3.1 (`src/ingestion/chunking.py`, `tests/test_chunking.py`):** Completed & verified offline.
    - Pure Python (zero LangChain/LlamaIndex), deterministic `estimate_tokens()`, hierarchy split (`paragraph -> clause -> sentence -> word`), `assert_section_isolation()` strict substring purity check.
    - Real 5-PDF corpus at `max_tokens=800`: **185 sections → 196 chunks** (`min=22`, `med=135`, `max=796` estimated tokens; `cpa_sec_2`: 7 sub-chunks, `rti_sec_2`: 2 sub-chunks; **0% cross-section mixing**).
  - **Story 3.2 (`src/ingestion/chunking.py`, `tests/test_chunking.py`):** Completed & verified offline (10/10 chunking tests passing).
    - Adds `STRATEGY_FIXED_500_100`, `chunk_sections_fixed_size(chunk_size=500, overlap=100)`, and `measure_section_mixing()` diagnostic helper (strictly in memory — never written to Atlas `document_chunks`).
    - Real 5-PDF corpus: `fixed_500_100` → **113 chunks, 90 mixed (79.6%)**.
  - **Story 3.3 (`notebooks/02_chunking_experiments.ipynb`):** Completed & verified.
  - **Story 3.4 (`src/embeddings/voyage_client.py`, `embed_chunks.py`, `__init__.py`, `tests/test_voyage_embeddings.py`):** Completed & verified live on Atlas (**196/196 `section_based` `en` chunks embedded with `1024`-dim `voyage-4` vectors**).
    - **Confirmed live Voyage AI endpoint & model:** `VOYAGE_API_KEY` starts with `al-` → `voyageai 0.6.1` auto-routes to **`https://ai.mongodb.com/v1`**.
    - Enforces storing **only** `section_based` chunks, validates finite uniform float vectors, skips unchanged already-embedded chunks (unless `--force`), prunes stale orphans, and exposes lazy `__getattr__` exports + `--dry-run`.
  - **Story 3.5 (`notebooks/03_embedding_retrieval.ipynb`):** Completed & verified live (**Decision: PASS — lock in `voyage-4`, `numDimensions=1024`, `cosine`**).
    - 10 Hindi queries (5 RTI + 5 Consumer, direct Devanagari, zero pre-translation): **Hit@1 = 10/10 (100%)**, **Hit@3 = 10/10 (100%)**, **MRR = 1.0000**, mean Top-1 cosine **`0.5570`** (range `0.4829–0.6348`).
    - English ref baseline (`en→en`): Hit@1 = 9/10 (90%), Hit@3 = 10/10 (100%), MRR = `0.9333`, mean Top-1 cosine **`0.5754`** (cross-lingual gap `EN−HI` = **`+0.0184`**).
    - 2 off-topic Hindi sanity queries (passport, ITR): mean Top-1 cosine **`0.3043`** (`0.2974–0.3112`), mean margin **`+0.2527`**, worst-case margin **`+0.1717`** (candidate Story 4.2 threshold range: `0.38–0.42`).
    - In-language Devanagari sanity pair: related **`0.3507`** vs unrelated **`-0.0379`** (margin **`+0.3886`**).
- **Epic 4 (Retrieval & Vector Search):** **Implemented Locally (Stories 4.1–4.3; live Atlas verification pending).**
  - **Story 4.1 (`docs/atlas_vector_search_index.json`):** Canonical Atlas Vector Search index definition documented (`document_chunks_vector_index`, `voyage-4`, `numDimensions=1024`, `similarity="cosine"`, filter fields: `language`, `chunking_strategy`, `document_id`); live Atlas index creation/verification pending.
  - **Story 4.2 (`src/retrieval/models.py`, `vector_retriever.py`, `tests/test_vector_retrieval.py`):** Completed & tested offline (`RetrievedChunk`, `RetrievalResponse` with refusal invariants, `$vectorSearch` pipeline omitting raw `embedding`, cross-lingual default `language=None`, batch parent metadata hydration, and pre-LLM threshold refusal gate).
  - **Story 4.3 (`src/retrieval/bm25_retriever.py`, `hybrid_retriever.py`, `notebooks/03_embedding_retrieval.ipynb`, `tests/test_hybrid_retrieval.py`):** Completed & tested offline (`tokenize_legal_text` preserving numbers/section IDs and Devanagari marks, `BM25Retriever`, `reciprocal_rank_fusion`, `weighted_score_fusion`, `HybridRetriever` enforcing dense refusal before fusion, and 2×2 comparison notebook cells); live notebook comparison run pending.
- **Epic 5 (Grounded LLM Generation & Guardrails):** **Completed (Stories 5.1–5.2 verified).**
  - **Story 5.1 (`src/llm/models.py`, `gemini_client.py`, `prompts.py`, `generator.py`, `__init__.py`, `tests/test_llm_generation.py`):** **Completed & verified** (17/17 offline unit tests passing + live Gemini smoke test verified in both English RTI and Hindi Consumer Protection).
    - **Confirmed live Gemini SDK & model:** `google-genai 3.12.0`, `DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"` (`gemini-2.5-flash` returned HTTP 404 *"no longer available to new users"*; configurable via `GEMINI_MODEL` env var or parameter).
    - `GeminiClient` reads `GEMINI_API_KEY` via `src/config.get_required_env`, sets `HttpOptions.timeout` in ms and `HttpRetryOptions(attempts=1)`, and manages bounded exponential backoff retries on 429/5xx/network errors without leaking secrets.
    - `prompts.py` enforces strict context-only grounding (`<user_question>` and `<source_passages>` treated as untrusted data), `"not found in the documents"` fallback, numbered procedural steps, inline `"Section N"` / `document_date` citations (no duplicate `"Cited Sources"` footer), and bilingual output (`en` plain English; `hi` Devanagari Hindi keeping English statutory identifiers & original English passages verbatim).
    - `AnswerGenerator` short-circuits immediately when `is_refused=True` or `results` is empty (0 Gemini calls, no API key required), deduplicates `CitationInfo` (`format_section_label` normalizes bare digits like `"6"` → `"Section 6"`) and verbatim `source_passages`, appends canonical `Sources:` summary, and enforces `"This is general information, not legal advice"` once at the end.
  - **Story 5.2 (`src/llm/guardrails.py`, `models.py`, `prompts.py`, `generator.py`, `__init__.py`, `tests/test_llm_guardrails.py`):** **Completed & verified** (20/20 offline unit tests passing; 37/37 total Epic 5 tests passing).
    - Pure-Python guardrails: `check_prompt_injection()` (`refusal_reason="prompt_injection"`), `check_dispute_outcome_query()` (`refusal_reason="dispute_outcome_prediction"`), `is_not_found_response()` (`refusal_reason="insufficient_context"`), `normalize_numerals()` (`०-९` → `0-9`), `extract_number_words()` (Indian statutory phrasing including `hundred`/`thousand`/`lakh`/`crore`), and `verify_grounded_numbers()` (excludes line-start step markers and exact metadata citations; flags fabricated fees/deadlines including `₹10` when absent from RTI Act 2005 alone).
    - Deterministic unverified-number policy: attaches `unverified_numbers` + `"unverified_number_warning"` flag on `GeneratedAnswer` and appends a localized verification note before the closing disclaimer.
    - `GeneratedAnswer` now exposes `refusal_reason`, `unverified_numbers`, and `guardrail_flags` (serialized via `to_dict()`).
- **Epic 6 (Gradio Web Application & Multilingual UX):** **Implemented Offline (Stories 6.1–6.2; Live Browser Check Pending).**
  - **Story 6.1 (`app/__init__.py`, `app/app.py`, `tests/test_app_pipeline.py`):** Implemented and verified offline (**17/17 unit tests passing** + Gradio `6.34.0` launch HTTP 200 smoke test).
    - Gradio 6 layout: `theme`/`css` passed to `demo.launch(...)`, `gr.Chatbot` messages format with `buttons=["copy"]`, bilingual **English (`en`) / Hindi (`hi`)** toggle, persistent disclaimer banner (`"This is general information, not legal advice"` + Hindi note), privacy note, clickable EN & HI example starter questions, and side verification panels for cited sections/document dates and verbatim English source passages.
    - Clean orchestration (`DefaultRAGPipeline`, `handle_query`, `format_citations_markdown`, `format_passages_markdown`, `format_assistant_message`, `format_safe_error_message`) running pre-LLM safety guardrails before touching API/DB clients, lazy singleton initialization checking `MONGODB_URI`/`VOYAGE_API_KEY`/`GEMINI_API_KEY` (names only, never secret values), and hiding secrets/URIs/tracebacks on errors.
    - **Primary pipeline only:** uses `section_based` retrieval exclusively (no experimental chunking toggle in citizen UI). Server-side `RETRIEVAL_MODE` defaults to `"vector"` and supports `"hybrid"` (with optional `SIMILARITY_THRESHOLD` override) once Epic 4 live comparison is complete.
  - **Story 6.2 (`app/rti_draft.py`, `app/app.py`, `tests/test_rti_draft.py`):** Implemented and verified offline (**12/12 unit tests passing**; **29/29 total Epic 6 tests passing**).
    - Pure-Python deterministic RTI draft generator (`RTIDraftInput`, `generate_rti_draft`) with zero LLM calls and zero persistence to MongoDB Atlas or repo folders (`.txt` export writes strictly to OS temp dir).
    - Verified exact `Section 6(1)` and `Section 6(2)` phrasing directly against `data/raw/rti/RTI Act 2005.pdf`.
    - Added `"Generate RTI Draft"` tab alongside `"Ask Citizen Rights Guide"` inside `gr.Tabs`, with EN/HI templates, conditional payment reference field for fee-paying vs. BPL exemption wording, zero fabricated rupee amounts, top/bottom draft watermarks, 3-point pre-submission checklist, copyable preview, and `.txt` download.
  - **Pending live verification:** `.env` is not yet present locally and Atlas `document_chunks_vector_index` is still pending, so live browser checks (EN RTI, HI Consumer Protection, out-of-scope refusal, dispute-outcome refusal) remain to be run once `.env` and Atlas index are ready.
- **Next Actions:** Configure `.env` + complete live Atlas verification for Epic 4 (`document_chunks_vector_index` creation + `03_embedding_retrieval.ipynb` 2×2 comparison run), run Story 6.1–6.2 live browser checks, and proceed to **Epic 7** (evaluation & docs).

---

## 2. Agreed Architectural & Product Decisions

### A. Direct-to-Atlas Ingestion (Epic 2)
- **Raw sources & manifest stay on disk (PDF-only):** Raw official PDFs go in `data/raw/{rti,consumer}/`, cataloged by `data/raw/sources_manifest.json` (`source_format: "pdf"`, `local_path` required; records `document_id`, `category`, `title`, `document_type`, `act_year`, `source_url`, `source_name`, `download_date`, `document_date`, `reuse_permission`, `language`, `source_format`, `local_path`). Webpage/HTML extraction (`web_extractor.py`) was removed since all authoritative Acts and Rules (e.g., RTI Rules 2012, Consumer Commissions Rules 2020, 2021 Jurisdiction Rules) are official PDFs.
- **No `data/processed/*.json` on disk:** Story 2.2 extracts and parses text into `LegalDocument` and `LegalSection` objects **in memory**, and Story 2.3's CLI (`python -m src.ingestion.ingest`, with `--dry-run` option) upserts them directly into MongoDB Atlas (`legal_documents`, `legal_sections`).
- `notebooks/01_document_exploration.ipynb` queries MongoDB Atlas directly to audit extracted sections, page counts, and statutory numbers.
- Note: `docs/architecture.md` and `README.md` still mention `data/processed/` from initial planning; update those docs when Epic 2/7 docs are synced if needed.

### B. Bilingual Design — English (`en`) + Hindi (`hi`)
- **Selected Indian Language:** **Hindi (`hi`)**, recorded in `docs/epics/epics_and_stories.md`.
- **No pre-translation step before retrieval:**
  - Stored chunks in MongoDB Atlas (`document_chunks`) come from the **English** statutory texts (`language="en"`).
  - A **multilingual Voyage AI embedding model** (confirmed & tested in Epic 3, Stories 3.4–3.5 with 10 Hindi test queries) embeds Hindi queries **directly in Hindi** into the same vector space to match English chunks via cosine similarity.
  - **Google Gemini (`google-genai`)** receives the retrieved English passages + `"Section N"` + `document_date` + user query + Gradio language toggle (`English` or `Hindi`) and generates numbered step-by-step guidance in the selected language, displaying the original English source passage alongside for verification.

### C. Chunking & Evaluation Strategy (Epic 3 & Epic 4)
- **MongoDB Atlas (`document_chunks`) stores ONLY `"section_based"` chunks** (never mixes two distinct statutory sections in one chunk).
- **`"fixed_500_100"` baseline runs strictly in memory** inside the experiment notebooks (`02_chunking_experiments.ipynb`, `03_embedding_retrieval.ipynb`) to evaluate Hit Rate@3, MRR, and section-boundary purity—not written to Atlas and not exposed as a toggle in the citizen Gradio UI.
- **UI (`app/app.py`):** Clean citizen interface using only the winning primary pipeline (`section_based`), with English/Hindi toggle, visible source passage + `"Section N"` + `document_date`, disclaimer (`"This is general information, not legal advice"`), and stretch RTI Draft Application Generator tab.

### D. Core Guardrails & Stack Constraints
- **Stack:** Direct Python + `pymongo` + `voyageai` + `google-genai` + `rank-bm25` + `gradio` + `pypdf` + `requests` + `beautifulsoup4`. **Do NOT use** LangChain, LlamaIndex, or SQLAlchemy.
- **Grounding:** Every fee, deadline, and appeal period must appear in the cited passage. Pre-LLM similarity threshold refusal (`"not found in the documents"`), no dispute-outcome predictions, and prompt-injection refusal.
- **Environment:** Python `3.11.9` in `.venv/` (`.\.venv\Scripts\python.exe`). Secrets in `.env` (never commit).
