# Agent Working Context & Architectural Decisions

> **Purpose:** Persistent context and decision log across chat sessions for **Citizen Rights Guide (Project 5B: RTI & Consumer Protection RAG Chatbot)**. Update this file whenever an epic/story completes or an architectural decision changes.

---

## 1. Current Status
- **Epic 1 (Foundation, Config, Models, MongoDB Atlas Client):** **Completed** (verified against live MongoDB Atlas cluster `citizen_rights_guide`).
  - `src/config.py`
  - `src/models/` (`dataclasses`: `LegalDocument`, `LegalSection`, `DocumentChunk`, `_validation.py`)
  - `src/database/mongodb_client.py` (collections: `legal_documents`, `legal_sections`, `document_chunks`)
- **Epic 2 (Document Collection & Ingestion Pipeline):** **In Progress (Stories 2.1–2.2 Completed; Story 2.3 Not Started Yet).**
  - **Story 2.1 (`src/ingestion/manifest.py`, `src/ingestion/__init__.py`, `data/raw/sources_manifest.json`, `tests/test_manifest.py`):** Completed & verified.
    - `rti_act_2005` → `data/raw/rti/RTI Act 2005.pdf` (`document_date`: `2025-11-18`)
    - `consumer_protection_act_2019` → `data/raw/consumer/Consumer Protection Act 2019.pdf` (`document_date`: `2026-09-01`)
  - **Story 2.2 (`src/ingestion/pdf_extractor.py`, `section_parser.py`, `extractor.py`, `tests/test_ingestion_extraction.py`):** Completed & verified in memory (zero `data/processed/` writes; `web_extractor.py` removed per PDF-only decision).
    - `rti_act_2005`: 25 pages → **33 `LegalSection`s** (`Section 1`–`Section 31` + `First Schedule` + `Second Schedule`).
    - `consumer_protection_act_2019`: 42 pages → **107 `LegalSection`s** (`Section 1`–`Section 107`, including all 8 wrapped multi-line titles).
  - Remaining story spec:
    - `docs/epics/epic_2_document_ingestion/story_2_3_document_exploration_and_mongodb_ingestion.md`
  - **Next Action:** Implement Story 2.3 (`src/ingestion/ingest.py` CLI with `--dry-run` + idempotent MongoDB Atlas upserts + `notebooks/01_document_exploration.ipynb`).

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
