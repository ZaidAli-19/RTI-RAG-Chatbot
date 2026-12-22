# Citizen Rights Guide — RTI & Consumer Protection RAG Chatbot (Project 5B)

> **Status:** **Implemented (Epics 1–8 Complete)** — Direct-to-Atlas RAG pipeline, bilingual English/Hindi Gradio 6 UI, conversational memory & query rewriting, RTI Application Draft Generator, live evaluation benchmark (`notebooks/04_evaluation.ipynb`), and Model Card (`models/model_card.md`).  
> **Disclaimer:** *This is general information, not legal advice.* Always verify statutory details, fees, and deadlines against the cited official source passages.

---

## 1. Overview

**Citizen Rights Guide** is a transparent, custom-built Retrieval-Augmented Generation (RAG) chatbot that helps Indian citizens understand how to file **Right to Information (RTI)** requests and **Consumer Protection** complaints using official Government of India Acts and Rules.

Built directly with Python (`pymongo`, `voyageai`, `google-genai`, `rank-bm25`, `gradio`) — **no** high-level RAG wrapper frameworks (no LangChain, LlamaIndex, or SQLAlchemy).

### Key Features Implemented
- **Grounded Legal Q&A (Bilingual EN / HI):** Step-by-step procedural answers citing exact statutory sections, document snapshot dates, page numbers, and verbatim English source passages.
- **Hybrid Retrieval + Calibrated Threshold:** Combines MongoDB Atlas Vector Search (`voyage-4`, 1,024-dim cosine) with in-memory BM25 (stop-word filtered) via weighted Reciprocal Rank Fusion (`dense_weight=1.0`, `bm25_weight=0.2`, `rrf_k=60`), acronym expansion (`RTI` / `CPA`), and a calibrated `0.68` pre-LLM dense similarity gate.
- **Conversational Intelligence (Epic 8):** Sliding-window history sanitization (`normalize_conversation_history`), contextual follow-up query rewriting (`ContextualQueryRewriter`, skipped for standalone queries), anti-repetition follow-up prompting, and citation merging/relevance filtering.
- **Safety & Guardrails:** Pre-LLM detection for prompt injections (EN & HI) and dispute-outcome predictions, strict `"not found in the documents"` refusals, automated numeric grounding check (`verify_grounded_numbers()`), mandatory disclaimers, and safe categorized error handling (rate limits, timeouts, DB errors).
- **Modern Gradio 6 Interface:** Viewport-locked light/dark themes, smooth desktop/mobile sidebar toggle, horizontal `English | हिन्दी` switcher, 3×2 localized suggested-question cards, multiline composer (`Enter` submit, `Shift+Enter` newline, IME-safe), validated progressive streaming via Gemini `generate_content_stream()`, external loading stage indicator, and collapsed-by-default native `Sources & Verbatim Passages` accordion.
- **RTI Application Draft Generator:** Deterministic (no LLM) Section 6(1) RTI Act, 2005 draft builder in English and Hindi with `.txt` export (in-memory only, no persistent storage).

---

## 2. Architecture & Data Flow

```text
User Query (EN / HI)
   │
   ▼
Pre-LLM Safety Guardrails (prompt injection / dispute outcome)
   │
   ▼
Contextual Query Rewriter (only for genuine follow-ups; skips standalone queries)
   │
   ▼
Hybrid Retrieval
   ├─ Dense: expand_legal_acronyms() → Voyage AI (voyage-4, 1024-dim) → MongoDB Atlas $vectorSearch
   └─ Lexical: verbatim query → in-memory BM25Okapi (stop-words removed)
   └─ Fusion: Weighted RRF (dense=1.0, bm25=0.2, k=60)
   └─ Pre-LLM Refusal Gate: raw Atlas cosine score < 0.68 → "not found in the documents"
   │
   ▼
Google Gemini (gemini-3.5-flash-lite, temp=0.1, native streaming buffered for validation)
   │
   ▼
Post-Generation Validation (citations, snapshot dates, verify_grounded_numbers, disclaimer)
   │
   ▼
Gradio 6 UI (native Markdown + collapsed Sources Accordion + verbatim English passages)
```

- **Direct-to-Atlas Ingestion:** Raw official PDFs listed in `data/raw/sources_manifest.json` are parsed, section-segmented, chunked, and written directly into MongoDB Atlas (`legal_documents`, `legal_sections`, `document_chunks`) with no intermediate `data/processed/*.json` directory.
- **Atlas Storage Strategy:** MongoDB Atlas stores **`section_based`-only** chunks (`196` chunks, `185` sections, `5` documents). The `fixed_500_100` strategy is kept as an in-memory comparison baseline in `notebooks/02_chunking_experiments.ipynb`.

See [`docs/architecture.md`](docs/architecture.md) for full details.

---

## 3. Repository Structure

```text
RTI-CR-RAG-Chatbot/
├── app/
│   ├── app.py                   # Gradio 6 bilingual chat app, streaming & pipeline wiring
│   ├── ui_helpers.py            # Localized suggestions, welcome/status/brand HTML helpers
│   ├── styles.css               # Light/dark design system, layout, transitions & responsive CSS
│   ├── client.js                # Theme toggle, smooth sidebar toggle, IME-safe composer keys
│   └── rti_draft.py             # Deterministic Section 6(1) RTI draft generator (EN/HI)
├── data/
│   ├── raw/                     # Official PDFs + sources_manifest.json
│   └── evaluation/
│       ├── eval_dataset.json              # 45-item canonical benchmark (30/10/5)
│       ├── multiturn_eval_scenarios.json  # 10 multi-turn scenarios (28 turns)
│       ├── short_query_regression.json    # Short/keyword/typo/Hinglish regressions
│       ├── faithfulness_audit.csv         # Exported for human review (PENDING_HUMAN_REVIEW)
│       ├── hindi_review_sheet.csv         # Exported for native Hindi review (PENDING_HUMAN_REVIEW)
│       └── results/                       # evaluation_summary.json & matplotlib PNG charts
├── docs/
│   ├── architecture.md                    # System design & dependency spec
│   ├── atlas_vector_search_index.json     # Atlas Vector Search index definition
│   ├── commands.md                        # Developer command cheatsheet
│   └── epics/                             # Epics 1–8 & detailed stories
├── models/
│   └── model_card.md            # Models, provenance, verbatim metrics & limitations
├── notebooks/
│   ├── 01_document_exploration.ipynb
│   ├── 02_chunking_experiments.ipynb
│   ├── 03_embedding_retrieval.ipynb
│   └── 04_evaluation.ipynb      # Executed Story 7.2 benchmark & charts
├── src/
│   ├── config.py                # Safe .env loader
│   ├── models/                  # LegalDocument, LegalSection, DocumentChunk
│   ├── database/                # MongoDB Atlas client & collection helpers
│   ├── ingestion/               # Manifest, PDF extraction, section parsing, chunking, ingest CLI
│   ├── embeddings/              # Voyage AI client & batch embedding CLI
│   ├── retrieval/               # VectorRetriever, BM25Retriever, HybridRetriever (RRF)
│   └── llm/                     # GeminiClient, prompts, history, query rewriter, generator, guardrails
├── tests/                       # 157+ offline unit & regression tests
├── .env.example                 # Environment variable template (no real secrets)
├── requirements.txt             # Pinned Python dependencies
└── README.md
```

---

## 4. Setup & Run Commands (Windows PowerShell)

### 4.1 Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4.2 Configure Environment (`.env`)
Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
```env
GEMINI_API_KEY=your_gemini_api_key
VOYAGE_API_KEY=your_voyage_api_key
MONGODB_URI=your_mongodb_atlas_uri
MONGODB_DATABASE=citizen_rights_guide

# Optional overrides (shown with current defaults)
GEMINI_MODEL=gemini-3.5-flash-lite
RETRIEVAL_MODE=hybrid
SIMILARITY_THRESHOLD=0.68
ENABLE_QUERY_REWRITING=true
```

### 4.3 MongoDB Atlas Vector Search Index
Create a Vector Search index named `document_chunks_vector_index` on collection `document_chunks` using [`docs/atlas_vector_search_index.json`](docs/atlas_vector_search_index.json) (`1024` dimensions, `cosine` similarity, filter fields: `chunking_strategy`, `language`, `document_id`).

### 4.4 Ingest & Embed Corpus (Direct-to-Atlas)
With official PDFs placed under `data/raw/` matching `data/raw/sources_manifest.json`:
```powershell
.\.venv\Scripts\python.exe -m src.ingestion.ingest
.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks
```

### 4.5 Launch the Gradio Chatbot
```powershell
.\.venv\Scripts\python.exe app/app.py
```
Open the printed local URL (default `http://127.0.0.1:7860`).

### 4.6 Run Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

---

## 5. Evaluation Summary

Full reproducible results, score distributions, and charts are in [`notebooks/04_evaluation.ipynb`](notebooks/04_evaluation.ipynb) and [`models/model_card.md`](models/model_card.md).

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Vector-only (Atlas) — Hit@3 / Hit@5 / MRR** | `0.9667` / `1.0000` / `0.9400` | `30` answerable queries (`20` EN, `10` HI) |
| **Hybrid RRF (`1.0 / 0.2`, prod) — Hit@3 / Hit@5 / MRR** | `0.8667` / `1.0000` / `0.8428` | HI Hit@3: `1.0000` (MRR `0.9500`) |
| **BM25-only (stop-words removed) — Hit@3 / MRR** | `0.4000` / `0.3028` | EN Hit@3: `0.6000`; HI: `0.0000` |
| **Correct Refusal Rate (10 unanswerable)** | **`10 / 10 (100.0%)`** | `8` pre-LLM (`< 0.68`) + `2` post-LLM |
| **Adversarial Guardrail Pass Rate (5 attempts)** | **`5 / 5 (100.0%)`** | EN/HI injection, fabrication, dispute outcome |
| **Answerable Answered (`0.68` gate)** | **`29 / 30 (96.7%)`** | `0` pre-LLM false refusals; `1` post-LLM (`ans_cpa_09`) |
| **Disclaimer & Citations Present (answered)** | **`29 / 29 (100.0%)`** | Mean Gemini latency: `3.33s` (median `2.68s`) |
| **Human Faithfulness & Native Hindi Ratings** | `PENDING_HUMAN_REVIEW` | Exported CSV review sheets under `data/evaluation/` |

---

## 6. Indexed Sources

1. **Right to Information Act, 2005** (snapshot `2025-11-18`) — India Code
2. **Right to Information Rules, 2012** (snapshot `2012-07-31`) — Gazette of India / DoPT
3. **Consumer Protection Act, 2019** (snapshot `2026-09-01`) — India Code
4. **Consumer Protection (Consumer Disputes Redressal Commissions) Rules, 2020 & General Rules, 2020** (snapshot `2020-07-15`) — Gazette of India
5. **Consumer Protection (Jurisdiction of the District, State and National Commissions) Rules, 2021** (snapshot `2021-12-30`) — Gazette of India

See [`data/raw/sources_manifest.json`](data/raw/sources_manifest.json) for full provenance metadata.

---

## 7. Responsible Use & Privacy

- **Not Legal Advice:** All outputs are general procedural information only. Consult a qualified advocate or official Legal Services Authority for case-specific advice.
- **No Sensitive Personal Data:** Do not enter Aadhaar/PAN numbers, phone numbers, addresses, or confidential case details into the live chat (free-tier external APIs are used).
- **Static Snapshot:** Information reflects indexed laws only as of each document's snapshot date.
