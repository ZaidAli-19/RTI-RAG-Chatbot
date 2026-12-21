# Story 6.1: Bilingual Gradio Chat Interface

**Epic:** Epic 6 — Gradio Web Application & Multilingual UX  
**Status:** Planned (Pending Review)

---

## User Story
As a citizen user, I want an accessible web chat interface with an **English / Hindi** toggle, clear disclaimer banner, and visible cited source passages alongside every answer so I can ask RTI and Consumer Protection questions and verify every legal claim directly.

---

## Scope & Boundaries
- **In Scope:**
  - Implementing the web UI in `app/app.py` using `gradio` (`6.33.1` installed in `.venv`) with a chat interface, **English (`en`) / Hindi (`hi`)** language toggle, example starter questions (in both English and Hindi), and a persistent disclaimer banner.
  - Displaying structured metadata alongside every reply: cited `"Section N"`, document title, `document_date`, page number, verbatim retrieved source passage(s), and any guardrail notice (`refusal_reason` or `unverified_numbers` warning from Story 5.2).
  - Wiring the end-to-end query flow cleanly: Config → Pre-LLM Safety Checks (Story 5.2) → Winning Primary Retriever (`section_based` only) + Threshold Guardrail (Epic 4) → Gemini Generation (Story 5.1) → UI Formatting.
  - Keeping business/orchestration logic separated from Gradio layout (via a testable handler function) so unit tests (`tests/test_app_pipeline.py`) verify end-to-end flow offline with mocked retriever/LLM dependencies.
- **Out of Scope:** Exposing `fixed_500_100` vs. `section_based` toggles in the citizen UI (per architectural decision, only the winning `section_based` pipeline is used in the live app), RTI Application Draft Generator tab (Story 6.2), authentication/multi-user accounts, or deployment hosting.

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `app/app.py` | Python module + UI entry point | Implements the Gradio Blocks web application (`python -m app.app` or `python app/app.py`), language switch, disclaimer banner, chat history, source-passage verification panel, startup dependency checks, and clean handler wiring. |
| `app/__init__.py` *(if needed)* | Package init | Keeps imports clean if handlers/tests import from `app`. |
| `tests/test_app_pipeline.py` | Unit tests | Tests query handler orchestration offline (empty query validation, language code mapping `"English"`→`"en"` / `"Hindi"`→`"hi"`, refused query formatting, guardrail warnings, source passage/citation markdown rendering, and safe error handling without leaking secrets). |

---

## Prerequisites
- Epic 4 completed (`document_chunks_vector_index` is `READY` in Atlas; winning `section_based` retriever — Vector or Hybrid — selected in `notebooks/03_embedding_retrieval.ipynb`).
- Epic 5 completed (`src/llm/` `AnswerGenerator`, prompts, and guardrails verified with live `GEMINI_API_KEY`).
- `.env` populated with `MONGODB_URI`, `VOYAGE_API_KEY`, and `GEMINI_API_KEY` for live launch.
- Dependency already installed in `.venv`: `gradio` (`6.33.1`). *(Verify exact `gr.Blocks` / `gr.Chatbot` component signatures for Gradio 6 during implementation.)*

---

## Detailed Tasks

### T6.1.1 — Implement Bilingual Gradio Interface (`app/app.py`)
- Build a clean, accessible `gradio.Blocks` layout featuring:
  - **Title & Scope Header:** *"Citizen Rights Guide — RTI & Consumer Protection Assistant"* explaining it covers the indexed official Acts (with a brief privacy note advising users **not** to enter sensitive personal details when running on free-tier APIs).
  - **Persistent Disclaimer Banner:** Visible at all times stating *"This is general information, not legal advice."*
  - **Language Toggle:** Radio/dropdown control switching output between **English (`en`)** and **Hindi (`hi`)** (no pre-translation step before retrieval — Hindi queries are embedded directly).
  - **Chat Window:** Clean conversational display with clear-chat button and curated clickable example questions in **both English and Hindi** (covering RTI filing, timelines, appeals, and consumer complaints).
  - **Source & Citation Panel:** Dedicated expandable/side panel displaying the latest reply's cited sections, document dates, and verbatim source passages so the chat stays readable while verification remains one glance away.

### T6.1.2 — Render Citations, Document Dates, Passages & Guardrail Notices
- Implement deterministic formatting helpers (`format_citations_markdown(...)`, `format_passages_markdown(...)`):
  - For every non-refused answer, show:
    - Exact `"Section N"` + `section_title` (if present)
    - Source `document_title` and `document_date` (plus `page_number` when available)
    - Original verbatim English source passage(s) from MongoDB Atlas so citizens (including Hindi-mode users) can verify exact statutory wording and numbers.
  - For **refused** answers (`is_refused=True`), clearly display the refusal reason cleanly (e.g., not found in indexed documents, prompt-injection refusal, or dispute-outcome prediction refusal) without displaying irrelevant passages.
  - If `GeneratedAnswer.unverified_numbers` is non-empty, render a subtle warning advising the user to verify those numbers directly in the displayed source passage.
  - Always preserve the closing line `"This is general information, not legal advice"`.

### T6.1.3 — Wire End-to-End Query Flow & Lazy/Safe Resource Initialization
- Build a clean testable orchestration function `handle_query(question, language_label, history, *, pipeline=...)`:
  - Validates non-empty input cleanly (friendly UI prompt instead of crashing).
  - Maps `"English"` → `"en"`, `"Hindi"` → `"hi"` (rejecting unknown values gracefully).
  - Runs the winning pipeline:
    1. Config validation & singleton client initialization (Atlas + Voyage AI + Gemini) — fail loudly with actionable messages if `.env` keys are missing, without printing secret values.
    2. Pre-LLM safety checks (prompt injection / dispute outcome prediction — Story 5.2).
    3. Primary `section_based` retrieval (`VectorRetriever` or `HybridRetriever` from Epic 4) + pre-LLM similarity threshold check.
    4. `AnswerGenerator` (Story 5.1) + numeric faithfulness post-check (Story 5.2).
  - Catches unexpected API/DB runtime errors gracefully, returning a polite user-facing message (never exposing raw stack traces, URIs, or API keys in the browser).
- Close MongoDB client cleanly on shutdown when running directly.

### T6.1.4 — Unit Tests (`tests/test_app_pipeline.py`)
- Test empty/whitespace input handling.
- Test English & Hindi toggle mapping and end-to-end call forwarding.
- Test rendering of citations, `document_date`, page numbers, verbatim source passages, and mandatory disclaimer.
- Test rendering of refused responses (`insufficient_context`, `prompt_injection`, `dispute_outcome_prediction`) and `unverified_numbers` warnings.
- Test exception handling ensures secrets/URIs/tracebacks are never exposed in UI output.

---

## Acceptance Criteria
1. `app/app.py` launches cleanly in `.venv` via `gradio` with a chat window, **English / Hindi** toggle, example queries, and visible disclaimer banner.
2. Live app uses **only** the primary `section_based` pipeline (no experimental chunking toggle exposed to citizens).
3. Every non-refused reply displays exact `"Section N"`, `document_title`, `document_date`, verbatim retrieved source passage(s), and `"This is general information, not legal advice"`.
4. Out-of-scope, prompt-injection, and dispute-outcome queries display clean, safe refusals in the UI.
5. All unit tests in `tests/test_app_pipeline.py` pass in `.venv`, and a manual end-to-end browser check confirms both English and Hindi queries work live.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_app_pipeline.py`.
- Launch `.\.venv\Scripts\python.exe app/app.py` locally and verify in the browser:
  1. One English RTI query (steps + citation + date + source passage + disclaimer).
  2. One Hindi Consumer Protection query (Hindi steps + English citation/passage + disclaimer).
  3. One out-of-scope query (`"not found in the documents"`).
  4. One dispute-outcome query (`"Will I win my case?"` safe refusal).
