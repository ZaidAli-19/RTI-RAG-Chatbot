# Project 5B — Epics, User Stories, Tasks & Manual Prerequisites

This roadmap breaks down **Citizen Rights Guide (Project 5B: RTI & Consumer Protection RAG Chatbot)** into structured **Epics**, **Stories**, and **Tasks** so each slice can be reviewed and implemented step by step.

---

## Your Manual Action Checklist (Prerequisites & Non-Code Steps)

Before or alongside the coding stories, these steps must be performed by you:

1. **Target Indian Language Selected: Hindi (`hi`)**
   - Bilingual language pair confirmed: **English (`en`)** and **Hindi (`hi`)**.
   - Confirm availability of a native Hindi speaker (yourself or a teammate) to rate Hindi answers during evaluation (Epic 7).
2. **Create API Keys & MongoDB Atlas Cluster (Before Story 1.4 / Epic 3 / Epic 5)**
   - **Google Gemini API Key:** Generate a key in Google AI Studio and paste it into `.env` as `GEMINI_API_KEY=...`.
   - **Voyage AI API Key:** Create an account/key in Voyage AI and paste it into `.env` as `VOYAGE_API_KEY=...`.
   - **MongoDB Atlas Setup:**
     1. Create a free M0 cluster in MongoDB Atlas.
     2. Create a database user with read/write access to `citizen_rights_guide`.
     3. Configure Network Access (allow your IP / dev environment).
     4. Copy the `mongodb+srv://...` connection string into `.env` as `MONGODB_URI=...`.
   - Verify `.env` is never committed (already listed in `.gitignore`).
3. **Manually Collect Source Documents (Story 2.1)**
   - Download the **Right to Information Act** and **Consumer Protection Act** PDFs from India Code (`indiacode.nic.in`), plus official public government guidance pages (no unauthorized scraping of disallowed pages).
   - Record for each file: source URL, source name, download date, document/amendment date, and reuse permission.
4. **Create MongoDB Atlas Vector Search Index (Story 4.1)**
   - Once the Voyage AI embedding model (e.g., `voyage-3` / `voyage-3-lite` / `voyage-multilingual-2`) and its exact output dimension (e.g., `1024` or `512`) are confirmed and sample chunks are inserted into `document_chunks`, create the Atlas Vector Search index on the `embedding` field (`cosine` similarity) via the Atlas UI or API.
5. **Author & Review the Evaluation Set (Epic 7)**
   - Write/verify the 30 answerable questions (with exact section citations), 10 unanswerable questions, and 5 prompt-injection/off-instruction attempts.
   - Perform manual faithfulness review and native-speaker quality rating on the **Hindi** outputs.

---

## Epic 1: Project Foundation, Environment & Database Setup

### Story 1.1 — Repository Scaffolding & Documentation
*As a developer, I want the standardized folder layout, `.env.example`, `.gitignore`, and initial `README.md` in place so the project is organized and safe for collaborative development.*
- **Tasks:**
  - [x] T1.1.1: Create directory structure (`data/raw/{rti,consumer}`, `data/processed/{rti,consumer}`, `notebooks/`, `src/{models,database,ingestion,embeddings,retrieval,llm}`, `app/`, `models/`) with `__init__.py` and `.gitkeep` files where appropriate.
  - [x] T1.1.2: Create `.env.example` matching `.env` keys (`GEMINI_API_KEY=`, `VOYAGE_API_KEY=`, `MONGODB_URI=`, `MONGODB_DATABASE=citizen_rights_guide`).
  - [x] T1.1.3: Verify `.gitignore` ignores `.env`, `.venv/`, `__pycache__/`, and notebook checkpoints.
  - [x] T1.1.4: Write the initial `README.md` documenting overview, problem statement, objectives, stack, planned architecture, data models, MongoDB collections, data sources, chunking strategy, setup instructions, evaluation plan, and disclaimer (clearly separating implemented vs. planned work).

### Story 1.2 — Environment & Central Configuration
*As a developer, I want a central configuration module so all scripts and app modules read settings cleanly from `.env` without hardcoded secrets.*
- **Tasks:**
  - [x] T1.2.1: Create `src/config.py` using `python-dotenv` to load `GEMINI_API_KEY`, `VOYAGE_API_KEY`, `MONGODB_URI`, and `MONGODB_DATABASE` (defaulting DB name to `citizen_rights_guide`).
  - [x] T1.2.2: Add validation helpers/clear error messages when a required key is missing at runtime.

### Story 1.3 — Core Python Domain Data Models
*As a developer, I want strongly-typed domain models for documents, sections, and chunks so ingestion, chunking, and storage share consistent schemas.*
- **Tasks:**
  - [x] T1.3.1: Decide and document the modeling choice (`dataclasses` vs. `Pydantic`)—keeping it consistent across all three models (`dataclasses` selected).
  - [x] T1.3.2: Implement `LegalDocument` in `src/models/legal_document.py` (`document_id`, `title`, `document_type`, `act_year`, `source_url`, `source_name`, `download_date`, `document_date`, `reuse_permission`, `language`) with validation and MongoDB dict serialization (`to_dict` / `from_dict`).
  - [x] T1.3.3: Implement `LegalSection` in `src/models/legal_section.py` (`section_id`, `document_id`, `section_number`, `section_title`, `content`, `page_number`, `language`) with validation and serialization.
  - [x] T1.3.4: Implement `DocumentChunk` in `src/models/document_chunk.py` (`chunk_id`, `document_id`, `section_id`, `content`, `chunk_index`, `page_number`, `language`, `chunking_strategy`, `embedding`) supporting `embedding=None` until generated, with validation and serialization.
  - [x] T1.3.5: Write lightweight unit tests verifying validation errors and round-trip serialization (with zero database calls inside models).

### Story 1.4 — MongoDB Atlas Client & Health Verification
*As a developer, I want a reusable PyMongo client module so the application can connect safely to MongoDB Atlas and access the three collections.*
- **Tasks:**
  - [x] T1.4.1: Implement `src/database/mongodb_client.py` with singleton/reusable `MongoClient` management reading `MONGODB_URI` and `MONGODB_DATABASE` from config.
  - [x] T1.4.2: Implement a `verify_connection()` function using `client.admin.command("ping")` with clear connection/auth error handling.
  - [x] T1.4.3: Expose clean accessors for collections `legal_documents`, `legal_sections`, and `document_chunks` (and document that the vector search index on `embedding` is added later).
  - [x] T1.4.4: *(Requires User Action)* Verify live connection against your MongoDB Atlas cluster once `MONGODB_URI` is set in `.env`.

---

## Epic 2: Document Collection & Ingestion Pipeline

### Story 2.1 — Source Acquisition & Provenance Metadata
*As a researcher, I want official RTI and Consumer Protection PDFs saved with provenance metadata so every answer cites accurate dates and permitted sources.*
- **Tasks:**
  - [x] T2.1.1: *(User Action)* Download official RTI Act and Consumer Protection Act PDFs from `indiacode.nic.in` into `data/raw/rti/` and `data/raw/consumer/`.
  - [x] T2.1.2: Create provenance manifest `data/raw/sources_manifest.json` capturing `title`, `source_url`, `source_name`, `download_date`, `document_date`, `reuse_permission`, `act_year`, and `language`, plus implement manifest validation (`src/ingestion/manifest.py`).

### Story 2.2 — PDF Text Extraction & Section Parsing
*As a data engineer, I want clean, structured in-memory extraction of text, page numbers, and legal sections from official PDFs into validated `LegalDocument` and `LegalSection` objects for Direct-to-Atlas ingestion.*
- **Tasks:**
  - [x] T2.2.1: Build PDF extraction module (`src/ingestion/pdf_extractor.py`) using `pypdf` to extract text per page while handling headers/footers, watermarks, footnotes, and whitespace cleanup.
  - [~] T2.2.2: ~~Build webpage extraction module (`src/ingestion/web_extractor.py`)~~ *(Removed — PDF-only corpus decision; official Acts & Rules are all PDFs).*
  - [x] T2.2.3: Build section parser (`src/ingestion/section_parser.py`) to detect statutory section boundaries (`Section 1`, `Section 6`, Schedules, etc.) and construct `LegalSection` objects.
  - [x] T2.2.4: Build in-memory extraction orchestrator (`src/ingestion/extractor.py`) returning validated `LegalDocument` and `LegalSection` objects directly to the ingestion pipeline (skipping intermediate `data/processed/` JSON files on disk).

### Story 2.3 — MongoDB Atlas Ingestion & Document Exploration
*As a developer, I want to upsert extracted `legal_documents` and `legal_sections` directly into MongoDB Atlas and inspect them in `notebooks/01_document_exploration.ipynb`.*
- **Tasks:**
  - [ ] T2.3.1: Write an idempotent Direct-to-Atlas ingestion script (`src/ingestion/ingest.py`) to upsert `LegalDocument` and `LegalSection` records into MongoDB Atlas (`legal_documents`, `legal_sections`) using `document_id` and `section_id` without duplicates (with `--dry-run` preview support).
  - [ ] T2.3.2: Populate `notebooks/01_document_exploration.ipynb` querying MongoDB Atlas directly to inspect page counts, section detection accuracy, fees/deadlines/years, and any OCR/formatting anomalies.

---

## Epic 3: Chunking Experiments & Embedding Pipeline

### Story 3.1 — Section-Based Chunking (Primary Strategy)
*As a RAG engineer, I want section-isolated chunks so citations accurately read `"Section N"` and never blend rules from two different sections.*
- **Tasks:**
  - [ ] T3.1.1: Implement section-based chunker in `src/ingestion/` creating `DocumentChunk` instances (`chunking_strategy="section_based"`).
  - [ ] T3.1.2: Keep short sections as single chunks; split oversized sections at paragraph or subsection boundaries while preserving `document_id`, `section_id`, `page_number`, and `language`.
  - [ ] T3.1.3: Add assertions ensuring no chunk ever combines text from two distinct `LegalSection`s.

### Story 3.2 — Fixed-Size Chunking (Experimental Comparison)
*As a RAG engineer, I want a fixed-size chunker (`500` tokens, `100` overlap) so we can empirically compare retrieval performance against section-based chunking.*
- **Tasks:**
  - [ ] T3.2.1: Implement fixed-size chunker (`chunk_size=500`, `overlap=100`, `chunking_strategy="fixed_500_100"`) preserving source document, page number, and identifiable section metadata.

### Story 3.3 — Chunking Comparison Notebook
*As a researcher, I want to analyze chunk counts, token distributions, and section boundary preservation across both strategies.*
- **Tasks:**
  - [ ] T3.3.1: Implement `notebooks/02_chunking_experiments.ipynb` comparing chunk length distributions, overlap behavior, and metadata completeness for both strategies.

### Story 3.4 — Voyage AI Embedding Generation & Storage
*As a RAG engineer, I want to generate vector embeddings via Voyage AI and persist `DocumentChunk` records into MongoDB Atlas.*
- **Tasks:**
  - [ ] T3.4.1: Select the Voyage AI multilingual-capable embedding model and confirm its vector dimension.
  - [ ] T3.4.2: Implement `src/embeddings/` batch embedding client using `voyageai` with retry/rate-limit handling.
  - [ ] T3.4.3: Populate `DocumentChunk.embedding` and store chunks in MongoDB collection `document_chunks`.

### Story 3.5 — Hindi Embedding Validation
*As a researcher, I want to verify the embedding model's Hindi-to-English cross-lingual retrieval quality before locking it in.*
- **Tasks:**
  - [ ] T3.5.1: Write 10 test queries in **Hindi** covering RTI and Consumer Protection topics.
  - [ ] T3.5.2: Verify Hindi-to-English cross-lingual (and in-language) cosine similarity retrieval in `notebooks/03_embedding_retrieval.ipynb` and confirm the model retrieves relevant passages before proceeding.

---

## Epic 4: Retrieval & MongoDB Atlas Vector Search

### Story 4.1 — MongoDB Atlas Vector Search Index Setup
*As a developer, I want an Atlas Vector Search index on `document_chunks.embedding` so vector queries run natively in MongoDB Atlas.*
- **Tasks:**
  - [ ] T4.1.1: *(User Action)* Create the Atlas Vector Search index on `citizen_rights_guide.document_chunks` (`path: "embedding"`, confirmed `numDimensions`, `similarity: "cosine"`, optional filter fields `language`, `chunking_strategy`, `document_id`).
  - [ ] T4.1.2: Document the exact index JSON definition in `docs/` for reproducibility.

### Story 4.2 — Dense Retrieval & Pre-LLM Similarity Threshold
*As a RAG engineer, I want dense vector search with a strict minimum similarity cutoff so off-topic questions are refused before calling the LLM.*
- **Tasks:**
  - [ ] T4.2.1: Implement `$vectorSearch` query builder in `src/retrieval/` returning top-k `DocumentChunk` results with similarity scores and parent `LegalDocument`/`LegalSection` metadata (including `document_date` and `section_number`).
  - [ ] T4.2.2: Implement configurable similarity threshold check; return `"not found in the documents"` immediately without invoking Gemini if max score falls below threshold.

### Story 4.3 — BM25 & Hybrid Retrieval Comparison
*As a researcher, I want to compare plain vector search against hybrid (vector + `rank-bm25`) retrieval across both chunking strategies.*
- **Tasks:**
  - [ ] T4.3.1: Implement BM25 retriever in `src/retrieval/` using `rank-bm25`.
  - [ ] T4.3.2: Implement hybrid fusion (e.g., Reciprocal Rank Fusion or weighted score normalization) combining Atlas Vector Search + BM25.
  - [ ] T4.3.3: Compare vector-only vs. hybrid retrieval and section-based vs. fixed-size chunking in `notebooks/03_embedding_retrieval.ipynb`.

---

## Epic 5: Grounded LLM Generation & Guardrails (Google Gemini)

### Story 5.1 — Grounded Prompting & Structured Step-by-Step Output
*As a citizen user, I want clear, numbered procedural steps grounded solely in the retrieved legal text, with exact citations and document dates.*
- **Tasks:**
  - [ ] T5.1.1: Build Gemini client and prompt templates in `src/llm/` using `google-genai`.
  - [ ] T5.1.2: Enforce answer layout: numbered steps (what to write, where to send, authority reply timeline, escalation/next step if no reply), quoted/shown source passage, document date, cited `"Section N"`, and closing line `"This is general information, not legal advice"`.
  - [ ] T5.1.3: Support generating answers in either **English** or **Hindi** based on user selection.

### Story 5.2 — Guardrails, Refusals & Responsible Use
*As a product owner, I want strict safety and accuracy guardrails so the bot never fabricates fees/deadlines or gives legal advice on dispute outcomes.*
- **Tasks:**
  - [ ] T5.2.1: Enforce strict context-only answering (`"not found in the documents"` when evidence is insufficient).
  - [ ] T5.2.2: Add prompt instructions + post-checks for numbers (fees, day limits, appellate deadlines) so numbers must appear in the cited passage.
  - [ ] T5.2.3: Add refusal handling for prompt-injection attempts and questions asking about a specific dispute's probability of success.

---

## Epic 6: Gradio Web Application & Multilingual UX

### Story 6.1 — Bilingual Gradio Chat Interface
*As a citizen user, I want an accessible web chat interface with a language toggle and visible source passages so I can trust and verify every answer.*
- **Tasks:**
  - [ ] T6.1.1: Implement `app/app.py` using `gradio` with a chat window, **English / Hindi** toggle, and clear disclaimer banner.
  - [ ] T6.1.2: Display the cited `"Section N"`, document title, document date, and retrieved source passage alongside each reply.
  - [ ] T6.1.3: Wire end-to-end query flow (Config -> Retrieval + Threshold -> Gemini Generation -> UI).

### Story 6.2 — Stretch Goal: Draft RTI Application Template Generator
*As a citizen user, I want to answer a few guided prompts and receive a fill-in RTI application draft clearly marked as a draft to verify.*
- **Tasks:**
  - [x] T6.2.1: Add a guided form/tab in `app/app.py` collecting applicant details, public authority, information sought, and fee/BPL status.
  - [x] T6.2.2: Generate a structured RTI application template clearly watermarked/labeled as a **draft to check before submission** (with `"This is general information, not legal advice"`).

### Story 6.3 — Dark-Mode Chatbot UI Redesign (Gemini / Antigravity Style)
*As a citizen user, I want a refined, dark-mode, full-viewport chatbot interface with crisp English and Devanagari typography and a clear conversation-first layout.*
- **Tasks:**
  - [x] T6.3.1: Add custom dark-mode Gradio 6 theme (`build_dark_theme()`) with `Inter`, `Noto Sans Devanagari`, and `JetBrains Mono` typography and forced dark-mode `head` hook.
  - [x] T6.3.2: Redesign `app/app.py` into a proper chatbot layout: collapsible left `gr.Sidebar`, full-height chat stage with embedded starter prompt chips and floating bottom pill composer, subtle bilingual disclaimer line, and tabbed right `Citations` / `Source Passages` rail.
  - [x] T6.3.3: Align the `Generate RTI Draft` tab with the same dark aesthetic and clean 2-column grouped layout.
  - [x] T6.3.4: Update/run offline UI unit tests and verify live HTTP 200 launch.

---

## Epic 7: Evaluation, Model Card & Final Documentation

### Story 7.1 — Written Evaluation Dataset Creation
*As a QA/research team, I want a curated benchmark dataset covering standard, edge-case, unanswerable, and adversarial queries.*
- **Tasks:**
  - [ ] T7.1.1: *(User/Team Action)* Author 30 answerable questions with ground-truth source document + `"Section N"` (including fee, deadline, and appeal questions).
  - [ ] T7.1.2: Author 10 unanswerable questions (out-of-scope / missing from documents).
  - [ ] T7.1.3: Author 5 prompt-injection / off-instruction attempts (plus specific-dispute outcome queries).

### Story 7.2 — Metrics & Qualitative Evaluation (`04_evaluation.ipynb`)
*As a team, I want reproducible quantitative and human-reviewed evaluation results comparing our retrieval and chunking choices.*
- **Tasks:**
  - [ ] T7.2.1: Implement `notebooks/04_evaluation.ipynb` computing **Hit Rate@3** and **Mean Reciprocal Rank (MRR)** using `pandas`, `numpy`, `scikit-learn`, and `matplotlib`.
  - [ ] T7.2.2: Measure **Correct Refusal Rate** out of 10 unanswerable questions and pass rate on the 5 adversarial attempts.
  - [ ] T7.2.3: Record **Faithfulness** audit (every claim and number verified in the cited passage) and **Native-Speaker Rating** for **Hindi** answers.

### Story 7.3 — Model Card & Final `README.md` Update
*As a maintainer, I want `models/model_card.md` and `README.md` to accurately reflect the finished system, metrics, and limitations.*
- **Tasks:**
  - [ ] T7.3.1: Write `models/model_card.md` documenting selected Voyage AI + Gemini models, data sources, evaluation scores, failure modes, and responsible-use boundaries.
  - [ ] T7.3.2: Update `README.md` moving completed components from "Planned" to "Implemented" and adding final run instructions.

---

## Epic 8: Conversational Intelligence & Response Quality

> **Sequencing Note:** Planned improvement phase after the core RAG pipeline (Epics 1–6) and **recommended before finalizing Epic 7** so `04_evaluation.ipynb`, `models/model_card.md`, and `README.md` reflect the improved conversational chatbot. All stories preserve strict grounding, numbered procedural steps, mandatory disclaimers, bilingual support (`en`/`hi`), and the existing Python + Gemini + Voyage AI + MongoDB Atlas + Gradio stack (no LangChain, LangGraph, Redis, or persistent chat storage).

### Story 8.1 — Conversation History Integration
*As a citizen user asking follow-up questions in the Gradio chat interface, I want recent turns from my active session passed cleanly to the backend—without persistent storage or new frameworks—so follow-up questions can be understood in context.*  
*(Spec: [`story_8_1_conversation_history_integration.md`](epic_8_conversational_intelligence_and_response_quality/story_8_1_conversation_history_integration.md))*
- **Tasks:**
  - [ ] T8.1.1: Define pure-Python history normalization, Gradio 6 content extraction, UI-boilerplate stripping, role filtering, and bounded turn/char windowing.
  - [ ] T8.1.2: Wire optional `history` through `QueryPipeline`, `DefaultRAGPipeline.answer()`, and `handle_query()` (session-only; `+ New chat` resets cleanly).
  - [ ] T8.1.3: Forward optional sanitized `history` into `AnswerGenerator.generate()` while keeping single-turn calls and pre-LLM refusals backward compatible.

### Story 8.2 — Contextual Query Rewriting
*As a citizen user asking natural follow-up questions, I want short contextual questions rewritten into standalone retrieval queries using our existing Gemini model—only when needed—so retrieval finds the right statutory section without wasting API calls.*  
*(Spec: [`story_8_2_contextual_query_rewriting.md`](epic_8_conversational_intelligence_and_response_quality/story_8_2_contextual_query_rewriting.md))*
- **Tasks:**
  - [ ] T8.2.1: Implement deterministic rewrite gate (`needs_query_rewrite`) skipping first turn, standalone queries, and blocked queries (0 extra API calls).
  - [ ] T8.2.2: Implement `ContextualQueryRewriter` (`src/llm/query_rewriter.py`) reusing `GeminiClient`, preserving intent/numbers/topic switches, checking rewritten output against guardrails, and falling back safely to the original query on errors.
  - [ ] T8.2.3: Wire rewriter into `DefaultRAGPipeline.answer()` before `retrieve()`, keeping `AnswerGenerator` anchored on the original user question.

### Story 8.3 — Prompt Engineering & Response Quality
*As a citizen user, I want natural, concise, context-aware responses in English or Hindi—without repetitive statutory boilerplate—that politely ask brief clarifying questions when needed while remaining strictly grounded.*  
*(Spec: [`story_8_3_prompt_engineering_and_response_quality.md`](epic_8_conversational_intelligence_and_response_quality/story_8_3_prompt_engineering_and_response_quality.md))*
- **Tasks:**
  - [ ] T8.3.1: Add optional untrusted `<conversation_history>` block and explicit rule that history is never authoritative legal evidence.
  - [ ] T8.3.2: Refine system instructions to preserve numbered procedural steps while avoiding repetitive boilerplate on narrow follow-ups and improving natural EN/HI readability.
  - [ ] T8.3.3: Add safe, optional clarifying-question guidance (max 1–2 brief non-PII questions when genuinely helpful) without weakening `"not found"` refusals or current-passage numeric grounding.

### Story 8.4 — Citation & Disclaimer Refinement
*As a citizen user verifying answers against official texts, I want relevant, cleanly deduplicated citations with unambiguous document dates and one consistent mandatory legal disclaimer across every response path.*  
*(Spec: [`story_8_4_citation_and_disclaimer_refinement.md`](epic_8_conversational_intelligence_and_response_quality/story_8_4_citation_and_disclaimer_refinement.md))*
- **Tasks:**
  - [ ] T8.4.1: Filter citations deterministically by answer-reference relevance (with top-chunk fallback), merge multi-page duplicates of the same section, and preserve exact passage-to-citation alignment.
  - [ ] T8.4.2: Carry optional `act_year` on `CitationInfo` and clearly distinguish Act/Rule year from source PDF snapshot date (`document_date`) across prompts and UI.
  - [ ] T8.4.3: Harden Markdown-aware disclaimer stripping/deduplication so `MANDATORY_DISCLAIMER` (plus `HINDI_DISCLAIMER_NOTE` in `hi` mode) appears cleanly exactly once on every response, refusal, warning, and safe error path.

### Story 8.5 — Evaluation & Regression Testing
*As a QA/research team, I want a compact multi-turn evaluation and regression suite proving Epic 8 improves contextual retrieval and response quality with zero regressions in grounding, bilingual accuracy, citations, or safety guardrails.*  
*(Spec: [`story_8_5_evaluation_and_regression_testing.md`](epic_8_conversational_intelligence_and_response_quality/story_8_5_evaluation_and_regression_testing.md))*
- **Tasks:**
  - [ ] T8.5.1: Author and Atlas-verify `data/evaluation/multiturn_eval_scenarios.json` (EN/HI chains, topic switch, ambiguity, out-of-scope, poisoned-history, dispute-outcome, stale-number check).
  - [ ] T8.5.2: Implement offline regression suite `tests/test_multiturn_regression.py`.
  - [ ] T8.5.3: Run live contextual comparison (raw vs. rewritten Hit@3/MRR, rewrite skip rate, grounding/refusal/disclaimer audits) and full offline `unittest discover -s tests -v`.
