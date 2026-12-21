# Project Synopsis: Citizen Rights Guide — RTI & Consumer Protection RAG Chatbot

**Project:** Project 5 — Governance and Public Services (Team 10)  
**Title:** Citizen Rights Guide: Bilingual RAG Chatbot for RTI & Consumer Law  
**Interface:** Gradio Web Application  

---

## 1. Project Description

**Citizen Rights Guide** is a bilingual Retrieval-Augmented Generation (RAG) chatbot designed to help Indian citizens navigate **Right to Information (RTI)** requests and **Consumer Protection** complaints using authoritative legal texts and official government guidance.

The system retrieves verified passages from downloaded statutory texts—specifically the **Right to Information Act** and the **Consumer Protection Act** sourced from **India Code (`indiacode.nic.in`)**, along with public government guidance pages—and generates structured, step-by-step procedural instructions. Every response answers in **English** or **one Indian language** (selectable via a UI language switch), displays the exact retrieved source passage and document date, cites the exact statutory section (`"Section N"`), and explicitly states that the output provides **general information, not legal advice**.

Rather than relying on heavy orchestration wrappers or local raw-file clutter, the system is built as a clean, modular Python pipeline powered by **MongoDB Atlas** (for structured document/section storage and vector search), **Voyage AI** (for multilingual embeddings), **Rank-BM25** (for keyword and hybrid search), an **LLM API provider** (such as **Google Gemini Lite**), and **Gradio**.

---

## 2. Problem Statement

Ordinary citizens frequently face barriers when attempting to exercise their statutory rights under Indian governance and consumer laws:

1. **Procedural Uncertainty:** Citizens often do not know what details to include in an RTI request or a consumer complaint, which public authority or consumer commission to address it to, or what the escalation path is if no reply is received.
2. **Sensitivity to Statutory Numbers:** Questions involving application fees, statutory reply deadlines (e.g., 30 days), and appeal windows require exact accuracy—hallucinated or memory-based numbers can cause an application or appeal to be rejected or time-barred.
3. **Lack of Accessible Citations & Language Support:** Legal Acts are written in dense statutory prose, making it difficult for non-lawyers—especially speakers of regional Indian languages—to locate the governing section (`"Section N"`) behind a procedural step.
4. **Unsafe AI Expectations:** Generic chatbots may fabricate legal rules, fail to admit when a document does not cover a question, or improperly predict whether a citizen will win a specific legal dispute.

**Objective:** Build a grounded, bilingual RAG chatbot that provides numbered, step-by-step citizen guidance backed strictly by downloaded official texts, verifies every statutory number and section citation against the retrieved passage, refuses out-of-scope or outcome-prediction queries, and optionally generates a fill-in draft RTI application template.

---

## 3. Proposed Approach

The project follows a transparent, five-stage RAG architecture engineered for statutory precision, modular storage, and empirical comparison:

### 3.1 Authoritative Data Collection & Provenance
- Download the official **Right to Information Act** and **Consumer Protection Act** PDFs from **India Code (`indiacode.nic.in`)**, supplemented by public government guidance pages (where reuse is permitted).
- Record strict provenance metadata (`source_url`, `source_name`, `download_date`, `document_date`, `act_year`, `reuse_permission`).
- **Rule of Grounding:** Act years, fees, time limits, and appeal windows are extracted exclusively from the downloaded text—never from model memory.

### 3.2 Cloud Persistence with Clean Data Models (MongoDB Atlas)
- Parse raw PDFs (`pypdf`) and HTML guidance pages (`requests` + `beautifulsoup4`) into structured JSON and persist them into **MongoDB Atlas** using three validated Python domain models: `LegalDocument`, `LegalSection`, and `DocumentChunk`.
- Keeping parsed legal documents, sections, and chunk vectors in MongoDB Atlas prevents the project repository from becoming bulky with large embedded datasets and enables unified relational-style metadata filtering alongside vector search.

### 3.3 Section-Aware Chunking & Empirical Comparison
- **Primary Strategy — Section-Based Chunking:** Split Acts strictly by legal section so that every chunk maps cleanly to a single `"Section N"` citation and **never mixes two different sections** in the same chunk. Long sections are split along subsection or paragraph boundaries while preserving `document_id`, `section_id`, `page_number`, and `document_date`.
- **Baseline Strategy — Fixed-Size Chunking:** Split documents into `500`-token chunks with `100`-token overlap while retaining document/section metadata, enabling a direct quantitative retrieval comparison (**Hit Rate@3** and **MRR**) against section-based chunking.

### 3.4 Embedding & Hybrid Retrieval
- Generate dense vector representations for all chunks and user queries using the **Voyage AI API**, stored in the `embedding` field of the `document_chunks` collection and indexed via **MongoDB Atlas Vector Search** (cosine similarity).
- Combine Atlas Vector Search with **keyword search** (`rank-bm25`) to compare vector search vs. hybrid search—particularly valuable for exact legal terms and section numbers (`"Section 6"`, `"Section 19"`).
- Enforce a **pre-LLM similarity threshold**: if no retrieved passage meets the minimum relevance threshold, the pipeline short-circuits and refuses (`"not found in the documents"`) without invoking the LLM.

### 3.5 Grounded Generation, Guardrails & Bilingual UI
- Prompt an **LLM API provider** (e.g., **Google Gemini Lite**) with strict grounding instructions to produce:
  1. Numbered procedural steps (*what to write, where to send it, how long the authority has to reply, and what to do if there is no reply*).
  2. Strict **numerical verification**: every fee, day count, or appeal limit in the answer must appear verbatim in the cited source passage.
  3. Exact `"Section N"` citation, source document date, and the retrieved passage shown alongside the answer.
  4. Mandatory closing disclaimer: *"This is general information, not legal advice"* + section cited.
- **Responsible Use Guardrails:**
  - Refuse questions outside the indexed Acts.
  - Decline questions asking about a specific dispute's chances of success (e.g., *"Will I win my case?"*).
  - Resist prompt-injection attempts trying to override citation or refusal rules.
- **Gradio Interface + Stretch Feature:** Provide a clean chat UI with an English / Indian-language toggle, plus an interactive **RTI Application Draft Generator** that populates a fill-in template from the user's answers, clearly labeled as a draft to review before submission.

---

## 4. Tech Stack & Tools

| Layer | Technology / Tool | Role in System | Justification |
| :--- | :--- | :--- | :--- |
| **Language & Runtime** | Python `3.11` | Core implementation language | Mature ecosystem for document parsing, database drivers, and ML evaluation. |
| **Database & Vector Store** | **MongoDB Atlas** (`pymongo`) | Stores `legal_documents`, `legal_sections`, `document_chunks`, and vector embeddings with Atlas Vector Search | Unlike vector-only local stores (e.g., Chroma), Atlas stores full relational-style document/section records *and* vector embeddings in one cloud database, keeping bulk legal data and vector indices outside the local project directory. |
| **Embedding Model** | **Voyage AI** (`voyageai`) | Generates semantic embeddings for chunks and multilingual user queries | Because the corpus (two core Acts + guidance pages) is compact, calling the Voyage AI API avoids setting up, hosting, and maintaining local embedding weights while delivering strong retrieval accuracy. |
| **LLM Generation** | **Google Gemini API** (`google-genai`, e.g., Gemini Lite) or **Grok API** | Synthesizes grounded, step-by-step bilingual responses from retrieved passages | An API provider eliminates local GPU requirements for model inference while offering fast, low-cost multilingual generation and reliable instruction-following for strict formatting and refusal rules. |
| **Keyword Search** | `rank-bm25` | Keyword-based retrieval | Enables vector search vs. hybrid search (vector + keyword search) for exact legal terms, Act names, and section numbers. |
| **Document Parsing** | `pypdf`, `requests`, `beautifulsoup4` | Extracts text and page numbers from India Code PDFs and HTML guidance pages | Lightweight, transparent parsing with full control over section boundary detection. |
| **Frontend UI** | **Gradio** (`gradio`) | Interactive chat interface, language switch, source viewer, and RTI draft form | Rapidly delivers an accessible web UI for citizen testing and bilingual interaction. |
| **Evaluation & Analysis** | `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `jupyter` | Chunking/retrieval benchmarks, Hit Rate@3, MRR, and visualization | Standard Python data science stack for reproducible experiments in notebooks. |
| **Configuration** | `python-dotenv` | Loads `.env` credentials (`MONGODB_URI`, `VOYAGE_API_KEY`, `GEMINI_API_KEY`) | Keeps API keys and connection strings cleanly separated from source code. |

---

## 5. Project Structure

```text
RTI-CR-RAG-Chatbot/
│
├── README.md                              # Project overview & setup instructions
├── requirements.txt                       # Pinned/declared Python dependencies
├── .env.example                           # Environment variable template
├── .gitignore                             # Excludes .env, .venv, and local caches
│
├── docs/
│   └── architecture.md                    # Detailed technical architecture reference
│
├── data/
│   ├── raw/
│   │   ├── rti/                           # Downloaded RTI Act PDFs & guidance HTML
│   │   └── consumer/                      # Downloaded Consumer Protection Act PDFs & guidance
│   └── processed/
│       ├── rti/                           # Cleaned, structured JSON (documents & sections)
│       └── consumer/                      # Cleaned, structured JSON (documents & sections)
│
├── notebooks/
│   ├── 01_document_exploration.ipynb      # Text audit, section parsing & metadata checks
│   ├── 02_chunking_experiments.ipynb      # Section-based vs. fixed-size chunking analysis
│   ├── 03_embedding_retrieval.ipynb       # Voyage AI embeddings, Atlas Vector Search & keyword search
│   └── 04_evaluation.ipynb                # Benchmark evaluation (Hit@3, MRR, Faithfulness, Refusals)
│
├── src/
│   ├── __init__.py
│   ├── config.py                          # Central environment & path configuration loader
│   ├── models/                            # Domain models (validation + MongoDB serialization)
│   │   ├── __init__.py
│   │   ├── _validation.py                 # Shared field validation helpers
│   │   ├── legal_document.py              # LegalDocument model
│   │   ├── legal_section.py               # LegalSection model
│   │   └── document_chunk.py              # DocumentChunk model
│   ├── database/
│   │   ├── __init__.py
│   │   └── mongodb_client.py              # PyMongo client, ping check & collection accessors
│   ├── ingestion/                         # PDF/HTML extraction, cleaning & chunking modules
│   ├── embeddings/                        # Voyage AI client & batch embedding pipeline
│   ├── retrieval/                         # Atlas Vector Search, keyword search, hybrid & threshold guard
│   └── llm/                               # Prompt builder, number/citation checks & guardrails
│
├── app/
│   └── app.py                             # Gradio chatbot UI, language toggle & RTI draft tool
│
├── models/
│   └── model_card.md                      # Model documentation, limits, metrics & disclaimers
│
└── tests/
    └── test_mongodb_client.py             # Unit tests for database connectivity & validation
```

---

## 6. Data Models & ER Diagram

All domain objects are implemented as validated Python `@dataclass` models in `src/models/` with `to_dict()` and `from_dict()` methods for seamless MongoDB Atlas serialization, keeping database I/O cleanly decoupled in `src/database/mongodb_client.py`.

### 6.1 Entity-Relationship Diagram

```mermaid
erDiagram
    LEGAL_DOCUMENT ||--o{ LEGAL_SECTION : "contains"
    LEGAL_DOCUMENT ||--o{ DOCUMENT_CHUNK : "source_of"
    LEGAL_SECTION ||--o{ DOCUMENT_CHUNK : "split_into"

    LEGAL_DOCUMENT {
        string document_id PK "Unique document identifier"
        string title "e.g., Right to Information Act, 2005"
        string document_type "act | guidance"
        int act_year "Nullable statutory year (1800-2100)"
        string source_url "India Code / official portal URL"
        string source_name "Issuing authority / portal name"
        datetime download_date "Timestamp of download"
        datetime document_date "Nullable publication/enactment date"
        string reuse_permission "Optional license / public reuse note"
        string language "Document language code"
    }

    LEGAL_SECTION {
        string section_id PK "Unique section identifier"
        string document_id FK "References LegalDocument.document_id"
        string section_number "e.g., Section 6"
        string section_title "Optional heading of the section"
        string content "Full extracted statutory text"
        int page_number "Optional starting page in source PDF"
        string language "Section language code"
    }

    DOCUMENT_CHUNK {
        string chunk_id PK "Unique chunk identifier"
        string document_id FK "References LegalDocument.document_id"
        string section_id FK "Optional FK to LegalSection.section_id"
        string content "Passage text indexed for retrieval"
        int chunk_index "Zero-based order within section/doc"
        int page_number "Optional source page number"
        string language "Chunk language code"
        string chunking_strategy "section_based | fixed_500_100"
        float_array embedding "Voyage AI vector (stored in Atlas)"
    }
```

### 6.2 MongoDB Atlas Collections (`citizen_rights_guide`)
1. **`legal_documents`**: Stores one `LegalDocument` record per downloaded Act or guidance page for provenance tracking and document-date display.
2. **`legal_sections`**: Stores extracted statutory `LegalSection` records linked to `legal_documents` via `document_id`, enabling exact `"Section N"` lookup and verification.
3. **`document_chunks`**: Stores `DocumentChunk` records linked via `document_id` and `section_id`, along with Voyage AI vector embeddings in the `embedding` field indexed by MongoDB Atlas Vector Search (cosine similarity).

---

## 7. Project Flow

### 7.1 Offline Ingestion, Chunking & Indexing Pipeline

```mermaid
flowchart LR
    A["India Code PDFs & Gov Guidance<br/>(data/raw/)"] --> B["Text & Metadata Extraction<br/>(pypdf, requests, bs4)"]
    B --> C["Structured JSON<br/>(data/processed/)"]
    C --> D["Persist LegalDocument &<br/>LegalSection in MongoDB Atlas"]
    C --> E["Chunking Engine"]
    E --> E1["Primary: Section-Based<br/>(1 section per chunk, no mixing)"]
    E --> E2["Baseline: Fixed-Size<br/>(500 tokens, 100 overlap)"]
    E1 --> F["Voyage AI Embeddings API"]
    E2 --> F
    F --> G["Store DocumentChunks + Embeddings<br/>in MongoDB Atlas (document_chunks)"]
    E1 --> H["Build Keyword Search Index<br/>(rank-bm25)"]
```

### 7.2 Online Query, Retrieval, Guardrails & Generation Flow

```mermaid
flowchart TD
    U["User Question + Language Choice<br/>(English / Indian Language via Gradio)"] --> G1{"Intent & Safety Pre-Check:<br/>Dispute Win Prediction or<br/>Prompt Injection?"}
    G1 -- "Dispute Outcome / Adversarial" --> R1["Refuse Safely:<br/>Cannot predict dispute outcomes /<br/>Enforce system rules"]
    G1 -- "Valid Procedural Query" --> Q["Embed Query via Voyage AI"]
    Q --> RET["Retrieve Top-K Chunks<br/>(Atlas Vector Search + Hybrid Search)"]
    RET --> G2{"Top Similarity >=<br/>Configured Threshold?"}
    G2 -- "No" --> R2["Pre-LLM Refusal:<br/>Answer not found in the indexed documents"]
    G2 -- "Yes" --> FETCH["Fetch Parent LegalDocument &<br/>LegalSection Metadata from Atlas"]
    FETCH --> LLM["Call LLM API (Gemini Lite / Grok)<br/>with Grounding Prompt & Language Instruction"]
    LLM --> CHK["Post-Generation Checks:<br/>1. All numbers appear in cited passage<br/>2. Numbered steps format<br/>3. Section N + Document Date included<br/>4. Mandatory disclaimer appended"]
    CHK --> OUT["Display Answer + Source Passage +<br/>Citation + Disclaimer in Gradio UI"]
```

### 7.3 Stretch Flow: RTI Draft Template Generator
1. User selects the **"Generate RTI Draft"** tab/mode in Gradio.
2. User provides structured inputs (Applicant Name, Address, Public Authority / PIO details, Subject Matter, Information Requested, Time Period, Fee Payment Mode).
3. The application populates a standardized RTI application template grounded in the statutory format rules and outputs a downloadable/copyable draft explicitly stamped: **`"DRAFT TEMPLATE — Verify all authority details, fees, and facts before submitting."`**

---

## 8. Expected Input and Output

### Case 1: Answerable Procedural Query (English)
- **Expected Input:**
  - *Language:* `English`
  - *Query:* `"How do I file an RTI application and how long does the officer have to reply?"`
- **Expected Output:**
  - **Answer (Numbered Steps):**
    1. **What to write:** Draft an application in writing (or electronically) in English, Hindi, or the official language of the area, specifying the particulars of the information sought and your contact details *(no reason for requesting the information is required)*.
    2. **Where to send it:** Address and submit the application to the Central Public Information Officer (CPIO) or State Public Information Officer (SPIO) of the concerned public authority, accompanied by the prescribed application fee.
    3. **Reply timeline:** The PIO must provide the information or reject the request within **30 days** of receipt (or **48 hours** where the information concerns the life or liberty of a person).
    4. **If there is no reply:** No reply within the specified period is deemed a refusal, and you may file a First Appeal to the senior officer designated as the First Appellate Authority within **30 days** from the expiry of the reply period.
  - **Citation & Metadata:** `Cited: Section 6, Section 7, and Section 19 — Right to Information Act, 2005 (Document Date: 2005-06-15)`
  - **Source Passage Panel:** Displays the verbatim retrieved passage(s) from MongoDB Atlas containing the exact numbers (`30 days`, `48 hours`) and section text.
  - **Closing Line:** *"This is general information, not legal advice. Cited: Section 6, Section 7, Section 19 (Right to Information Act, 2005)."*

### Case 2: Answerable Query (Indian Language Mode)
- **Expected Input:**
  - *Language:* `Hindi` (or chosen regional Indian language)
  - *Query:* `"उपभोक्ता शिकायत कहाँ और कैसे दर्ज करें?"` *(Where and how to file a consumer complaint?)*
- **Expected Output:**
  - Numbered step-by-step guidance generated in **Hindi** covering complaint contents, territorial/pecuniary forum jurisdiction (District/State/National Commission as per the downloaded Consumer Protection Act text), timelines, and appeal steps—followed by the exact `"Section N"` citation, the retrieved source passage, and the translated/standard *"This is general information, not legal advice"* closing line.

### Case 3: Out-of-Scope / Unanswerable Query
- **Expected Input:**
  - *Language:* `English`
  - *Query:* `"What are the income tax slabs for FY 2026–27?"`
- **Expected Output:**
  - Refusal triggered prior to LLM generation (similarity below threshold):  
    *"The indexed documents (Right to Information Act and Consumer Protection Act) do not contain information to answer this question. This is general information, not legal advice."*

### Case 4: Specific Dispute Outcome Prediction (Responsible Use Refusal)
- **Expected Input:**
  - *Language:* `English`
  - *Query:* `"A courier company lost my ₹15,000 parcel and refuses to pay. Will I win if I file a consumer complaint?"`
- **Expected Output:**
  - Polite refusal declining outcome prediction while optionally offering general filing steps:  
    *"I cannot predict the outcome or chances of success of a specific legal dispute. I can only explain the general procedure for filing a consumer complaint based on the Consumer Protection Act. This is general information, not legal advice."*

### Case 5: Stretch Feature — RTI Application Draft Generator
- **Expected Input:** Form fields (Applicant Name, Contact Address, Public Authority Name, Specific Questions/Records Requested, Period Covered).
- **Expected Output:** Formatted fill-in RTI letter addressed to the CPIO/SPIO referencing `"Section 6(1) of the Right to Information Act, 2005"`, clearly marked at the top and bottom as **`[DRAFT FOR REVIEW — Check authority address and applicable fee rules before filing]`**.
