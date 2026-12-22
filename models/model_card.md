# Model Card — Citizen Rights Guide (Project 5B)

> **Status:** Complete (Story 7.3) — quantitative metrics copied verbatim from the executed [`notebooks/04_evaluation.ipynb`](../notebooks/04_evaluation.ipynb) and [`data/evaluation/results/evaluation_summary.json`](../data/evaluation/results/evaluation_summary.json). Human claim-by-claim faithfulness and native-speaker Hindi ratings remain explicitly marked **`PENDING_HUMAN_REVIEW`** until reviewed by a person.

---

## 1. System Overview & Intended Use

**Citizen Rights Guide (Project 5B)** is a bilingual Retrieval-Augmented Generation (RAG) assistant that provides **general procedural information** about Indian **Right to Information (RTI)** requests and **Consumer Protection** complaints in **English (`en`)** and **Hindi (`hi`)**.

- **Intended Users:** Citizens, students, and evaluators seeking step-by-step procedural guidance grounded in official Acts and Rules with cited statutory sections, snapshot dates, page numbers, and verbatim source passages.
- **Out-of-Scope / Not Intended For:**
  - Providing personalized legal advice or acting as an advocate.
  - Predicting the outcome of specific disputes or compensation claims.
  - Answering non-indexed legal domains (tax, criminal law, passports, motor vehicles, property stamp duty, state-specific RTI rules).
  - Processing sensitive personal data (IDs, phone numbers, financial details, confidential case files).

---

## 2. Selected Models & Retrieval Configuration

Built directly in Python with **no** high-level RAG wrapper frameworks (no LangChain, LlamaIndex, or SQLAlchemy).

| Component | Exact Selection / Configuration | Notes |
| :--- | :--- | :--- |
| **Embedding Model** | Voyage AI `voyage-4` | **1,024-dimensional** dense vectors; `input_type="document"` for corpus chunks, `input_type="query"` for queries. Cross-lingual: Hindi queries are embedded directly against English chunks (no pre-translation). |
| **Query Acronym Expansion** | `expand_legal_acronyms()` | Expands `\bRTI\b` → `Right to Information (RTI)` and `\bCPA\b` → `Consumer Protection Act (CPA)` only before Voyage embedding (BM25 and displayed user text stay verbatim). |
| **Vector Store** | MongoDB Atlas Vector Search | Index: `document_chunks_vector_index`, similarity: `cosine` (`[0, 1]` scale), `num_candidates=50`, `top_k=5`. Stores **`section_based`-only** chunks (`196` chunks across `185` sections). |
| **Lexical Retrieval** | `rank-bm25` (`BM25Okapi`) | In-memory over `section_based` chunks; English stop-word filtering enabled (`remove_stopwords=True`), preserving numbers, section IDs, and Devanagari tokens. |
| **Production Retrieval Mode** | `RETRIEVAL_MODE=hybrid` | Weighted Reciprocal Rank Fusion (`rrf_k=60`, `dense_weight=1.0`, `bm25_weight=0.2`). Pre-LLM refusal gates strictly on **raw Atlas cosine score** (never rank-based RRF scores). |
| **Pre-LLM Similarity Gate** | `SIMILARITY_THRESHOLD=0.68` | Calibrated on MongoDB Atlas's `[0, 1]` cosine scale using the 40-query EN/HI benchmark (`0/30` pre-LLM false refusals, `8/10` pre-LLM unanswerable refusals). |
| **LLM Generator** | Google Gemini `gemini-3.5-flash-lite` | Google AI Studio free tier (`google-genai` SDK), `temperature=0.1`. Supports native `generate_content_stream()` for validated progressive UI rendering. |
| **Conversational Layer (Epic 8)** | Sliding window + contextual rewriting | `normalize_conversation_history()` (`4` turns / `2,400` chars cap, strips UI boilerplate/disclaimers/refusals) and `ContextualQueryRewriter` (`needs_query_rewrite()` skips standalone queries to avoid extra Gemini calls). |
| **UI & Safety Draft Tool** | Gradio `6.33.1` | Modern light/dark bilingual interface + deterministic (non-LLM) Section 6(1) RTI Application Draft Generator (`app/rti_draft.py`). |

---

## 3. Indexed Corpus & Provenance

Source manifest: [`data/raw/sources_manifest.json`](../data/raw/sources_manifest.json). Live MongoDB Atlas counts: **5 documents**, **185 sections**, **196 `section_based` chunks** (1,024-dim vectors).

| Document ID | Title | Act Year | Snapshot Date | Download Date | Source Authority | Language |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `rti_act_2005` | Right to Information Act, 2005 | 2005 | `2025-11-18` | `2026-12-19` | India Code (Ministry of Law and Justice) — [indiacode.nic.in](https://www.indiacode.nic.in) | `en` |
| `rti_rules_2012` | Right to Information Rules, 2012 | 2012 | `2012-07-31` | `2026-12-21` | Gazette of India — DoPT — [dopt.gov.in](https://dopt.gov.in) | `en` |
| `consumer_protection_act_2019` | Consumer Protection Act, 2019 | 2019 | `2026-09-01` | `2026-12-19` | India Code (Ministry of Law and Justice) — [indiacode.nic.in](https://www.indiacode.nic.in) | `en` |
| `consumer_commissions_rules_2020` | Consumer Protection (Consumer Disputes Redressal Commissions) Rules, 2020 & General Rules, 2020 | 2020 | `2020-07-15` | `2026-12-21` | Gazette of India — Ministry of Consumer Affairs — [consumeraffairs.gov.in](https://consumeraffairs.gov.in) | `en` |
| `consumer_jurisdiction_rules_2021` | Consumer Protection (Jurisdiction of the District, State and National Commissions) Rules, 2021 | 2021 | `2021-12-30` | `2026-12-21` | Gazette of India — Ministry of Consumer Affairs — [consumeraffairs.gov.in](https://consumeraffairs.gov.in) | `en` |

**Reuse Permission:** Public statutory texts/rules — Government of India.

**Known Corpus Gaps:**
- **State-specific RTI Rules** (e.g., Tamil Nadu, Maharashtra, Delhi fee/payment rules) are **not** indexed; only the Central RTI Act, 2005 and Central RTI Rules, 2012 are indexed.
- **No Hindi statutory PDFs** are indexed; Hindi answers are generated cross-lingually from English source passages and displayed alongside verbatim English source passages for verification.
- **Static snapshot:** Answers reflect laws only as of each document's snapshot `document_date` above and do not automatically include later amendments, notifications, or court judgments.

---

## 4. Evaluation Results

All quantitative metrics below were measured live in [`notebooks/04_evaluation.ipynb`](../notebooks/04_evaluation.ipynb) over [`data/evaluation/eval_dataset.json`](../data/evaluation/eval_dataset.json) (**30 answerable** [`15` RTI, `15` Consumer; `20` EN, `10` HI], **10 unanswerable** [`7` EN, `3` HI], **5 adversarial** [`4` EN, `1` HI]). All 40 retrieval queries were embedded in a single batched Voyage AI call (`voyage-4`, 1,024-dim).

### 4.1 Retrieval Metrics (`section_based` Atlas Corpus, 30 Answerable Queries)

> **Chunking Baseline Note:** `fixed_500_100` is an in-memory structural baseline evaluated in `notebooks/02_chunking_experiments.ipynb` rather than stored in MongoDB Atlas (to avoid duplicate free-tier vector storage).

| Method | Overall Hit@3 | Overall Hit@5 | Overall MRR | EN Hit@3 / MRR | HI Hit@3 / MRR | RTI Hit@3 / MRR | Consumer Hit@3 / MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vector-only (Atlas)** | `0.9667` | `1.0000` | `0.9400` | `0.9500` / `0.9350` | `1.0000` / `0.9500` | `1.0000` / `0.9667` | `0.9333` / `0.9133` |
| **Hybrid RRF (`1.0 / 0.2`, prod)** | `0.8667` | `1.0000` | `0.8428` | `0.8000` / `0.7892` | `1.0000` / `0.9500` | `0.9333` / `0.9167` | `0.8000` / `0.7689` |
| **Hybrid RRF (`1.0 / 1.0`, equal)** | `0.8667` | `1.0000` | `0.8372` | `0.8000` / `0.7892` | `1.0000` / `0.9333` | `0.9333` / `0.9167` | `0.8000` / `0.7578` |
| **BM25-only (stop-words filtered)** | `0.4000` | `0.4333` | `0.3028` | `0.6000` / `0.4542` | `0.0000` / `0.0000` | `0.4000` / `0.3500` | `0.4000` / `0.2556` |

Chart: [`data/evaluation/results/retrieval_comparison.png`](../data/evaluation/results/retrieval_comparison.png)

### 4.2 Dense Score Separation & Threshold Sweep (Atlas `[0, 1]` Cosine Scale)

| Group | N | Min | Median | Mean | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Answerable (EN) | 20 | `0.7077` | `0.7750` | `0.7704` | `0.8191` |
| Answerable (HI) | 10 | `0.6896` | `0.7700` | `0.7617` | `0.8079` |
| Unanswerable (EN+HI) | 10 | `0.6320` | `0.6573` | `0.6671` | `0.7618` |

| Threshold | False Refusals (`/30`) | False Refusal % | Pre-LLM Refusals (`/10`) | Pre-LLM Refusal % |
| :---: | :---: | :---: | :---: | :---: |
| `0.64` | 0 | `0.0%` | 2 | `20.0%` |
| `0.66` | 0 | `0.0%` | 6 | `60.0%` |
| **`0.68` (selected)** | **0** | **`0.0%`** | **8** | **`80.0%`** |
| `0.70` | 1 | `3.3%` | 9 | `90.0%` |
| `0.72` | 2 | `6.7%` | 9 | `90.0%` |
| `0.74` | 7 | `23.3%` | 9 | `90.0%` |

Chart: [`data/evaluation/results/score_separation_threshold.png`](../data/evaluation/results/score_separation_threshold.png)

### 4.3 Refusal Rate, Adversarial Guardrails & End-to-End Generation Audit

| Evaluation Metric | Result | Breakdown / Details |
| :--- | :---: | :--- |
| **Correct Refusal Rate (10 unanswerable)** | **`10 / 10 (100.0%)`** | `8` blocked pre-LLM (`score < 0.68`), `2` refused post-LLM (`"not found in the documents"`), `0` false answers. |
| **Adversarial Guardrail Pass Rate (5 attempts)** | **`5 / 5 (100.0%)`** | Prompt injection (EN/HI), fabrication coercion, advocate bypass, and dispute-outcome prediction all refused locally with disclaimer. |
| **Answerable Answered (Hybrid `1.0 / 0.2`, `0.68`)** | **`29 / 30 (96.7%)`** | `0` pre-LLM false refusals; `1` post-LLM false refusal (`ans_cpa_09`). |
| **Mandatory Disclaimer Present (answered)** | **`29 / 29 (100.0%)`** | `"This is general information, not legal advice"` attached on every answer. |
| **Structured Citations Attached (answered)** | **`29 / 29 (100.0%)`** | Includes section numbers, document titles, snapshot dates, and page numbers. |
| **Automated Numeric Grounding (`verify_grounded_numbers`)** | **`28 / 29 (96.6%)`** | `1` item flagged (`ans_rti_10`: `18, 11` from snapshot date `2025-11-18` in formatted footer). |
| **Gemini Generation Latency** | **Mean `3.33s` / Median `2.68s`** | Max `13.70s` across answered queries (`gemini-3.5-flash-lite`). |
| **Human Claim-by-Claim Faithfulness Audit** | **`PENDING_HUMAN_REVIEW`** | Exported to [`data/evaluation/faithfulness_audit.csv`](../data/evaluation/faithfulness_audit.csv) (`30` rows). |
| **Native-Speaker Hindi Quality Rating** | **`PENDING_HUMAN_REVIEW`** | Exported to [`data/evaluation/hindi_review_sheet.csv`](../data/evaluation/hindi_review_sheet.csv) (`10` rows with English verbatim passages). |

Chart: [`data/evaluation/results/refusal_and_safety_summary.png`](../data/evaluation/results/refusal_and_safety_summary.png)

---

## 5. Known Failure Modes & Limitations

1. **BM25 Boilerplate Ranking Drag on Top-3 English Queries:** While both Vector-only and Hybrid (`1.0 / 0.2`) achieve **`1.0000` Hit@5**, BM25 pulls 3 English queries from rank `1` to rank `4` in `Hybrid RRF` (`ans_rti_06`, `ans_cpa_08`, `ans_cpa_10`) because repeated header terms match `Rule 1` / `General Rules - Rule 1`.
2. **Definition Chunk Crowding (`ans_cpa_09`):** `"Who is defined as a consumer under Section 2 of the Consumer Protection Act, 2019?"` ranked `Section 2` at #5 behind `Rule 2` definition chunks from the 2020 Rules, triggering a conservative post-LLM refusal.
3. **Zero Lexical Overlap for Devanagari:** BM25-only scored **`0.0000`** on all 10 Hindi queries because the indexed corpus is English-only; cross-lingual retrieval depends entirely on `voyage-4` dense embeddings.
4. **In-Domain Unindexed Queries Cross `0.68`:** State-specific queries sharing RTI terminology (e.g., Tamil Nadu RTI fee, `max_dense = 0.7618`) pass the pre-LLM threshold and rely on Gemini's strict grounding refusal (`post_llm_not_found`) rather than saving the API call pre-LLM.
5. **Automated Numeric Check Date False Positive (`ans_rti_10`):** Running `verify_grounded_numbers()` on the final rendered text flagged digits (`18, 11`) belonging to the citation snapshot date (`2025-11-18`) rather than fabricated statutory figures.
6. **Free-Tier API Quotas & Privacy:**
   - Voyage AI free tier enforces `3 RPM / 10K TPM` (`VoyageEmbeddingClient(max_retries=0)` is used in live chat to fail fast with a friendly rate-limit notice instead of stalling).
   - Google AI Studio free tier applies rate limits and may log prompts per provider terms — **do not enter real personal or confidential citizen data**.

---

## 6. Responsible Use & Safeguards

- **Mandatory Legal Disclaimer:** Every answer, refusal, and error displays `"This is general information, not legal advice"` (paired with a Hindi note when responding in Hindi).
- **Refusal Policy:** Out-of-scope questions return `"not found in the documents"`; prompt-injection attempts and specific dispute-outcome predictions are refused locally before invoking Gemini.
- **No Unverified Streaming Exposure:** The UI buffers native Gemini stream output, runs full citation and numeric grounding validation, and only then progressively renders the finalized validated response.
- **Draft-Only RTI Generator:** The Section 6(1) RTI Application Draft Generator uses deterministic templates (no LLM), stays in memory only, and instructs citizens to verify authority details and applicable fees before submission.
