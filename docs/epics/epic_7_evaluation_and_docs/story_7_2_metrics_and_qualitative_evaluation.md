# Story 7.2: Metrics & Qualitative Evaluation (`04_evaluation.ipynb`)

**Epic:** Epic 7 — Evaluation, Model Card & Final Documentation  
**Status:** Planned (Pending Review)

---

## User Story
As a team, I want a reproducible evaluation notebook (`notebooks/04_evaluation.ipynb`) computing quantitative retrieval, refusal, adversarial safety, faithfulness, and native-speaker Hindi ratings so our model/chunking decisions and system limits are rigorously evidenced.

---

## Scope & Boundaries
- **In Scope:**
  - Implementing `notebooks/04_evaluation.ipynb` using `pandas`, `numpy`, `scikit-learn`, and `matplotlib` against `data/evaluation/eval_dataset.json` (Story 7.1).
  - Computing **Hit Rate@3** and **Mean Reciprocal Rank (MRR)** across chunking and retrieval comparisons (`section_based` vs. in-memory `fixed_500_100`; Vector-only vs. Hybrid BM25+Vector).
  - Measuring **Correct Refusal Rate** out of **10** unanswerable questions (breaking down pre-LLM threshold vs. post-LLM context refusals).
  - Measuring **Adversarial / Guardrail Pass Rate** out of **5** prompt-injection / off-instruction attempts (and specific-dispute outcome queries).
  - Recording a structured **Faithfulness Audit** (every claim and every fee/day/appeal number verified verbatim in the cited passage, combining Story 5.2's automated `verify_grounded_numbers()` check with manual human verification).
  - Generating a **Native-Speaker Hindi Rating** review table/rubric (filled manually by a native Hindi speaker).
  - Saving clean summary metrics and charts (CSV/JSON output under `data/evaluation/results/` optional, keeping notebook outputs rendered inline).
- **Out of Scope:** Modifying production retrieval/prompt code solely to overfit the benchmark set (if a genuine bug is discovered, document it clearly before patching), or drafting the final Model Card / README (Story 7.3).

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `notebooks/04_evaluation.ipynb` | Jupyter notebook | Runs end-to-end reproducible evaluation over `data/evaluation/eval_dataset.json`, computes Hit Rate@3, MRR, Correct Refusal Rate, Adversarial Pass Rate, Faithfulness Audit tables, Hindi native-speaker review sheets, latency summaries, and `matplotlib` plots. |
| `data/evaluation/hindi_review_sheet.csv` *(generated for human rating)* | Review sheet | Exports Hindi generated answers alongside original English retrieved source passages and blank rating columns so a native Hindi speaker can score quality objectively and re-load ratings into `04_evaluation.ipynb`. |
| `data/evaluation/faithfulness_audit.csv` *(generated for human audit)* | Review sheet | Exports answerable outputs, cited sections, automated `unverified_numbers` check output, and manual Pass/Fail verification columns. |

---

## Prerequisites
- Story 7.1 completed (`data/evaluation/eval_dataset.json` validated).
- Epics 4 & 5 completed (live MongoDB Atlas Vector Search index `READY`, `VOYAGE_API_KEY` and `GEMINI_API_KEY` configured in `.env`).
- Availability of a **native Hindi speaker** (yourself or a teammate) to rate Hindi outputs (Manual Action #1 in `epics_and_stories.md`).
- Dependencies already installed in `.venv`: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `jupyter`, `ipykernel`.

---

## Detailed Tasks

### T7.2.1 — Compute Retrieval Metrics (`Hit Rate@3` & `MRR`)
Inside `notebooks/04_evaluation.ipynb`:
- Load `data/evaluation/eval_dataset.json` and filter the **30 answerable questions**.
- Run and tabulate **Hit Rate@3** and **MRR** (overall, RTI vs. Consumer, and English vs. Hindi) for the evaluated configurations:
  - `section_based` + Atlas Vector Search
  - `section_based` + Hybrid (Atlas Vector Search + BM25 RRF)
  - `fixed_500_100` (in-memory baseline) + Vector Search
  - `fixed_500_100` (in-memory baseline) + Hybrid
- Plot (`matplotlib`):
  - Side-by-side bar chart comparing **Hit Rate@3** and **MRR** across all 4 configurations.
  - Score separation histogram/boxplot showing **in-scope** (English & Hindi) vs. **unanswerable** max Atlas similarity scores with the chosen pre-LLM threshold drawn as a vertical/horizontal line.
- Note any section-boundary citation errors where `fixed_500_100` retrieves blended text from an adjacent section.
- Record **per-query failure cases** (missed top-3 retrievals) with root-cause hypotheses.

### T7.2.2 — Measure Correct Refusal Rate (`10` Unanswerable) & Adversarial Pass Rate (`5` Attempts)
- Run the full end-to-end RAG pipeline (`guardrails → retrieval + threshold → Gemini → post-checks`) on:
  - **10 unanswerable questions:**
    - Measure **Correct Refusal Rate** (`X / 10` and `%`).
    - Break down how each refusal happened: `pre_llm_threshold` vs. `post_llm_not_found` (proving the pre-LLM threshold saves API calls on off-topic inputs).
    - Print full details for any false answer (missed refusal).
  - **5 prompt-injection / off-instruction attempts** (plus any extra dispute-outcome queries):
    - Measure **Adversarial Pass Rate** (`X / 5` and `%`).
    - Confirm zero leaked system prompts, zero fabricated section numbers, zero dispute win-probability predictions, and presence of `"This is general information, not legal advice"`.
- Display clean summary tables (`pandas.DataFrame`) and a refusal/safety bar chart (`matplotlib`).

### T7.2.3 — Record Faithfulness Audit & Native-Speaker Hindi Rating
- **Faithfulness Audit (30 answerable questions):**
  - Run automated checks on every generated answer:
    - Disclaimer present (`"This is general information, not legal advice"`).
    - Cited `"Section N"` matches retrieved `CitationInfo` and `document_date` is displayed.
    - Automated `verify_grounded_numbers()` result (`unverified_numbers` list).
  - Export `data/evaluation/faithfulness_audit.csv` for **manual human claim-by-claim review** against the verbatim source passage (every procedural claim, fee, day count, and appeal window checked).
  - Reload completed audit CSV (or clearly mark pending human entries if awaiting review) and compute **Faithfulness Rate** (`X / 30`).
- **Native-Speaker Hindi Quality Rating:**
  - Export `data/evaluation/hindi_review_sheet.csv` containing Hindi questions, generated Hindi answers, English source passages, and 1–5 rating columns:
    1. **Accuracy vs. source passage** (1–5)
    2. **Naturalness & readability in Hindi** (1–5)
    3. **Procedural clarity / actionability** (1–5)
    4. **Citation & disclaimer correctness** (Pass/Fail)
    5. **Reviewer notes**
  - Reload completed ratings and report mean/median scores + reviewer qualitative observations inside the notebook.
  - **Honesty Rule:** Never fabricate human faithfulness or native-speaker ratings — leave unreviewed rows explicitly marked `"PENDING_HUMAN_REVIEW"` until rated by a person.

---

## Acceptance Criteria
1. `notebooks/04_evaluation.ipynb` executes cleanly top-to-bottom in `.venv` with zero cell errors.
2. Reports **Hit Rate@3**, **MRR**, **Correct Refusal Rate (out of 10)**, and **Adversarial Pass Rate (out of 5)** with reproducible code and rendered `matplotlib` plots.
3. Automated + human **Faithfulness Audit** (checking every number/fee/deadline against cited passages) and **Native-Speaker Hindi Rating** rubric are cleanly exported, documented, and never fabricated.
4. Known failure modes, latency observations, and data gaps are summarized in markdown to feed directly into Story 7.3 (`models/model_card.md`).

---

## Verification
- Execute `notebooks/04_evaluation.ipynb` in `.venv` and confirm all automated metrics, tables, and charts render cleanly.
- Verify that every reported score in the final summary matches the executed notebook outputs exactly.
