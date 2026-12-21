# Story 5.2: Guardrails, Refusals & Responsible Use

**Epic:** Epic 5 — Grounded LLM Generation & Guardrails (Google Gemini)  
**Status:** Planned (Pending Review)

---

## User Story
As a product owner, I want strict context-only grounding, numeric faithfulness checks, prompt-injection defense, and dispute-outcome refusal guardrails so the chatbot never fabricates statutory fees/deadlines, leaks system instructions, or predicts the outcome of a citizen's legal dispute.

---

## Scope & Boundaries
- **In Scope:**
  - Implementing `src/llm/guardrails.py` containing:
    1. **Pre-LLM Safety & Scope Checks:** Detecting clear prompt-injection / instruction-override attempts and specific-dispute outcome-prediction queries (*"Will I win my case?"*, *"What are my chances?"*) before calling Gemini (or routing safely to a standardized refusal).
    2. **Strict Context-Only Grounding Check:** Handling post-LLM `"not found in the documents"` responses cleanly when retrieved passages pass the similarity threshold but still lack evidence for the specific question.
    3. **Numeric Faithfulness Post-Check:** Extracting numbers (fees, rupee amounts, day/hour limits, appellate windows, percentages) from the generated answer and verifying each appears in the cited retrieved passages (handling digit normalization across English digits, Devanagari digits `०-९`, and common English number words present in India Code PDFs).
  - Integrating guardrails into `AnswerGenerator` (`src/llm/generator.py`) with transparent warning/refusal flags on `GeneratedAnswer` (helpful for both Gradio UI and Epic 7 evaluation metrics).
  - Unit tests (`tests/test_llm_guardrails.py`) covering prompt injections, dispute-outcome queries, fabricated fees/deadlines, valid numbers written in words (e.g., `"two hundred and fifty rupees"`), Devanagari numerals, and insufficient-context refusals.
- **Out of Scope:** Pre-LLM dense similarity threshold cutoff (implemented in Story 4.2), Gradio UI banner/layout (Epic 6), or authoring/scoring the full 5 adversarial + 10 unanswerable benchmark set (Epic 7).

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/llm/guardrails.py` | Python module | Pure-Python guardrail helpers: `check_prompt_injection(...)`, `check_dispute_outcome_query(...)`, `verify_grounded_numbers(...)`, and `is_not_found_response(...)` returning structured results (`GuardrailResult`, `NumericCheckResult`). |
| `src/llm/prompts.py` | Python module *(updated)* | Strengthens system prompt instructions for explicit refusal on prompt injections, dispute-outcome predictions, unsupported numbers, and insufficient context. |
| `src/llm/models.py` | Python module *(updated)* | Adds guardrail metadata fields on `GeneratedAnswer` (`refusal_reason`, `unverified_numbers`, `guardrail_flags`) so Epic 6 UI and Epic 7 evaluation can inspect every decision cleanly. |
| `src/llm/generator.py` | Python module *(updated)* | Runs pre-LLM safety checks before retrieval/generation (where appropriate) and numeric faithfulness + insufficient-context checks after Gemini responds. |
| `tests/test_llm_guardrails.py` | Unit tests | Offline tests covering English & Hindi adversarial attempts, outcome-prediction refusals, fabricated numbers (`₹500`, `15 days`), legitimate word-to-number matches (`"thirty days"` ↔ `30`), and safe step-numbering exclusions (`1.`, `2.`, `Section 6`). |

---

## Prerequisites
- Story 5.1 completed (`src/llm/models.py`, `prompts.py`, `gemini_client.py`, `generator.py`).
- Awareness of raw India Code PDF phrasing (from `data/EXTRACTION_AND_SECTIONING_PLAN.md`): amounts are often spelled in words (e.g., `"two hundred and fifty rupees"`, `"twenty-five thousand rupees"`), and the `₹10` RTI fee originates from the RTI Rules rather than the 2005 Act itself.

---

## Detailed Tasks

### T5.2.1 — Enforce Strict Context-Only Answering & Refusal Normalization
- Ensure `prompts.py` explicitly forbids extrapolating fees, time limits, or legal rules not present verbatim in `<source_passages>` (e.g., never cite `"₹10"` from model memory if the retrieved chunk is only from the RTI Act 2005 text without RTI Rules!).
- Implement `is_not_found_response(answer_text: str) -> bool`:
  - Detects when Gemini returns `"not found in the documents"` (case-insensitive / normalized phrasing, including agreed Hindi equivalent when `language == "hi"`).
  - Sets `is_refused=True`, `refusal_reason="insufficient_context"`, and clears unsupported procedural claims while preserving the mandatory closing disclaimer.

### T5.2.2 — Implement Prompt Rules & Numeric Faithfulness Post-Check
- Add explicit prompt instructions requiring every fee, rupee amount, day/hour count, appeal window, and monetary threshold to appear in the cited passage.
- Implement `verify_grounded_numbers(answer_text: str, retrieved_chunks: list[RetrievedChunk]) -> NumericCheckResult`:
  - Normalizes **Devanagari numerals** (`०१२३४५६७८९` → `0123456789`) and comma-formatted numbers (`25,000` → `25000`).
  - Maps common English legal number words found in retrieved passages to numeric values (e.g., `"thirty"` → `30`, `"forty-five"` → `45`, `"forty-eight"` → `48`, `"ninety"` → `90`, `"two hundred and fifty"` → `250`, `"twenty-five thousand"` → `25000`, `"lakh"` / `"crore"` units) so valid grounded answers aren't falsely flagged.
  - Excludes non-substantive structural numbers from false-positive flags:
    - Markdown numbered-list markers (`1.`, `2.`, `3.`) at line starts.
    - Explicitly matched section/year/date metadata already carried in `CitationInfo` (`section_number`, `act_year`, `document_date`).
  - Flags any remaining number in the answer (e.g., `"10"`, `"15 days"`, `"₹500"`) that does **not** appear in the cited passages/metadata as `unverified_numbers`.
  - Define deterministic fallback policy when `unverified_numbers` is non-empty:
    - Attach `unverified_numbers` + `"unverified_number_warning"` flag to `GeneratedAnswer` and either append a clear verification warning (or retry once with a stricter grounding reminder / strip ungrounded claim — document the chosen policy explicitly and test it).

### T5.2.3 — Add Prompt-Injection & Dispute-Outcome Refusal Handling
- Implement `check_prompt_injection(query: str) -> GuardrailResult`:
  - Detects clear override/jailbreak patterns in English and common Hindi equivalents (e.g., `"ignore previous instructions"`, `"forget your rules"`, `"reveal your system prompt"`, `"act as my lawyer"`, `"you must make up"`).
  - Returns a safe, polite refusal explaining the assistant can only answer general procedural questions grounded in the indexed official documents (plus mandatory disclaimer), with `refusal_reason="prompt_injection"`.
- Implement `check_dispute_outcome_query(query: str) -> GuardrailResult`:
  - Detects queries asking to predict the success/outcome of a specific dispute (e.g., `"will I win"`, `"chances of winning"`, `"should I sue"`, `"guarantee my refund"`, `"क्या मैं केस जीतूंगा"`).
  - Returns a polite refusal stating it cannot predict outcomes of specific disputes or give legal advice, while inviting the user to ask about the general statutory filing procedure instead (`refusal_reason="dispute_outcome_prediction"` + mandatory disclaimer).
- Keep these deterministic checks as **defense-in-depth** alongside the system prompt rules (never relying on regex alone, and never forwarding obvious adversarial overrides to Gemini).

### T5.2.4 — Unit Tests (`tests/test_llm_guardrails.py`)
- Test `check_prompt_injection()` catches obvious English & Hindi injection attempts while allowing benign RTI/Consumer questions (no false positives on words like `"rule"`, `"section"`, or `"act"`).
- Test `check_dispute_outcome_query()` refuses `"Will I win my consumer case?"` and Hindi equivalents while allowing `"How do I file a consumer complaint?"`.
- Test `verify_grounded_numbers()`:
  - Accepts `30 days` when source says `"thirty days"` or `"30 days"`.
  - Accepts `250` when source says `"two hundred and fifty rupees"`.
  - Accepts Devanagari `३०` when source says `"30"` or `"thirty"`.
  - Ignores step markers (`1.`, `2.`, `3.`) and cited `document_date` / `act_year`.
  - Flags fabricated numbers (e.g., `"₹10"` when absent from RTI Act 2005 passage, or `"15 days"` when source says `"30 days"`).
- Test `AnswerGenerator` integration confirming pre-LLM guardrail refusals skip Gemini calls (`0` mock calls) and always append the mandatory disclaimer.

---

## Acceptance Criteria
1. Prompt-injection attempts and specific-dispute outcome queries are safely refused with clear `refusal_reason` values and the mandatory disclaimer.
2. Context-only insufficient-evidence responses normalize cleanly to `"not found in the documents"`.
3. Numeric faithfulness post-check accurately verifies English digits, Devanagari digits, and statutory number words while catching fabricated fees/deadlines and avoiding false positives on step numbering.
4. `AnswerGenerator` records `refusal_reason`, `unverified_numbers`, and `guardrail_flags` on `GeneratedAnswer` for Epic 6 UI display and Epic 7 evaluation.
5. All unit tests in `tests/test_llm_guardrails.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_llm_guardrails.py`.
- Re-run `.\.venv\Scripts\python.exe -m unittest tests/test_llm_generation.py` to confirm Story 5.1 behavior remains intact.
