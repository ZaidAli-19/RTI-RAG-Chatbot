# Story 8.4: Citation & Disclaimer Refinement

**Epic:** Epic 8 — Conversational Intelligence & Response Quality  
**Status:** Planned (Pending Review & Approval)  
**Depends On:** Story 5.1, Story 5.2, Story 6.1, Story 6.3, Story 8.3  
**Recommended Order:** 4 of 5 (finalize output contract before Story 8.5 regression tests)

---

## Objective / User Story
As a citizen user verifying legal answers against official documents, I want only relevant, cleanly deduplicated citations—with unambiguous document dates (distinguishing Act/Rule year from document snapshot date)—and a single consistent mandatory legal disclaimer across every response path so citations feel trustworthy instead of noisy or confusing.

---

## Already Implemented (Do Not Duplicate)
- `src/llm/models.py` already provides `CitationInfo`, `format_section_label()` (normalizing bare `"6"` → `"Section 6"` without double-prefixing `"Rule 3"` or `"Schedule-I"`), `format_document_date()`, `MANDATORY_DISCLAIMER`, and `HINDI_DISCLAIMER_NOTE`.
- `src/llm/generator.py` already extracts citations deterministically from retrieved chunks (never trusting LLM-hallucinated metadata), deduplicates verbatim `source_passages`, strips trailing disclaimers before re-appending canonically, and appends a `Sources:` footer.
- `app/app.py` already renders `Citations` and `Source Passages` tabs inside the collapsible `Sources & Verbatim Passages` accordion and validates `http://` / `https://` URLs.
- **Concrete gaps found:**
  1. **Unfiltered top-`k` citations:** `_extract_citations()` in `src/llm/generator.py` attaches *every* retrieved chunk (`top_k=5`) even when only 1–2 sections are actually relevant or cited in the generated answer—cluttering the `Sources:` footer and `Citations` tab with tangential sections.
  2. **Same-section multi-page duplicates:** `CitationInfo.dedup_key()` includes `page_number`, so one oversized section spanning two retrieved sub-chunks (e.g., `Section 2`, `p. 3` and `p. 4`) appears twice as separate citation bullets.
  3. **Ambiguous date representation:** `format_document_date()` outputs bare `YYYY-MM-DD` (e.g., `2026-09-01` for `consumer_protection_act_2019`, without carrying `act_year=2019` on `CitationInfo` or explaining whether the date is the enactment date vs. PDF consolidation/snapshot date).
  4. **Disclaimer edge cases & duplication:**
     - `_strip_trailing_disclaimers()` in `src/llm/generator.py` does not strip markdown-wrapped variants (e.g., `*This is general information, not legal advice.*` or `**...**`), and mid-body removal in `_finalize_answer_text()` only cleans `parts[0]` and does not deduplicate wrapped `HINDI_DISCLAIMER_NOTE` variants.
     - Verify `format_assistant_message()`, `format_citations_markdown()`, `format_passages_markdown()`, refusal paths, safe error paths, and clarifying-question responses emit `MANDATORY_DISCLAIMER` cleanly **once** per chat bubble (no double-period, no bold/italic echo).
  5. **Passage-to-citation alignment:** `app/app.py` checks `len(answer.source_passages) == len(answer.citations)` (`format_passages_markdown()`). Filtering/merging citations must preserve explicit alignment so passage labels never attach the wrong section heading!

---

## Scope & Boundaries
- **In Scope:**
  - Improving **citation relevance** deterministically (zero extra LLM calls) in `src/llm/generator.py`:
    - Keeping citations that are **either** explicitly referenced in the generated answer text (matching normalized section labels like `Section 6`, `Rule 3`, `Schedule-I`, including sub-clauses like `Section 6(1)` mapping to `Section 6`) **or** serve as the top supporting chunk when the answer lacks explicit section mentions (safe fallback so a grounded answer never ends up with zero citations).
    - Merging multi-page chunks of the same `(document_title, section_number, document_date, source_url)` into a clean citation entry with a consolidated page range / page list (e.g., `pp. 3–4` or `pp. 3, 5`) while keeping `source_passages` mapped accurately (e.g., adding optional `passage_labels` or per-passage metadata if needed, or keeping `CitationInfo` + passage alignment explicit).
  - Improving **document date clarity** on `CitationInfo` (`src/llm/models.py`) and `app/app.py`:
    - Carrying optional `act_year: Optional[int] = None` from `RetrievedChunk` onto `CitationInfo` (backward-compatible default `None`, serialized in `to_dict()`).
    - Formatting dates clearly in `format_line()` and `_format_single_citation()` (e.g., `Document snapshot: 2025-11-18` or `dated 2025-11-18 (Act year: 2005)` when `act_year` differs from the snapshot year, and localized Hindi label in `hi` mode).
  - Hardening **disclaimer normalization & consistency**:
    - Updating `_strip_trailing_disclaimers()` and `_finalize_answer_text()` in `src/llm/generator.py` to strip Markdown-wrapped (`*...*`, `_..._`, `**...**`), trailing-period, and duplicate `MANDATORY_DISCLAIMER` / `HINDI_DISCLAIMER_NOTE` lines cleanly—including in clarifying-question responses, refusals, unverified-number warnings, and safe error messages.
    - Checking `src/llm/prompts.py` so prompts avoid double-echoing disclaimers unnecessarily if already enforced deterministically (keep the prompt directive concise and let `_finalize_answer_text()` guarantee exact canonical placement).
  - Keeping all `GeneratedAnswer.to_dict()` fields backward compatible (additions optional only).
- **Out of Scope:**
  - Changing retrieval ranking, `top_k`, similarity threshold, or chunking strategy.
  - Allowing Gemini to invent citation metadata (`document_title`, `source_url`, `document_date`) — metadata always originates from Atlas `RetrievedChunk`.
  - Removing the mandatory disclaimer from any surface.
  - Modifying the RTI Draft Generator's separate draft watermarks (already verified in Story 6.2).

---

## Affected Components

| File | Type | Role / Change Summary |
| :--- | :--- | :--- |
| `src/llm/models.py` | Python module *(updated)* | Adds optional `act_year` (and optional `page_numbers: list[int]` or consolidated page formatter) to `CitationInfo`; improves `format_line()` and `format_document_date()` clarity (e.g., `Document dated YYYY-MM-DD`). |
| `src/llm/generator.py` | Python module *(updated)* | Filters citations by answer-reference relevance (with top-chunk fallback), merges multi-page duplicate entries of the same section cleanly, aligns `source_passages` with cited chunks, and hardens Markdown-aware disclaimer stripping/deduplication. |
| `src/llm/prompts.py` | Python module *(minor update)* | Aligns prompt citation-date phrasing with refined document-date formatting (`document_date` / `act_year` clearly labeled in `<passage>` header). |
| `app/app.py` | Python module *(updated)* | Updates `_format_single_citation()` and `format_passages_markdown()` to render clear snapshot dates, merged pages, and guaranteed accurate passage-to-section labels even when citation counts differ from passage counts. |
| `tests/test_llm_generation.py` | Unit tests *(updated)* | Adds tests for citation relevance filtering, fallback when no explicit section is mentioned, multi-page merging, `act_year` + snapshot date display, and Markdown-wrapped disclaimer deduplication. |
| `tests/test_app_pipeline.py` | Unit tests *(updated)* | Verifies UI citation formatting, passage label alignment, refusal/error disclaimer consistency, and safe URL checks. |

---

## Detailed Tasks

### T8.4.1 — Citation Relevance Filtering & Multi-Page Deduplication
- In `src/llm/generator.py`:
  - Parse normalized section/rule references cited in `raw_text` (e.g., `Section 6`, `Section 6(1)` → `Section 6`, `Rule 3`, `Schedule-I`).
  - Keep retrieved chunks whose section is referenced in `raw_text` (preserving retrieval rank order); if the answer mentions **none** of the retrieved section labels explicitly, fall back to keeping the top-ranked chunk(s) so citations are never silently empty.
  - Consolidate multiple chunks belonging to the same `(document_title, section_number, document_date, source_url)` into one `CitationInfo` with sorted unique page numbers (displayed cleanly as `p. 3` or `pp. 3–4` / `pp. 3, 6`).
  - Ensure `source_passages` contains only the verbatim passages corresponding to the retained citations (preserving exact rank order and keeping passage labels aligned with the right section/document/date!).

### T8.4.2 — Clear Document Date & `act_year` Representation
- Extend `CitationInfo` with optional `act_year: Optional[int] = None` (populated from `RetrievedChunk.act_year`).
- Make `format_line()` / `_format_single_citation()` distinguish clearly between:
  - Enactment/Act year (e.g., `2005`, `2019`) when present and already different from the PDF date year, and
  - Source document date / snapshot (`2025-11-18`, `2026-09-01`, or `"Date not available"` when missing).
- Pass `act_year` into `<passage>` headers in `format_context_block()` (`src/llm/prompts.py`) so Gemini never confuses the PDF snapshot date with the year an Act was passed.

### T8.4.3 — Consistent Canonical Disclaimer Enforcement
- Enhance `_strip_trailing_disclaimers()` and `_finalize_answer_text()` in `src/llm/generator.py`:
  - Strip Markdown emphasis wrappers (`*`, `_`, `**`), optional trailing punctuation, and repeated occurrences of both `MANDATORY_DISCLAIMER` and `HINDI_DISCLAIMER_NOTE` anywhere at the end or duplicated mid-text.
  - Guarantee exact canonical closing format:
    - English (`en`): ends with `This is general information, not legal advice` **exactly once**.
    - Hindi (`hi`): ends with `यह केवल सामान्य जानकारी है, कानूनी सलाह नहीं है।` followed by `This is general information, not legal advice` **exactly once**.
- Audit `format_assistant_message()`, `format_safe_error_message()`, refusal paths, and unverified-number warning paths in `app/app.py` to verify zero duplicate or missing disclaimers.

---

## Acceptance Criteria
1. When 5 chunks are retrieved but only 2 sections are cited/relevant in the answer, the `Sources:` footer and `Citations` panel show those 2 relevant sections (with safe top-chunk fallback if the LLM omits section labels).
2. Two retrieved sub-chunks from the same section across pages 3 and 4 render as **one** merged citation (`pp. 3–4`) with zero duplicate bullets and accurate passage-to-section labeling in `Source Passages`.
3. Every citation clearly distinguishes source document snapshot date (`YYYY-MM-DD`, or `"Date not available"`) and does not confuse PDF snapshot dates with `act_year`.
4. Every output path (normal EN/HI answer, follow-up, clarifying question, low-similarity refusal, insufficient-context refusal, prompt-injection refusal, dispute-outcome refusal, unverified-number warning, safe error) contains the exact `MANDATORY_DISCLAIMER` **exactly once** (plus `HINDI_DISCLAIMER_NOTE` once in Hindi mode).
5. Zero LLM-invented metadata; all `CitationInfo` fields still derive strictly from retrieved `RetrievedChunk` objects.

---

## Test Cases

| ID | Scenario | Expected Result |
| :--- | :--- | :--- |
| TC-8.4.1 | 4 chunks retrieved (`Section 6`, `7`, `19`, `20`); answer cites only `Section 6(1)` and `Section 7` | Citations show only `Section 6` and `Section 7`; tangential `Section 19` and `20` excluded. |
| TC-8.4.2 | 3 chunks retrieved; mock answer mentions no explicit section label | Safe fallback retains top-ranked chunk citation (never empty citations on non-refused answer). |
| TC-8.4.3 | Two chunks from `consumer_protection_act_2019` `Section 2` on pages `3` and `4` | Merged into 1 citation displaying `pp. 3–4` (no duplicate bullet). |
| TC-8.4.4 | `consumer_protection_act_2019` with `act_year=2019`, `document_date=2026-09-01` | Citation clearly shows snapshot date `2026-09-01` distinct from Act year `2019`. |
| TC-8.4.5 | Chunk has `document_date=None` | Displays `"Date not available"` cleanly without crashing. |
| TC-8.4.6 | Mock Gemini emits `*This is general information, not legal advice.*` twice | Canonical output strips duplicates/wrappers and appends exact disclaimer **once**. |
| TC-8.4.7 | Hindi mock response embeds `HINDI_DISCLAIMER_NOTE` and English disclaimer mid-body | Both appear **once** cleanly at the end in canonical order. |
| TC-8.4.8 | `source_passages` and `citations` have different counts after merging 2 sub-chunks into 1 citation | `format_passages_markdown()` still labels each verbatim passage with its true section & date (zero mismatched labels). |
| TC-8.4.9 | All refusal paths & `format_safe_error_message()` in EN and HI | Every message includes `MANDATORY_DISCLAIMER` exactly once (and Hindi note once in HI). |

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_llm_generation.py tests/test_app_pipeline.py -v`.
- Inspect sample EN & HI rendered citations and `Source Passages` output to confirm clean readability and exact passage alignment.
