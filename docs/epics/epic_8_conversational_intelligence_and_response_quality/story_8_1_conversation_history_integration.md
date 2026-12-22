# Story 8.1: Conversation History Integration

**Epic:** Epic 8 — Conversational Intelligence & Response Quality  
**Status:** Planned (Pending Review & Approval)  
**Depends On:** Story 5.1, Story 5.2, Story 6.1, Story 6.3  
**Recommended Order:** 1 of 5 (foundation for Stories 8.2, 8.3, and 8.5)

---

## Objective / User Story
As a citizen user asking follow-up questions in the Gradio chat interface, I want recent turns from my active browser session passed cleanly to the backend pipeline—without persistent storage or new frameworks—so follow-up questions can be understood in context while never treating prior chat messages as authoritative legal evidence.

---

## Already Implemented (Do Not Duplicate)
- `app/app.py` already uses Gradio 6 `gr.Chatbot` in messages format (`[{"role": "user" | "assistant", "content": ...}]`) and passes `inputs=[question_box, language_radio, chatbot]` to `handle_query(...)`.
- `app/app.py` already provides `+ New chat` (`handle_clear()`) to reset session state cleanly.
- `app/app.py` already isolates `handle_query()` and `DefaultRAGPipeline` from Gradio layout for offline testing.
- **Concrete gap found:** `handle_query()` (`app/app.py`) copies `history` to append the new turn, but **never passes `history` into `active_pipeline.answer(cleaned_question, language_code)`**. Neither `QueryPipeline`, `DefaultRAGPipeline.answer()`, nor `AnswerGenerator.generate()` currently accepts conversation history.

---

## Scope & Boundaries
- **In Scope:**
  - Defining a tiny, framework-free helper (e.g., `ConversationTurn` or normalized `list[dict[str, str]]` in `src/llm/models.py` or a small `src/llm/history.py` utility — pure Python standard library only) that normalizes Gradio 6 `history` entries safely.
  - Handling Gradio 6 message `content` shapes defensively (plain `str` or structured content part lists/dicts).
  - Stripping UI-only decorations from prior `assistant` messages before passing context downstream (refusal banner headers, appended `Sources:` / `स्रोत / Sources:` footers, unverified-number warning blockquotes, and trailing `MANDATORY_DISCLAIMER` / `HINDI_DISCLAIMER_NOTE` lines) so prompts stay concise and do not echo boilerplate back as context.
  - Dropping invalid roles, blank messages, and prior **refusal/error** turns (optional policy documented clearly — e.g., mark refused turns or exclude error messages so technical failures do not pollute follow-up context).
  - Enforcing a bounded rolling window (`max_turns`, e.g., last **3–4 user/assistant exchanges** = 6–8 messages) plus a per-message / total-character cap to stay well within free-tier token budgets.
  - Extending `QueryPipeline.answer(...)`, `DefaultRAGPipeline.answer(...)`, `handle_query(...)`, and `AnswerGenerator.generate(...)` with an **optional** `history` parameter defaulting to `None` so all existing single-turn callers and tests remain backward compatible.
  - Preserving session-only memory in Gradio browser state (`gr.Chatbot`); `+ New chat` immediately clears the history sent to the backend.
- **Out of Scope:**
  - Persistent chat storage (no MongoDB chat collection, no SQLite, no Redis, no local JSON chat logs, no user accounts).
  - Adding LangChain, LangGraph, or any memory framework.
  - LLM-based summarization of history (simple bounded windowing only — keep it simple for a college project).
  - Contextual query rewriting (Story 8.2) or prompt wording updates (Story 8.3).
  - Changing ingestion, chunking, embeddings, or retrieval architecture.

---

## Affected Components

| File | Type | Role / Change Summary |
| :--- | :--- | :--- |
| `src/llm/models.py` *(or `src/llm/history.py`)* | Python module | Pure-Python history normalization, Gradio 6 content extraction, UI-boilerplate stripping, role filtering, bounded turn/char windowing (`DEFAULT_MAX_HISTORY_TURNS`, `DEFAULT_MAX_HISTORY_CHARS`). |
| `src/llm/generator.py` | Python module *(updated)* | Accepts optional `history=None` on `AnswerGenerator.generate(...)` and forwards sanitized history into prompt building (used in Story 8.3) while leaving single-turn calls unchanged. |
| `src/llm/__init__.py` | Package init *(updated)* | Exports history sanitization helper(s) cleanly. |
| `app/app.py` | Python module *(updated)* | Updates `QueryPipeline` protocol, `DefaultRAGPipeline.answer(...)`, and `handle_query(...)` to sanitize the incoming Gradio `chatbot` history (excluding the pending question) and pass it into the pipeline. |
| `tests/test_app_pipeline.py` | Unit tests *(updated)* | Verifies history forwarding, backward compatibility with single-turn fakes, `+ New chat` reset, and non-persistence. |
| `tests/test_conversation_history.py` | Unit tests *(new)* | Tests normalization, boilerplate stripping, windowing/char caps, Gradio 6 structured content, Hindi messages, and malicious/invalid entries. |

---

## Detailed Tasks

### T8.1.1 — Define Pure-Python History Normalization & Windowing
- Create a small typed helper (e.g., `normalize_conversation_history(history, *, max_turns=4, max_chars=2400) -> list[dict[str, str]]`):
  - Accepts `None`, empty sequence, or Gradio messages list (`{"role": ..., "content": ...}`).
  - Extracts text safely from plain `str` or Gradio 6 multimodal/structured list payloads (ignoring non-text blobs).
  - Keeps only `"user"` and `"assistant"` roles (explicitly drops `"system"`, `"tool"`, unknown roles, and empty/whitespace-only entries).
  - Preserves exact Devanagari Hindi and English characters without altering statutory identifiers (`Section 6`, `Rule 3`, dates).
  - Strips trailing/embedded UI decorations from prior `assistant` messages:
    - `MANDATORY_DISCLAIMER` and `HINDI_DISCLAIMER_NOTE`
    - Appended `Sources:` / `स्रोत / Sources:` blocks
    - Unverified-number warning blockquotes
    - Safe runtime error messages (e.g., database unavailable / API unavailable) so transient failures do not leak into subsequent turns.
  - Truncates cleanly to the most recent `max_turns` pairs (and enforces `max_chars` from newest back to oldest, never returning a broken leading half-turn when trimming).

### T8.1.2 — Wire Optional `history` Through Pipeline & Gradio Handler
- Update `QueryPipeline` protocol and `DefaultRAGPipeline.answer(self, question: str, language: str, *, history: Optional[Sequence[dict[str, str]]] = None)`.
- In `app/app.py` (`handle_query`):
  - Pass the sanitized **prior** history (strictly *before* appending the current user turn) to `active_pipeline.answer(...)`.
  - Keep a safe compatibility fallback only if desired — better: update test fakes in `tests/test_app_pipeline.py` so the protocol contract is clean and explicit.
  - Confirm `handle_clear()` (`+ New chat`) sends `[]` on the next turn.
- Keep **zero** database writes or file writes for chat history anywhere.

### T8.1.3 — Forward Optional `history` into `AnswerGenerator`
- Add optional `history: Optional[Sequence[dict[str, str]]] = None` to `AnswerGenerator.generate(...)`.
- Validate/normalize via the shared helper before passing onward to `prompts.py` (Story 8.3 consumes it).
- Do **not** let history bypass `check_prompt_injection()`, `check_dispute_outcome_query()`, or `retrieval_response.is_refused` short-circuiting.

---

## Acceptance Criteria
1. Recent turns from Gradio's built-in `gr.Chatbot` state are sanitized and forwarded from `handle_query()` → `DefaultRAGPipeline.answer()` → `AnswerGenerator.generate()` with **zero** persistent storage or new dependencies.
2. Prior `assistant` disclaimers, `Sources:` footers, warning blockquotes, and runtime error notices are stripped before entering backend context.
3. History is strictly bounded (`max_turns` and `max_chars`), accepts only `"user"`/`"assistant"` roles, handles Gradio 6 content shapes safely, and clears completely when clicking `+ New chat`.
4. All existing single-turn callers (`history=None`) and pre-LLM refusal short-circuits continue working identically.
5. Offline unit tests confirm zero MongoDB/disk chat persistence and full backward compatibility.

---

## Test Cases

| ID | Scenario | Expected Result |
| :--- | :--- | :--- |
| TC-8.1.1 | First turn (`history=None` or `[]`) | Sanitizer returns `[]`; pipeline works identically to single-turn mode. |
| TC-8.1.2 | Multi-turn EN session (6 exchanges, `max_turns=4`) | Only the most recent 4 exchanges (8 messages) are forwarded in chronological order. |
| TC-8.1.3 | Multi-turn HI session with Devanagari text & English `Section 6` | Devanagari prose and English statutory labels are preserved intact without corruption. |
| TC-8.1.4 | Assistant turn contains `Sources:` block, warning quote, and disclaimer | All boilerplate decorations are stripped; substantive procedural text remains. |
| TC-8.1.5 | History contains `role="system"` or invalid/blank message | Rejected/dropped silently; only valid `"user"` / `"assistant"` turns survive. |
| TC-8.1.6 | History contains a prior safe DB/API error message | Error turn is excluded so it does not confuse follow-up turns. |
| TC-8.1.7 | Gradio 6 passes `content` as `[{"type": "text", "text": "..."}]` | Text is extracted cleanly without `TypeError` or `AttributeError`. |
| TC-8.1.8 | Oversized prior message exceeding `max_chars` | Window trims oldest turns/excess characters safely within the configured budget. |
| TC-8.1.9 | Click `+ New chat` (`handle_clear`) and send a new question | `history` passed to pipeline is `[]` (no leftover context from previous topic). |
| TC-8.1.10 | Current message triggers prompt-injection or dispute-outcome guardrail | Pre-LLM refusal triggers immediately with `0` retrieval/Gemini calls regardless of history. |

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_conversation_history.py tests/test_app_pipeline.py -v`.
- Inspect `git diff` to confirm zero new dependencies, zero DB collections, and zero chat-file writes.
