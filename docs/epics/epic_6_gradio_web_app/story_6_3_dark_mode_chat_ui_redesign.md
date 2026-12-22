# Story 6.3: Dark-Mode Chatbot UI Redesign (Gemini / Antigravity Style)

**Epic:** Epic 6 — Gradio Web Application & Multilingual UX  
**Status:** Completed (30/30 Epic 6 tests passing; HTTP 200 dark theme & font probe verified)

---

## User Story
As a citizen user, I want a refined, dark-mode, full-viewport chatbot interface with crisp English and Devanagari typography and a clear conversation-first layout so asking legal questions and inspecting cited statutory passages feels calm, modern, and effortless instead of cluttered.

---

## Scope & Boundaries
- **In Scope:**
  - Defining a custom dark-mode Gradio 6 theme (`build_dark_theme()`) inspired by Gemini / Antigravity: deep charcoal canvas (`#0f1115`), elevated sidebar/composer surfaces (`#14171d` / `#1d222b`), hairline borders (`rgba(255, 255, 255, 0.08)`), soft blue accent (`#8ab4f8`), and subtle dark-amber warnings (replacing the high-glare light yellow banner).
  - Configuring cohesive multilingual typography via Google Fonts with graceful offline system fallbacks: **`Inter`** (UI & body), **`Noto Sans Devanagari`** (crisp Hindi rendering), and **`JetBrains Mono`** (statutory section badges, dates, page numbers, and draft preview).
  - Re-architecting `app/app.py` into a proper full-viewport chatbot layout:
    - **Collapsible left `gr.Sidebar`:** Brand wordmark, `+ New Chat` action, **English / Hindi** language toggle, compact list of the 5 indexed official Acts/Rules (with dates), and quiet privacy note.
    - **Main chat stage:** Full-height borderless conversation stream (`gr.Chatbot` with native empty-state welcome screen and clickable `examples` starter chips that disappear once chat begins), sleek **floating bottom pill composer** (`gr.Textbox` with inline `submit_btn`), and a subtle always-visible bilingual legal disclaimer caption directly beneath the composer.
    - **Right verification rail:** Clean hairline-separated panel with compact status indicator and **`Citations`** / **`Source Passages`** tabs (keeping exact `"Section N"`, `document_date`, page numbers, and verbatim English passages one glance away).
  - Styling the **`Generate RTI Draft`** tab in the same dark-mode, 2-column grid (grouped form inputs on the left, sticky monospace preview & `.txt` download on the right).
  - Forcing dark mode cleanly via Gradio 6's `head` hook so the app launches dark regardless of OS theme preference.
  - Preserving every existing backend contract, pre-LLM guardrail, `section_based`-only constraint, safe error handling, and unit test export (`handle_query`, `handle_clear`, `handle_generate_rti_draft`, `build_app`, etc.).
- **Out of Scope:** Changing retrieval/LLM logic, exposing `fixed_500_100` toggles, adding user accounts/history persistence, or deploying to external hosting.

---

## Files Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `app/app.py` | Python module + UI | Adds `build_dark_theme()`, dark-mode CSS/typography, collapsible left `gr.Sidebar`, full-height chat stage with embedded starter chips and pill composer, tabbed right verification rail, and cohesive dark RTI Draft tab. |
| `tests/test_app_pipeline.py` | Unit tests | Verifies the redesigned Gradio 6 `Blocks` builds cleanly (theme helper, sidebar/tabs, zero chunking toggle, preserved handler contracts). |
| `docs/epics/epic_6_gradio_web_app/story_6_3_dark_mode_chat_ui_redesign.md` | Story spec | Documents Story 6.3 design tokens, layout changes, and verification steps. |
| `docs/epics/epics_and_stories.md` | Roadmap *(updated)* | Adds Story 6.3 under Epic 6. |

---

## Detailed Tasks

### T6.3.1 — Custom Dark Theme & Multilingual Typography
- Implement `build_dark_theme() -> gr.themes.Base` using `gr.themes.GoogleFont` (`Inter`, `Noto Sans Devanagari`, `JetBrains Mono`) and deep charcoal/slate color tokens with high-contrast text (`#e8eaed` primary, `#9aa0a6` secondary, `#8ab4f8` accent).
- Add `_FORCE_DARK_HEAD` JS snippet passed to `demo.launch(..., head=...)` so Gradio renders in dark mode consistently on first paint.

### T6.3.2 — Proper Chatbot Layout (`gr.Sidebar` + Chat Stage + Verification Rail)
- Move branding, `+ New Chat`, **English / Hindi** toggle, indexed corpus overview, and privacy notice into a collapsible left `gr.Sidebar`.
- Remove the oversized stacked header block, bright yellow disclaimer box, and bottom `gr.Examples` spreadsheet table.
- Use `gr.Chatbot` with `placeholder` welcome message and built-in `examples` starter prompts (`example_select` handler forwarding clicked prompts into `_on_submit`).
- Use a single rounded composer bar (`gr.Textbox(submit_btn=True, lines=1, max_lines=5, container=False)`) with a subtle bilingual disclaimer line directly underneath (`"This is general information, not legal advice."`).
- Organize the right verification panel into a clean status line + `Citations` / `Source Passages` tabs with monospace section/date tags and styled blockquote passages.

### T6.3.3 — Matching Dark RTI Draft Tab
- Restyle the `Generate RTI Draft` tab with subtle dark surfaces, clean grouped form rows (`Applicant`, `Public Authority & PIO`, `Request & Fee Status`), monospace preview textbox, and muted dark-amber info callout.

### T6.3.4 — Verification & Smoke Checks
- Ensure all offline unit tests in `tests/test_app_pipeline.py` and `tests/test_rti_draft.py` pass (with no chunking toggles exposed and full guardrail coverage preserved).
- Start the app briefly, probe HTTP 200 (checking dark theme & font assets), and verify clean shutdown.

---

## Acceptance Criteria
1. App opens consistently in **dark mode** (Gemini / Antigravity charcoal palette with soft blue accent and muted amber warnings) — no blinding light backgrounds or yellow banner.
2. Typography uses **`Inter` + `Noto Sans Devanagari` + `JetBrains Mono`** with clean readable hierarchy for both English and Hindi.
3. Layout reads as a **proper modern chatbot**: collapsible left sidebar, full-height centered chat stream with starter chips inside the empty state, single rounded bottom composer with inline Send, subtle disclaimer below composer, and clean right-side Citations / Source Passages rail.
4. `Generate RTI Draft` tab shares the same dark aesthetic and clean 2-column organization.
5. Zero regressions in retrieval, guardrails, citations, verbatim English passages, mandatory disclaimer, or offline unit tests.
