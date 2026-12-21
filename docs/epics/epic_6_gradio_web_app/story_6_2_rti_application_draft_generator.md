# Story 6.2: Stretch Goal — Draft RTI Application Template Generator

**Epic:** Epic 6 — Gradio Web Application & Multilingual UX  
**Status:** Planned (Pending Review — Stretch Goal)

---

## User Story
As a citizen user, I want to fill in a guided form with my RTI request details and receive a structured, copyable/downloadable RTI application draft clearly stamped as a **draft to verify before submission** so I can prepare an application without worrying about formatting errors or hallucinated rules.

---

## Scope & Boundaries
- **In Scope:**
  - Building a pure-Python deterministic RTI draft template generator (`app/rti_draft.py`) — zero LLM calls required for drafting, eliminating hallucinated fees, deadlines, or legal clauses.
  - Adding a second tab (**"Generate RTI Draft"**) inside `app/app.py` collecting structured inputs: applicant details, public authority / PIO address, specific information sought, time period covered, fee/BPL status, and output format/language preference (`English` or `Hindi` template).
  - Clearly watermarking every generated draft at **both top and bottom** as a **draft to check before submission**, referencing `"Section 6(1) of the Right to Information Act, 2005"`, reminding users to verify applicable Central/State RTI Rules fees (since the raw RTI Act 2005 PDF does not state the `₹10` fee), and ending with `"This is general information, not legal advice"`.
  - Supporting copy-to-clipboard and downloadable `.txt` export via Gradio.
  - Unit tests (`tests/test_rti_draft.py`) validating required fields, BPL vs. fee-paying wording, watermarks, disclaimer presence, and zero fabricated statutory amounts.
- **Out of Scope:** Submitting applications electronically to government portals, storing user PII in MongoDB Atlas or disk logs (drafts live strictly in-memory / browser session only), or formal legal review/certification.

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `app/rti_draft.py` | Python module | Validates structured RTI form inputs (`RTIDraftInput` dataclass) and renders a deterministic, cleanly formatted English or Hindi RTI application draft (`generate_rti_draft(...)`) with mandatory draft watermarks and disclaimer. |
| `app/app.py` | Python module *(updated)* | Adds a `"Generate RTI Draft"` tab alongside the main chat tab using `gr.Tabs`, including form inputs, validation messages, formatted preview box, and optional `.txt` download button. |
| `tests/test_rti_draft.py` | Unit tests | Tests valid English & Hindi draft rendering, BPL exemption wording vs. standard fee-placeholder wording, missing required-field validation, top/bottom draft watermark checks, and mandatory disclaimer enforcement. |

---

## Prerequisites
- Story 6.1 completed (`app/app.py` running cleanly with `gr.Blocks`).
- Exact wording of **Section 6** of the Right to Information Act, 2005 verified against the ingested document in MongoDB Atlas (`legal_sections`).

---

## Detailed Tasks

### T6.2.1 — Add Guided RTI Draft Form Tab in `app/app.py`
Add a `"Generate RTI Draft"` tab using `gr.Tabs` collecting:
- **Template Language:** `English` / `Hindi`
- **Applicant Name** *(required — placeholder example clearly fictional, e.g., `"Aarav Sharma"`, with privacy note)*
- **Applicant Postal Address & Contact (Email/Phone)** *(required postal address; phone/email optional)*
- **Public Authority Name & PIO Designation / Office Address** *(required)*
- **Subject / Brief Description** *(optional short title)*
- **Specific Information / Records Sought** *(required multiline field; encourage concise, numbered questions)*
- **Period Covered** *(optional, e.g., `"01 Jan 2025 – 31 Dec 2025"`)*
- **Fee / BPL Status:** Radio selection:
  - `"Fee-paying applicant (verify applicable Central/State RTI Rules fee)"`
  - `"Below Poverty Line (BPL) — exemption claimed (attach supporting certificate)"`
- **Payment Reference / Mode (optional, shown only when fee-paying):** e.g., Indian Postal Order / Demand Draft / Online RTI Portal receipt placeholder `[INSERT PAYMENT DETAILS]` (never auto-hardcoding an unverified fee figure as fact inside the statutory text).
- **Preferred Format of Information:** e.g., inspected records, certified photocopies, or electronic copy (where available).
- **Zero-Persistence Privacy Rule:** Do **not** save form inputs or generated drafts to MongoDB Atlas or server-side repository folders.

### T6.2.2 — Implement Deterministic Draft Formatter (`app/rti_draft.py`)
- Implement `RTIDraftInput` dataclass and `generate_rti_draft(details: RTIDraftInput) -> str`:
  - Rejects blank required fields with clear, field-specific `ValueError` messages.
  - Emits a structured, ready-to-edit letter addressed to the **Central/State Public Information Officer (CPIO/SPIO)** citing **`Section 6(1) of the Right to Information Act, 2005`** (and optionally noting BPL fee-exemption verification placeholder under the applicable Act/Rules without fabricating numbers).
  - Stamps **top AND bottom** explicitly with:
    `[DRAFT TEMPLATE — Check all authority details, applicable Central/State RTI Rules fees, enclosures, and facts before submission]`
  - Includes a checklist footer reminding the applicant to:
    1. Confirm the exact PIO address and whether the authority is Central or State.
    2. Confirm the current applicable application fee & accepted payment mode (e.g., under RTI Rules, 2012 or relevant State RTI Rules).
    3. Keep a copy and proof of submission/dispatch date (for tracking statutory reply timelines).
  - Always ends with: **`"This is general information, not legal advice."`**
  - Supports clean **English (`en`)** and **Hindi (`hi`)** templates (preserving `"Section 6(1)"` and `"Right to Information Act, 2005"` clearly for reference).
- Wire **Generate Draft** button + downloadable temporary `.txt` file output in `app/app.py`.

### T6.2.3 — Unit Tests (`tests/test_rti_draft.py`)
- Test English & Hindi drafts include applicant/PIO placeholders, information sought, `"Section 6(1)"`, top & bottom draft watermarks, and closing disclaimer.
- Test BPL vs. fee-paying variants produce distinct, accurate fee/enclosure sections (and do not assert unverified hard-coded fee numbers as statutory Act quotes).
- Test missing required fields raise clear `ValueError` messages.
- Test no files are written into repo folders (`data/`, `app/`) during generation.

---

## Acceptance Criteria
1. `"Generate RTI Draft"` tab is accessible inside `app/app.py` without breaking the main chat tab.
2. Users can generate structured **English** or **Hindi** RTI application drafts deterministically (zero LLM hallucination risk, zero PII stored in MongoDB).
3. Every generated draft is prominently watermarked top and bottom as a **draft to check before submission** and ends with `"This is general information, not legal advice"`.
4. All unit tests in `tests/test_rti_draft.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_rti_draft.py`.
- Open the `"Generate RTI Draft"` tab in `app/app.py` and test both a fee-paying English draft and a BPL Hindi draft (using fictional placeholder details), verifying layout, watermarks, disclaimer, and `.txt` export.
