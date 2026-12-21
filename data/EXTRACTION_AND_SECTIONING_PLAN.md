# Raw Documents Inspection & Step-by-Step Extraction Guide

> **Status:** Raw PDFs inspected read-only from `C:\Users\ASUS\Downloads\`.  
> **Not yet copied into `data/raw/` and not yet ingested into MongoDB Atlas.**  
> This document records what both official PDFs contain in raw form and the exact step-by-step pipeline for extracting, cleaning, sectioning, validating, and storing them directly into MongoDB Atlas (no `data/processed/*.json` files on disk).

---

## 1. Raw Source Overview

| Property | Right to Information Act, 2005 | Consumer Protection Act, 2019 |
| :--- | :--- | :--- |
| **Inspected File** | `RTI Act 2005.pdf` | `Consumer Protection Act 2019.pdf` |
| **Target Path (Story 2.1)** | `data/raw/rti/rti_act_2005.pdf` | `data/raw/consumer/consumer_protection_act_2019.pdf` |
| **File Size** | 447,103 bytes (~437 KB) | 627,796 bytes (~613 KB) |
| **Page Count** | 25 pages | 42 pages |
| **Extracted Character Count** | 71,050 chars (avg 2,842 / page) | 139,094 chars (avg 3,311 / page) |
| **Encrypted?** | No | No |
| **Selectable Text (No OCR Needed)?** | Yes (0 empty pages) | Yes (0 empty pages) |
| **Act Number** | Act No. 22 of 2005 | Act No. 35 of 2019 |
| **Enactment Date (on Act header)** | 15th June, 2005 | 9th August, 2019 |
| **Consolidated As On (`document_date`)** | `18th November, 2025` (`2025-11-18`) | `1st September, 2026` (`2026-09-01`) |
| **Source Portal / Watermark** | India Code (`IndiaCode` on 25/25 pages) | India Code (`IndiaCode` on 42/42 pages) |
| **PDF Creator** | Microsoft Word 2021 (`LEG DEPTT`) | Microsoft Word 2021 (`Lenovo`) |
| **Language** | English (`en`) | English (`en`) |
| **Em-dash (`—`, `\u2014`) Count** | 65 | 187 |
| **Alphanumeric Sections (`2A`, `18A`, etc.)** | 0 | 0 |
| **Currency Symbols (`Rs.` / `₹`)** | 0 (written in words) | 0 (written in words) |

> **Data Gap Note:** Neither Act PDF contains `"Rs."` or `"₹"` — amounts are written in words (e.g., `"two hundred and fifty rupees"`, `"twenty-five thousand rupees"`, `"lakh"`, `"crore"`). The standard **₹10 RTI application fee** comes from the **RTI Rules, 2012**, not the 2005 Act itself. Add the RTI Rules PDF/guidance as a separate source later if you want the chatbot to cite the ₹10 fee directly.

---

## 2. Raw Contents — Page-by-Page Structure

### A. Right to Information Act, 2005 (`RTI Act 2005.pdf`, 25 pages)

- **Page 1 — Cover Page** (`129 chars`): Title, `(ACT NO. 22 OF 2005)`, `[As on the 18th November, 2025]`, `IndiaCode`.
- **Page 2 — List of Amending Acts & Abbreviations:**
  - *List of Amending Acts:*
    1. The Right to Information (Amendment) Act, 2019 (24 of 2019)
    2. The Jammu and Kashmir Reorganisation Act, 2019 (34 of 2019)
    3. The Digital Personal Data Protection Act, 2023 (22 of 2023)
  - *Abbreviations legend:* `Cl., cls.`, `Ins.`, `Notifn.`, `S., ss.`, `Sch.`, `Subs.`, `w.e.f.`
- **Pages 3–4 — Arrangement of Sections (Table of Contents):** Lists chapters, section titles, and schedules (`FIRST SCHEDULE`, etc.). **Not statutory body text.**
- **Pages 5–22 — Preamble & Enacted Body (`Sections 1–31`):**
  - Enacting formula on **p. 5**: `BE it enacted by Parliament in the Fifty-sixth Year of the Republic of India as follows:—`
  - **6 Chapters:**
    - `p. 5` — `CHAPTER I`: PRELIMINARY (Sections 1–2; Section 2 Definitions ≈ 4,421 chars / ~1,105 tokens)
    - `p. 7` — `CHAPTER II`: RIGHT TO INFORMATION AND OBLIGATIONS OF PUBLIC AUTHORITIES (Sections 3–11)
    - `p. 12` — `CHAPTER III`: THE CENTRAL INFORMATION COMMISSION (Sections 12–14)
    - `p. 14` — `CHAPTER IV`: THE STATE INFORMATION COMMISSION (Sections 15–17)
    - `p. 16` — `CHAPTER V`: POWERS AND FUNCTIONS OF THE INFORMATION COMMISSIONS, APPEAL AND PENALTIES (Sections 18–20)
    - `p. 19` — `CHAPTER VI`: MISCELLANEOUS (Sections 21–31)
  - Contains **18 footnote-like lines** across the body/schedules (e.g., p. 5 J&K omission, p. 11 DPDP Act 2023 substitution of s. 8(1)(j) w.e.f. `13-11-2025`, pp. 13/15/16/21 2019 amendments, p. 24 schedule notifications).
  - Contains inline amendment markers: **2** `N***` omissions and **19** `N[...]` substitutions/insertions.
  - Statutory timeline/amount pattern counts observed in body:
    - `30 days / thirty days`: 7 matches
    - `48 hours / forty-eight hours`: 1 match
    - `45 days / forty-five days`: 3 matches
    - `90 days / ninety days`: 2 matches
    - `two hundred and fifty rupees`: 1 match
    - `twenty-five thousand rupees`: 1 match
- **Page 23 — `THE FIRST SCHEDULE`** (`[See sections 13 (3) and 16(3)]`): Form of oath or affirmation for Information Commissioners.
- **Page 24 — `THE SECOND SCHEDULE`** (`(See section 24)`): Numbered list (`1.`–`27.`) of intelligence and security organisations exempt from the Act, followed by **11** notification footnotes (`1.`–`11.`).
- **Page 25 — `STATEMENT OF OBJECTS AND REASONS`:** Bill background signed by `SURESH PACHOURI`, New Delhi, `The 18th December, 2004`.

### B. Consumer Protection Act, 2019 (`Consumer Protection Act 2019.pdf`, 42 pages)

- **Page 1 — Cover Page** (`127 chars`): Title, `(ACT NO. 35 OF 2019)`, `[As on the 1st September, 2026]`, `IndiaCode`.
- **Page 2 — List of Amending Acts & Abbreviations:**
  - *List of Amending Acts:*
    1. The Turbinal Reforms Act, 2021 (33 of 2021) *(exact spelling in raw PDF — typo for "Tribunals")*
    2. The Tribunals Reforms Act, 2026 (17 of 2026)
  - *Abbreviations legend:* `Cl., cls.`, `Ins.`, `Notifn.`, `S., ss.`, `Sch.`, `Subs.`, `w.e.f.`
- **Pages 3–5 — Arrangement of Sections (Table of Contents):** Lists chapters and section titles. **Not statutory body text.**
- **Pages 6–41 — Preamble & Enacted Body (`Sections 1–107`):**
  - Enacting formula on **p. 6**: `BE it enacted by Parliament in the Seventieth Year of the Republic of India as follows:—`
  - **8 Chapters:**
    - `p. 6` — `CHAPTER I`: PRELIMINARY (Sections 1–2; **Section 2 Definitions spans pp. 6–14 ≈ 25,856 chars / ~6,464 tokens**)
    - `p. 14` — `CHAPTER II`: CONSUMER PROTECTION COUNCILS (Sections 3–9)
    - `p. 15` — `CHAPTER III`: CENTRAL CONSUMER PROTECTION AUTHORITY (Sections 10–27)
    - `p. 19` — `CHAPTER IV`: CONSUMER DISPUTER REDRESSAL COMMISSION *(exact spelling in raw PDF)* (Sections 28–73)
    - `p. 32` — `CHAPTER V`: MEDIATION (Sections 74–81)
    - `p. 33` — `CHAPTER VI`: PRODUCT LIABILITY (Sections 82–87)
    - `p. 35` — `CHAPTER VII`: OFFENCES AND PENALTIES (Sections 88–93)
    - `p. 36` — `CHAPTER VIII`: MISCELLANEOUS (Sections 94–107)
  - **No Schedules** present in this PDF.
  - Contains **3 footnote-like lines** (`p. 6`: `1. 20th July, 2020.—S. 2 ...`; `p. 28`: `1. Ins. by Act 33 of 2021...`, `2. Subs. by Act 17 of 2026...`).
  - Contains **2** inline `N[...]` amendment markers (0 `N***` markers).
  - Statutory timeline/amount pattern counts observed in body:
    - `30 days / thirty days`: 16 matches
    - `45 days / forty-five days`: 3 matches
    - `90 days / ninety days`: 1 match
    - `twenty-five thousand rupees`: 1 match
    - `lakh / lakhs / crore / crores`: 20 matches
- **Page 42 — `STATEMENT OF OBJECTS AND REASONS`:** Numbered bill-introduction paragraphs (`1.`–`7.`), signed by `RAM VILAS PASWAN`, New Delhi, `The 2nd July, 2019`.

### C. Raw Recurring Artifacts Found on Every Page

| Artifact | RTI Act 2005 | Consumer Protection Act 2019 | Action During Extraction |
| :--- | :--- | :--- | :--- |
| Standalone page number as line 1 | **25 / 25 pages** | **42 / 42 pages** | Strip (after capturing `1`-based `page_number`) |
| `IndiaCode` watermark as last line | **25 / 25 pages** | **42 / 42 pages** | Strip |
| Repeated Act title header | 2 pages | 2 pages | Strip |
| Broken line wraps across sentences | Present throughout | Present throughout | Rejoin cleanly while preserving paragraph breaks (`\n\n`) and subsection markers (`(1)`, `(a)`, `(i)`) |

---

## 3. Step-by-Step Extraction & Sectioning Pipeline

This pipeline implements Epic 2 (`src/ingestion/`) **entirely in memory** — no intermediate JSON files are written to `data/processed/`.

### Step 1 — Place Raw Files & Create Provenance Manifest (`Story 2.1`)
1. Copy raw PDFs into:
   - `data/raw/rti/rti_act_2005.pdf`
   - `data/raw/consumer/consumer_protection_act_2019.pdf`
2. Record provenance metadata in `data/raw/sources_manifest.json` (`document_id`, `category`, `title`, `document_type="act"`, `act_year`, `source_url`, `source_name`, `download_date`, `document_date`, `reuse_permission`, `language="en"`, `source_format="pdf"`, `local_path`).
3. Validate with `src/ingestion/manifest.py`:
   - Enforce unique `document_id`s, valid enums, no path traversal, and file existence on disk.
   - Convert each entry into a validated `LegalDocument` dataclass.

### Step 2 — Page-by-Page PDF Text Extraction (`src/ingestion/pdf_extractor.py`)
1. Read each PDF with `pypdf.PdfReader`.
2. Emit `PageText(page_number, text)` using `1`-based page numbers.
3. Fail loudly if any PDF yields zero extractable text (OCR guard).
4. Strip recurring PDF noise **only**:
   - Line 1 if it matches the standalone page number.
   - Trailing `IndiaCode` watermark.
   - Repeated Act title header lines.
5. Normalize whitespace and repair hard line wraps / hyphenated breaks while **strictly preserving**:
   - Subsection/clause markers: `(1)`, `(2)`, `(a)`, `(i)`
   - All legal deadlines, penalties, and thresholds (`30 days`, `48 hours`, `45 days`, `90 days`, `two hundred and fifty rupees`, `twenty-five thousand rupees`, `lakh`, `crore`)
   - Bracketed statutory text inside `[...]`

### Step 3 — Slice the Exact Statutory Boundaries (`src/ingestion/section_parser.py`)
1. **Skip Front Matter & TOC:** Discard everything before `"BE it enacted by Parliament"` (skips Cover, List of Amending Acts, Abbreviations, and Arrangement of Sections on RTI pp. 1–4 and CPA pp. 1–5).
2. **Stop Before End Matter:** Split off `STATEMENT OF OBJECTS AND REASONS` (RTI p. 25, CPA p. 42) so its numbered paragraphs (`1.`–`7.`) are never parsed as enacted sections.
3. **Separate Schedules (RTI only):** Stop numbered statutory section parsing at `THE FIRST SCHEDULE` (p. 23). Parse `THE FIRST SCHEDULE` and `THE SECOND SCHEDULE` as distinct `LegalSection` records (`section_number="First Schedule"`, `"Second Schedule"`) instead of merging them into Section 31 or turning list items `1.`–`27.` into bogus sections.

### Step 4 — Detect Statutory Sections Safely (Preventing False Splits & Leakage)
1. **Stitch multi-line section headings** up to 2–3 lines before matching `N. Title.—`. Specifically required for **8 CPA sections** whose titles wrap across two lines:
   - `p. 15` — **Section 13:** *Appointment of officers, experts, professionals and other employees of Central / Authority.—*
   - `p. 18` — **Section 21:** *Power of Central Authority to issue directions and penalties against false or misleading / advertisements.—*
   - `p. 20` — **Section 30:** *Salaries, allowances and other terms and conditions of service of President and members of / District Commission.—*
   - `p. 25` — **Section 44:** *Salaries, allowances and other terms and conditions of service of President and members of / State Commission.—*
   - `p. 31` — **Section 71:** *Enforcement of orders of District Commission, State Commission and National / Commission.—*
   - `p. 35` — **Section 90:** *Punishment for manufacturing for sale or storing, selling or distributing or importing / products containing adulterant.—*
   - `p. 35` — **Section 91:** *Punishment for manufacturing for sale or for storing or selling or distributing or importing / spurious goods.—*
   - `p. 36` — **Section 95:** *Presidents, members, Chief Commissioner, Commissioner and certain officers to be public / servants.—*
2. **Filter out footnotes mimicking section headings:** Exclude bottom-of-page amendment/commencement footnotes (e.g., CPA p. 6 `1. 20th July, 2020.—S. 2 ...`, RTI `1. Subs. by Act ...`, `1. Ins. by ...`, `2. Serial Number ...`) using both footnote-pattern matching and strict monotonic section-number progression (`1 -> 2 -> ... -> N`).
3. **Cross-reference guard:** Never split on inline prose mentions such as `"under section 6"` or `"under sub-section (1) of section 19"`.
4. **Preserve inline amended text:** Remove stray superscript footnote markers (`1***`, leading digit before `[` like `3[Frontier]` -> `[Frontier]` or `Frontier`) while **never** discarding the substituted statutory text inside `[...]`.
5. **Construct validated `LegalSection` objects:**
   - `section_id`: deterministic (`rti_act_2005__sec_6`, `consumer_protection_act_2019__sec_34`, `rti_act_2005__first_schedule`, etc.)
   - `document_id`: parent `LegalDocument.document_id`
   - `section_number`: `"Section 1"` .. `"Section 31"` (RTI), `"Section 1"` .. `"Section 107"` (CPA), plus `"First Schedule"` / `"Second Schedule"` (RTI)
   - `section_title`: extracted marginal heading text
   - `content`: clean full section text (no headers/footers/next-section text)
   - `page_number`: `1`-based starting page number
   - `language`: `"en"`

### Step 5 — Post-Parse Integrity Assertions
Before any database write, verify automatically:
- **Exact section counts:**
  - `rti_act_2005`: **31** numbered sections (`1..31`) + **2** schedules = **33** `LegalSection` records.
  - `consumer_protection_act_2019`: **107** numbered sections (`1..107`) = **107** `LegalSection` records.
- Zero missing section numbers (`1..31` / `1..107`).
- Zero duplicate `section_id`s within any document.
- Zero empty `content` fields; every record passes `LegalSection(...)` validation.
- No leftover `IndiaCode` watermark lines or Statement of Objects paragraphs inside any section.

### Step 6 — In-Memory Orchestration & Direct-to-Atlas Ingestion (`Story 2.2` + `Story 2.3`)
1. `src/ingestion/extractor.py` returns `ExtractedDocument(document, sections, page_count, category, source_format)` in memory.
2. Preview first with: `.\.venv\Scripts\python.exe -m src.ingestion.ingest --dry-run`
3. Upsert idempotently into MongoDB Atlas (`legal_documents`, `legal_sections`) using `ReplaceOne(..., upsert=True)` + orphan cleanup on `section_id`:
   - Unique index on `legal_documents.document_id`
   - Unique index on `legal_sections.section_id`
   - Non-unique index on `legal_sections.document_id`
4. Run ingestion twice to confirm zero duplicates.
5. Audit live Atlas records inside `notebooks/01_document_exploration.ipynb` (section lengths, continuity, spot-checks on RTI Sections `6`, `7`, `19` and CPA Sections `2`, `34`, `35`, `41`).

### Step 7 — Downstream Chunking Note (Epic 3)
- `document_chunks` in MongoDB Atlas will store **only** `section_based` chunks (never mixing two distinct statutory sections).
- **Oversized section handling:** CPA **Section 2 (Definitions)** is **~25,856 chars (~6,464 tokens)** spanning pages 6–14. It stays as **one** `LegalSection` in `legal_sections`, then in Epic 3 gets sub-split **within the same `section_id`** (`consumer_protection_act_2019__sec_2`) on definition clause boundaries `(1)`, `(2)`, … so embeddings remain focused and accurate without cross-section mixing.

---

## 4. Edge-Case Protection Checklist

| # | Edge Case Found in Raw PDF | Risk If Ignored | Mitigation Enforced |
| :--- | :--- | :--- | :--- |
| 1 | 8 multi-line CPA titles (`13, 21, 30, 44, 71, 90, 91, 95`) | Silently merges those 8 sections into the previous section | Multi-line heading stitching + `1..107` continuity assertion |
| 2 | Footnotes matching `N. Title.—` (e.g., CPA p. 6 `1. 20th July, 2020.—`) | Duplicate `Section 1` or corrupted section split | Footnote filtering + monotonic section sequence check |
| 3 | RTI Second Schedule items `1.`–`27.` | Creates bogus `Section 1`–`Section 27` duplicates | Stop statutory parsing at `THE FIRST SCHEDULE`; emit schedules separately |
| 4 | `STATEMENT OF OBJECTS AND REASONS` (`1.`–`7.`) | Bill commentary leaks into enacted law & citations | Stop extraction before `STATEMENT OF OBJECTS AND REASONS` |
| 5 | Inline amendment markers (`1***`, `1[...]`, `3[Frontier]`) | Drops current amended statutory text (e.g., DPDP Act 2023) | Strip only footnote marker digits, always preserve `[...]` text |
| 6 | CPA Section 2 ≈ 6,464 tokens | Dilutes vector similarity / hits token limits | Sub-split in Epic 3 strictly within `section_id = ...__sec_2` |
