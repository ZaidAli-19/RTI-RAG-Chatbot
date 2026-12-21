# Story 2.2: PDF & Webpage Text Extraction & Section Parsing

**Epic:** Epic 2 — Document Collection & Ingestion Pipeline  
**Status:** Planned (Pending Review)

---

## User Story
As a data engineer, I want clean, deterministic in-memory extraction of text, page numbers, and statutory sections from PDFs and public government guidance webpages into validated `LegalDocument` and `LegalSection` objects so they can be pushed directly to MongoDB Atlas without cluttering the local repository with processed files.

---

## Scope & Boundaries
- **In Scope:**
  - `src/ingestion/pdf_extractor.py` using `pypdf` for page-by-page PDF extraction with header/footer/whitespace cleanup.
  - `src/ingestion/web_extractor.py` using `requests` and `beautifulsoup4` for public government guidance pages (supporting both local HTML snapshots in `data/raw/` and polite HTTP fetches).
  - `src/ingestion/section_parser.py` to detect statutory section boundaries (`Section 1`, `Section 6`, `19A`, etc.) and construct validated `LegalSection` objects without merging distinct sections or confusing table-of-contents lines with real statutory sections.
  - `src/ingestion/extractor.py` as an in-memory extraction orchestrator (`extract_source(entry) -> ExtractedDocument`) returning validated `LegalDocument`, `list[LegalSection]`, and extraction summary stats directly in memory.
  - Comprehensive unit tests using synthetic fixtures (`tests/test_ingestion_extraction.py`) with zero live network calls.
- **Out of Scope:** Writing `data/processed/*.json` files to disk (skipped — structured records go straight to MongoDB Atlas in Story 2.3), chunking into `DocumentChunk` records (Epic 3), calling Voyage AI embeddings (Epic 3), or writing to MongoDB Atlas (Story 2.3).

---

## Files Created & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/ingestion/pdf_extractor.py` | Python module | Uses `pypdf` to extract `1`-based per-page text from statutory PDFs, stripping recurring running headers/footers and page-number noise while preserving legal numbers (`30 days`, `48 hours`, `Rs. 10`) and subsection markers. |
| `src/ingestion/web_extractor.py` | Python module | Uses `requests` + `beautifulsoup4` to extract clean structured text and heading blocks from approved public government guidance HTML (either saved locally in `data/raw/` or fetched via HTTP), stripping navigation/scripts/boilerplate. |
| `src/ingestion/section_parser.py` | Python module | Splits extracted Act or guidance text into validated `LegalSection` instances with deterministic `section_id`s, `"Section N"` numbering, `section_title`, and starting `page_number`—ignoring Arrangement of Sections (TOC) and inline cross-references. |
| `src/ingestion/extractor.py` | Python module | Coordinates `manifest` + `pdf_extractor` / `web_extractor` + `section_parser` in memory, returning `(LegalDocument, list[LegalSection], ExtractionStats)` ready for Story 2.3's MongoDB Atlas loader. |
| `tests/test_ingestion_extraction.py` | Unit tests | Tests PDF page cleaning, HTML extraction, TOC skipping, cross-reference safety, alphanumeric sections (`2A`, `18A`), and `LegalSection` validation using synthetic fixtures. |

---

## Prerequisites
- Story 2.1 completed (`data/raw/sources_manifest.json`, raw PDFs/HTML in `data/raw/`, and `src/ingestion/manifest.py`).
- Dependencies already installed in `.venv`: `pypdf`, `requests`, `beautifulsoup4`.

---

## Detailed Tasks

### T2.2.1 — Implement PDF Text Extraction (`src/ingestion/pdf_extractor.py`)
- Define a `PageText` dataclass (`page_number: int`, `text: str`) where `page_number` is `1`-based.
- Use `pypdf.PdfReader` to extract text page by page.
- Normalize extracted text carefully:
  - Remove recurring PDF running headers/footers (e.g., repeated Act titles at top/bottom, standalone page numbers, `"ARRANGEMENT OF SECTIONS"` page headers) while **never** stripping statutory numbers, fees, day limits, or subsection markers (`(1)`, `(a)`, `30 days`, `Rs. 10`).
  - Repair broken line wraps / hyphenated line breaks where appropriate while preserving paragraph breaks (`\n\n`).
  - Raise a clear error if a PDF yields zero extractable text (e.g., scanned image-only PDF requiring OCR).

### T2.2.2 — Implement Webpage Text Extraction (`src/ingestion/web_extractor.py`)
- Support extracting from:
  1. A local HTML file under `data/raw/` (preferred for reproducibility when saved manually), or
  2. A public `source_url` via `requests.get(...)` with an explicit `User-Agent`, timeout, and status check (`raise_for_status()`).
- Parse HTML using `beautifulsoup4` (`BeautifulSoup(..., "html.parser")`):
  - Strip `<script>`, `<style>`, `<noscript>`, `<nav>`, `<header>`, `<footer>`, and `<aside>` boilerplate.
  - Preserve logical structure (`<h1>`–`<h4>`, `<p>`, `<li>`, `<table>`) into clean heading-delimited blocks (`WebSectionBlock`) so guidance pages retain clear section headings.
  - Never attempt to bypass logins, paywalls, or anti-bot challenges; fail clearly if HTTP status is non-200 or extracted content is empty.

### T2.2.3 — Implement Statutory Section & Guidance Parser (`src/ingestion/section_parser.py`)
- Parse Indian statutory Act text into ordered `LegalSection` objects linked to the parent `LegalDocument.document_id`:
  - Handle **Arrangement of Sections / Table of Contents** cleanly: skip TOC/index pages before the enacting body (e.g., detect enacting formula `"BE it enacted by Parliament..."` or `"An Act to..."` / `"CHAPTER I"`) so TOC entries do not create empty or duplicate sections.
  - Detect actual statutory section boundaries across common India Code formats:
    - Numbered section headings like `6. Request for obtaining information.—(1) ...` or `6. (1) A person...`
    - Explicit headings like `Section 6`, `SECTION 6`, or alphanumeric sections (`2A.`, `18A.`, `38A.`)
    - Marginal/title text separated by `—`, `-`, or newline before subsection `(1)`.
  - Avoid false splits on inline cross-references inside prose (e.g., `"referred to in section 6 of..."` or `"under sub-section (1) of section 19"`).
  - Format `section_number` consistently as `"Section <N>"` (e.g., `"Section 6"`, `"Section 19"`) and assign deterministic `section_id` (`f"{document_id}__sec_{normalized_number}"`, e.g., `"rti_act_2005__sec_6"`).
  - Track the starting `page_number` (`1`-based) where each section begins, and populate `section_title` when detected.
- Support `"guidance"` documents (`document_type == "guidance"`):
  - Split by extracted HTML/document headings (or fallback single/multi-block grouping) into `LegalSection` records (e.g., `section_number="Guidance 1"`, `section_title=<heading>`, `page_number=None` for HTML).
- Run integrity assertions after parsing:
  - No duplicate `section_id`s within a document.
  - Every section has non-empty `content` and validates cleanly via `LegalSection(...)`.

### T2.2.4 — Build In-Memory Extraction Orchestrator (`src/ingestion/extractor.py`)
- Define `ExtractedDocument` (`document: LegalDocument`, `sections: list[LegalSection]`, `page_count: int`, `category: str`, `source_format: str`) returned strictly in memory (no `data/processed/*.json` files written to disk).
- Route each `SourceEntry` by `source_format` (`"pdf"` -> `pdf_extractor` -> `section_parser`; `"html"` -> `web_extractor` -> `section_parser`).
- Provide `extract_all_sources(manifest_entries, *, document_id: str | None = None)` so Story 2.3's MongoDB ingestion runner can extract and upsert straight into Atlas (or preview counts in `--dry-run` mode).

### T2.2.5 — Unit Tests (`tests/test_ingestion_extraction.py`)
- Test PDF text normalization and header/footer cleanup on multi-page fixtures.
- Test HTML boilerplate stripping and guidance heading extraction on sample HTML strings.
- Test statutory section parsing on realistic Indian Act excerpts including:
  - Preceding Arrangement of Sections (TOC) that must be ignored.
  - Inline cross-references (`"under section 6"`) that must **not** trigger false section splits.
  - Alphanumeric sections (e.g., `2A`) and subsection markers `(1)`, `(2)`, `(a)`.
- Test `extract_source()` producing valid `LegalDocument` and `list[LegalSection]` in memory with zero disk output in `data/processed/`.

---

## Acceptance Criteria
1. `src/ingestion/pdf_extractor.py`, `web_extractor.py`, `section_parser.py`, and `extractor.py` exist with clean docstrings and zero database or embedding calls.
2. No intermediate files are written to `data/processed/` on disk.
3. Every extracted section has an accurate `section_number` (`"Section N"`), deterministic `section_id`, non-empty `content`, and valid `page_number` (for PDFs).
4. Re-running extraction produces identical `LegalDocument` and `LegalSection` objects deterministically.
5. All unit tests in `tests/test_ingestion_extraction.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_ingestion_extraction.py`.
