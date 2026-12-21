# Story 2.2: PDF Text Extraction & Section Parsing

**Epic:** Epic 2 — Document Collection & Ingestion Pipeline  
**Status:** Completed

> **Scope Update (PDF-Only Decision):** Webpage/HTML extraction (`web_extractor.py`) was removed because all authoritative Acts and subordinate Rules (e.g., RTI Rules 2012, Consumer Commissions Rules 2020, 2021 Jurisdiction Rules) are available as official PDFs — cleaner, more reliable to cite, and unaffected by website layout changes.

---

## User Story
As a data engineer, I want clean, deterministic in-memory extraction of text, page numbers, and statutory sections from official PDFs into validated `LegalDocument` and `LegalSection` objects so they can be pushed directly to MongoDB Atlas without cluttering the local repository with processed files.

---

## Scope & Boundaries
- **In Scope:**
  - `src/ingestion/pdf_extractor.py` using `pypdf` for page-by-page PDF extraction with header/footer/footnote/whitespace cleanup.
  - `src/ingestion/section_parser.py` to detect statutory section boundaries (`Section 1`, `Section 6`, `19A`, Schedules, etc.) and construct validated `LegalSection` objects without merging distinct sections or confusing table-of-contents lines with real statutory sections.
  - `src/ingestion/extractor.py` as an in-memory extraction orchestrator (`extract_source(entry) -> ExtractedDocument`) returning validated `LegalDocument`, `list[LegalSection]`, and summary metadata directly in memory.
  - Unit tests using synthetic fixtures and real repository PDFs (`tests/test_ingestion_extraction.py`) with zero live network calls.
- **Out of Scope:** Webpage/HTML extraction (removed — PDF-only corpus), writing `data/processed/*.json` files to disk (skipped — structured records go straight to MongoDB Atlas in Story 2.3), chunking into `DocumentChunk` records (Epic 3), calling Voyage AI embeddings (Epic 3), or writing to MongoDB Atlas (Story 2.3).

---

## Files Created & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/ingestion/pdf_extractor.py` | Python module | Uses `pypdf` to extract `1`-based per-page text from statutory PDFs, stripping recurring running headers/footers, watermarks, page numbers, and bottom-of-page footnote blocks while preserving legal numbers (`30 days`, `48 hours`, `Rs. 10`) and subsection markers. |
| `src/ingestion/section_parser.py` | Python module | Splits extracted Act text into validated `LegalSection` instances with deterministic `section_id`s, `"Section N"` numbering, `section_title`, and starting `page_number` — ignoring Arrangement of Sections (TOC), footnotes, inline cross-references, and Statement of Objects and Reasons, and parsing Schedules separately. |
| `src/ingestion/extractor.py` | Python module | Coordinates `manifest` + `pdf_extractor` + `section_parser` in memory, returning `ExtractedDocument` (`LegalDocument`, `list[LegalSection]`, `page_count`, `category`, `source_format`) ready for Story 2.3's MongoDB Atlas loader. Supports `act` PDFs via `parse_act_pages` and `guidance`/rules PDFs page-by-page. |
| `tests/test_ingestion_extraction.py` | Unit tests | Tests PDF page cleaning, footnote/watermark stripping, TOC skipping, cross-reference safety, alphanumeric sections (`2A`), multi-line titles, Schedules, amendment marker stripping, and deterministic real-PDF extraction. |

---

## Prerequisites
- Story 2.1 completed (`data/raw/sources_manifest.json`, raw PDFs in `data/raw/`, and `src/ingestion/manifest.py`).
- Dependency already installed in `.venv`: `pypdf`.

---

## Detailed Tasks

### T2.2.1 — Implement PDF Text Extraction (`src/ingestion/pdf_extractor.py`)
- Define a `PageText` dataclass (`page_number: int`, `text: str`) where `page_number` is `1`-based.
- Use `pypdf.PdfReader` to extract text page by page.
- Normalize extracted text carefully:
  - Remove recurring PDF running headers/footers, standalone page numbers, trailing `IndiaCode` watermarks, and unambiguous bottom-of-page footnote blocks while **never** stripping statutory numbers, fees, day limits, or subsection markers (`(1)`, `(a)`, `30 days`, `Rs. 10`).
  - Raise a clear error if a PDF is encrypted or yields zero extractable text (e.g., scanned image-only PDF requiring OCR).

### ~~T2.2.2 — Webpage Text Extraction~~ *(Removed — PDF-Only Decision)*
- Removed `src/ingestion/web_extractor.py` and HTML branches/exports. Can be added back later only if a non-PDF guidance source is required.

### T2.2.3 — Implement Statutory Section Parser (`src/ingestion/section_parser.py`)
- Parse Indian statutory Act text into ordered `LegalSection` objects linked to the parent `LegalDocument.document_id`:
  - Skip cover, amending-act lists, and **Arrangement of Sections / TOC** before `"BE it enacted by Parliament"`.
  - Stop before `STATEMENT OF OBJECTS AND REASONS` and parse Schedules (`First Schedule`, `Second Schedule`) separately.
  - Detect actual statutory section boundaries (including wrapped multi-line headings, `N. (1) ...`, `Section N`, and alphanumeric sections like `2A`).
  - Avoid false splits on inline cross-references (`"under section 6"`) and footnote lines.
  - Strip inline footnote markers (`1***`, `3[...]`) while preserving amended `[...]` text and ellipses.
  - Format `section_number` as `"Section <N>"` and assign deterministic `section_id` (`f"{document_id}__sec_{normalized_number}"`).
- Run integrity assertions after parsing (non-empty content, unique `section_id`s, valid `LegalSection(...)`).

### T2.2.4 — Build In-Memory Extraction Orchestrator (`src/ingestion/extractor.py`)
- Define `ExtractedDocument` (`document: LegalDocument`, `sections: list[LegalSection]`, `page_count: int`, `category: str`, `source_format: str`) returned strictly in memory (no `data/processed/*.json` files written to disk).
- Route `"act"` PDFs through `parse_act_pages` and `"guidance"`/rules PDFs page-by-page (`Guidance N` with 1-based `page_number`).
- Provide `extract_all_sources(manifest_entries, *, document_id: str | None = None)` for Story 2.3's MongoDB ingestion runner.

### T2.2.5 — Unit Tests (`tests/test_ingestion_extraction.py`)
- Test PDF text normalization, header/footer/footnote cleanup, encrypted/empty PDF guards.
- Test statutory section parsing (TOC skipping, cross-reference safety, alphanumeric sections, wrapped titles, Schedules, amendment markers).
- Test `extract_source()` for both `act` and `guidance` PDFs in memory with zero disk output in `data/processed/`.
- Test deterministic extraction against the real RTI Act 2005 and Consumer Protection Act 2019 PDFs.

---

## Acceptance Criteria
1. `src/ingestion/pdf_extractor.py`, `section_parser.py`, and `extractor.py` exist with clean docstrings and zero database, HTTP/HTML, or embedding calls.
2. No intermediate files are written to `data/processed/` on disk.
3. Every extracted section has an accurate `section_number` (`"Section N"`, `"First Schedule"`, `"Second Schedule"`, or `"Guidance N"`), deterministic `section_id`, non-empty `content`, and valid `page_number`.
4. Re-running extraction produces identical `LegalDocument` and `LegalSection` objects deterministically.
5. All unit tests in `tests/test_ingestion_extraction.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_ingestion_extraction.py`.
