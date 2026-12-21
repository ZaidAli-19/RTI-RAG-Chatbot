# Story 2.1: Source Acquisition & Provenance Metadata

**Epic:** Epic 2 — Document Collection & Ingestion Pipeline  
**Status:** Planned (Pending Review)

---

## User Story
As a researcher, I want official Right to Information (RTI) and Consumer Protection statutory texts and approved public government guidance documents saved under `data/raw/` with a validated provenance manifest (`sources_manifest.json`) so every downstream answer cites accurate dates, URLs, and permitted sources.

---

## Scope & Boundaries
- **In Scope:**
  - Acquiring official RTI Act and Consumer Protection Act PDFs from `indiacode.nic.in` and approved public government guidance pages into `data/raw/rti/` and `data/raw/consumer/`.
  - Defining and populating `data/raw/sources_manifest.json` capturing complete provenance metadata mapped directly to `LegalDocument`.
  - Building a manifest loader and validator (`src/ingestion/manifest.py`) that validates provenance fields, enforces unique `document_id`s, verifies raw files on disk, and constructs `LegalDocument` objects cleanly.
  - Unit tests verifying manifest schema validation and error reporting without network calls.
- **Out of Scope:** PDF/HTML text extraction and section parsing (Story 2.2), writing processed JSON files to `data/processed/` (skipped in favor of Direct-to-Atlas storage), chunking or embeddings (Epic 3), MongoDB writes (Story 2.3), or automated scraping that bypasses access controls, logins, or anti-bot gates.

---

## Files Created & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `data/raw/rti/*` & `data/raw/consumer/*` *(User-downloaded)* | Raw PDFs / HTML | Authoritative source texts (RTI Act 2005, Consumer Protection Act 2019, and permitted guidance). Kept on disk as raw source artifacts rather than storing binary blobs in MongoDB. |
| `data/raw/sources_manifest.json` | Provenance JSON | Master catalog linking each raw file/URL to its `source_url`, `source_name`, `download_date`, `document_date`, `act_year`, `reuse_permission`, and `language` (information that PDFs themselves do not reliably contain). |
| `src/ingestion/manifest.py` | Python module | Reads and validates `sources_manifest.json`, prevents duplicate `document_id`s or unsafe paths, verifies local raw files exist, and converts each entry into a validated `LegalDocument`. |
| `src/ingestion/__init__.py` | Package init | Exports public ingestion interfaces cleanly for downstream modules and tests. |
| `tests/test_manifest.py` | Unit tests | Verifies valid manifest parsing and error handling (missing files, duplicate IDs, bad dates, path traversal) offline without touching live websites or MongoDB. |

---

## Prerequisites
- Epic 1 completed (`src/config.py`, `src/models/legal_document.py`).
- Raw directory placeholders exist at `data/raw/rti/` and `data/raw/consumer/`.
- *(Manual User Action — T2.1.1)* Download the official PDFs and record source URLs/dates into `data/raw/`.

---

## Detailed Tasks

### T2.1.1 — *(User Action)* Download Official Source Documents into `data/raw/`
Manually download authoritative legal texts and permitted public guidance documents into `data/raw/`:
- **`data/raw/rti/`:**
  - Official **Right to Information Act, 2005** PDF from India Code (`https://www.indiacode.nic.in`).
  - Optional: Approved public government guidance pages/PDFs on RTI filing, fees, and appeals (only where public reuse is permitted; save HTML snapshots or record public URLs without bypassing any access or anti-bot controls).
- **`data/raw/consumer/`:**
  - Official **Consumer Protection Act, 2019** PDF from India Code (`https://www.indiacode.nic.in`).
  - Optional: Approved public consumer guidance pages/PDFs (e.g., official Department of Consumer Affairs / National Consumer Helpline public guidance).
- **Storage Rule:** Raw PDFs and HTML files remain on disk in `data/raw/` and are **never** stored as binary blobs in MongoDB.

### T2.1.2 — Create Provenance Manifest (`data/raw/sources_manifest.json`)
Create `data/raw/sources_manifest.json` containing a JSON array (or `{"sources": [...]}`) where each entry records:
- `document_id` (`str`): Deterministic unique identifier (e.g., `"rti_act_2005"`, `"consumer_protection_act_2019"`).
- `category` (`str`): `"rti"` or `"consumer"` (identifies domain folder/grouping).
- `title` (`str`): Full official document title (e.g., `"Right to Information Act, 2005"`).
- `document_type` (`str`): `"act"` or `"guidance"`.
- `act_year` (`int | null`): Statutory enactment year (e.g., `2005`, `2019`, or `null` for undated guidance).
- `source_url` (`str`): Exact India Code or official government portal URL.
- `source_name` (`str`): Issuing authority / portal name (e.g., `"India Code (Ministry of Law and Justice, Govt. of India)"`).
- `download_date` (`str`): ISO-8601 date/datetime when downloaded (e.g., `"2026-12-18"` or `"2026-12-18T10:30:00"`).
- `document_date` (`str | null`): ISO-8601 enactment/publication/amendment date if stated in the document.
- `reuse_permission` (`str | null`): Recorded license / public reuse note (e.g., `"Public statutory text — Government of India"`).
- `language` (`str`): Language code (e.g., `"en"`).
- `source_format` (`str`): `"pdf"` or `"html"`.
- `local_path` (`str | null`): Relative path under `data/raw/` (e.g., `"rti/rti_act_2005.pdf"`). Required for `"pdf"` entries and for locally saved `"html"` snapshots; optional only for live-fetched `"html"` guidance URLs.

### T2.1.3 — Implement Manifest Loader & Validator (`src/ingestion/manifest.py`)
- Define a `SourceEntry` dataclass holding all manifest fields above, plus helper `to_legal_document() -> LegalDocument` so provenance validation leverages `src/models/legal_document.py`.
- Implement `load_sources_manifest(manifest_path: Path | None = None, *, verify_files: bool = True) -> list[SourceEntry]`:
  - Defaults `manifest_path` to `DATA_RAW_DIR / "sources_manifest.json"` from `src/config.py`.
  - Validates JSON structure, unique `document_id`s, `category in {"rti", "consumer"}`, `document_type in {"act", "guidance"}`, `source_format in {"pdf", "html"}`, and valid `LegalDocument` construction.
  - When `verify_files=True`, checks that every `local_path` resolves inside `DATA_RAW_DIR` (preventing path traversal) and exists on disk, raising a clear error listing missing files if any manual download is incomplete.
- Export helpers cleanly in `src/ingestion/__init__.py`.

### T2.1.4 — Unit Tests (`tests/test_manifest.py`)
- Verify valid RTI & Consumer Act manifest entries load and convert to `LegalDocument` cleanly.
- Verify duplicate `document_id`s, invalid `category` / `source_format`, missing required provenance fields, path-traversal `local_path`, and missing raw files raise clear `ValueError` / `FileNotFoundError` errors.

---

## Acceptance Criteria
1. Official RTI Act (2005) and Consumer Protection Act (2019) PDFs are placed in `data/raw/rti/` and `data/raw/consumer/` by the user.
2. `data/raw/sources_manifest.json` exists and records `title`, `document_type`, `act_year`, `source_url`, `source_name`, `download_date`, `document_date`, `reuse_permission`, `language`, `source_format`, and `local_path` for every raw source.
3. `load_sources_manifest()` validates all provenance entries, prevents duplicate `document_id`s and invalid paths, and produces valid `LegalDocument` instances.
4. All unit tests in `tests/test_manifest.py` pass in `.venv`.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_manifest.py`.
- Run `load_sources_manifest(verify_files=True)` against `data/raw/sources_manifest.json` once raw PDFs are downloaded to confirm all files and provenance fields validate cleanly.
