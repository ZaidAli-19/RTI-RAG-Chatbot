# Story 2.3: MongoDB Atlas Ingestion & Document Exploration

**Epic:** Epic 2 — Document Collection & Ingestion Pipeline  
**Status:** Planned (Pending Review)

---

## User Story
As a developer, I want a single-command, idempotent ingestion runner that extracts raw documents and upserts `LegalDocument` and `LegalSection` records directly into MongoDB Atlas, plus an exploration notebook querying Atlas to audit section boundaries, page counts, and statutory accuracy before chunking in Epic 3.

---

## Scope & Boundaries
- **In Scope:**
  - Implementing `src/ingestion/ingest.py` (`python -m src.ingestion.ingest`) to read `data/raw/sources_manifest.json`, extract documents/sections in memory (via Story 2.2), ensure unique MongoDB indexes, and upsert records idempotently into `legal_documents` and `legal_sections` in MongoDB Atlas.
  - Supporting `--dry-run` (runs full extraction & prints summary stats without writing to Atlas) and `--document-id` filtering.
  - Populating `notebooks/01_document_exploration.ipynb` to query `legal_documents` and `legal_sections` directly from MongoDB Atlas and audit page counts, section counts, numbering continuity, key statutory numbers/fees/deadlines, and formatting anomalies.
  - Unit tests (`tests/test_mongo_ingestion.py`) using mocked/in-memory PyMongo collections, plus live ingestion verification against MongoDB Atlas.
- **Out of Scope:** Saving `data/processed/*.json` files on disk, generating `DocumentChunk` records, calling Voyage AI embeddings, populating `document_chunks`, or creating the Atlas Vector Search index (deferred to Epic 3 and Epic 4).

---

## Files Created / Updated & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `src/ingestion/ingest.py` | Python module + CLI | End-to-end Direct-to-Atlas ingestion script (`python -m src.ingestion.ingest`). Ensures unique indexes, upserts `LegalDocument` and `LegalSection` records idempotently, cleans up stale orphaned sections on re-ingestion, and offers `--dry-run` preview mode. |
| `notebooks/01_document_exploration.ipynb` | Jupyter notebook | Queries `legal_documents` and `legal_sections` from MongoDB Atlas into `pandas` DataFrames to audit section boundaries, page ranges, very short/long sections, missing/duplicate numbers, and spot-check statutory timelines/fees (`30 days`, `48 hours`, fees, appeals). |
| `tests/test_mongo_ingestion.py` | Unit tests | Tests idempotent upserts, index creation, orphan section cleanup, and `--dry-run` safety using mocked PyMongo collections (no live Atlas writes during unit tests). |

---

## Prerequisites
- Story 1.4 completed (`src/database/mongodb_client.py` connects to MongoDB Atlas via `.env`).
- Story 2.1 completed (raw PDFs/HTML in `data/raw/` and `data/raw/sources_manifest.json`).
- Story 2.2 completed (in-memory extractors and section parser in `src/ingestion/`).

---

## Detailed Tasks

### T2.3.1 — Implement Direct-to-Atlas Idempotent Ingestion (`src/ingestion/ingest.py`)
- Implement index setup `ensure_ingestion_indexes(...)`:
  - `legal_documents`: unique index on `document_id`.
  - `legal_sections`: unique index on `section_id`, plus non-unique index on `document_id` (for fast section lookups per document).
- Implement idempotent upsert logic `upsert_extracted_document(extracted, ...)`:
  - Upsert `LegalDocument.to_dict()` into `legal_documents` matched on `{"document_id": document.document_id}` using `replace_one(..., upsert=True)`.
  - Upsert each `LegalSection.to_dict()` into `legal_sections` matched on `{"section_id": section.section_id}` using `bulk_write` of `ReplaceOne(..., upsert=True)` operations so repeated runs produce zero duplicates.
  - Delete orphaned sections for that `document_id` (`section_id` not in the newly extracted section IDs) so re-ingesting an updated parser never leaves stale sections behind.
- Implement `run_ingestion(manifest_path=None, *, document_id=None, dry_run=False)`:
  - Loads manifest -> runs in-memory extraction (`src/ingestion/extractor.py`) -> prints per-document summary (`document_id`, `page_count`, `section_count`) -> if not `dry_run`, verifies Atlas connection and upserts all documents and sections -> reports final MongoDB collection counts.
- Expose a clean CLI entry point: `python -m src.ingestion.ingest [--dry-run] [--document-id <id>]`.

### T2.3.2 — Populate `notebooks/01_document_exploration.ipynb`
Implement clear, reproducible exploration cells querying MongoDB Atlas directly via `src/database/mongodb_client.py` and `pandas`:
- Fetch all documents from `legal_documents` and sections from `legal_sections`.
- Summarize per-document metrics in a `pandas.DataFrame`:
  - `document_id`, `title`, `document_type`, `act_year`, `document_date`, `section_count`, total character/word count, min/max/median section length.
- Audit section detection accuracy:
  - List all extracted `(document_id, section_number, section_title, page_number, char_length)` rows.
  - Flag potential anomalies: very short sections (`< 80` chars), unusually long sections (`> 10,000` chars), gaps or duplicates in sequential section numbers, and leftover header/footer artifacts.
- Spot-check critical citizen-rights passages directly from MongoDB Atlas records (never from memory):
  - RTI Act: application procedure, fees, `30 days` / `48 hours` reply timelines, and appeal sections (e.g., Sections 6, 7, 19).
  - Consumer Protection Act: definitions, consumer rights, commission pecuniary/territorial jurisdiction, filing & appeal timelines.
- Document findings and any parser refinements in markdown cells inside the notebook.

### T2.3.3 — Unit Tests & Live Atlas Ingestion Verification
- Add unit tests in `tests/test_mongo_ingestion.py` verifying:
  - Idempotent upsert behavior (re-running ingestion yields exact same document/section counts with zero duplicates).
  - Index creation calls (`document_id` unique, `section_id` unique, `legal_sections.document_id`).
  - Orphan section cleanup when a document is re-ingested with modified sections.
  - `--dry-run` mode executes full extraction & validation with zero database writes.
- Execute live ingestion (`python -m src.ingestion.ingest`) against MongoDB Atlas (twice to prove idempotency) and verify collection counts in `legal_documents` and `legal_sections`.

---

## Acceptance Criteria
1. `src/ingestion/ingest.py` runs end-to-end from `data/raw/` directly into MongoDB Atlas without creating `data/processed/*.json` files on disk.
2. Running `python -m src.ingestion.ingest` twice produces **zero** duplicate records in `legal_documents` and `legal_sections`.
3. `document_id` links every `legal_sections` record to its parent `legal_documents` record.
4. `notebooks/01_document_exploration.ipynb` runs cleanly against MongoDB Atlas and documents section detection accuracy, key statutory timelines/fees observed in the text, and any extraction anomalies.
5. Unit tests in `tests/test_mongo_ingestion.py` pass in `.venv`, and live MongoDB Atlas counts match the extracted manifest sources.

---

## Verification
- Run `.\.venv\Scripts\python.exe -m unittest tests/test_mongo_ingestion.py`.
- Run `.\.venv\Scripts\python.exe -m src.ingestion.ingest --dry-run` to preview extracted counts before writing.
- Run `.\.venv\Scripts\python.exe -m src.ingestion.ingest` twice against live MongoDB Atlas and verify identical counts in `legal_documents` and `legal_sections`.
- Execute `notebooks/01_document_exploration.ipynb` and confirm zero cell errors.
