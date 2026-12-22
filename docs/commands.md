# Project Commands Cheat Sheet

> All commands assume Windows PowerShell from the repository root (`D:\projects\RTI-CR-RAG-Chatbot`) using the project virtual environment `.\.venv\Scripts\python.exe`.

---

## 1. Environment & Connectivity Checks

### Verify MongoDB Atlas Connection
```powershell
.\.venv\Scripts\python.exe -m src.database.mongodb_client
```
- **Use:** Pings your MongoDB Atlas cluster using `MONGODB_URI` and `MONGODB_DATABASE` from `.env` and verifies authentication + network access (no writes).

### Run All Unit Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
- **Use:** Runs every offline unit test across manifest validation, PDF/bilingual extraction, chunking, Atlas ingestion, MongoDB client, and Voyage AI embeddings (no live API calls or DB writes).

### Run Individual Test Suites
```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_manifest.py -v
.\.venv\Scripts\python.exe -m unittest tests/test_ingestion_extraction.py -v
.\.venv\Scripts\python.exe -m unittest tests/test_mongo_ingestion.py -v
.\.venv\Scripts\python.exe -m unittest tests/test_chunking.py -v
.\.venv\Scripts\python.exe -m unittest tests/test_voyage_embeddings.py -v
.\.venv\Scripts\python.exe -m unittest tests/test_mongodb_client.py -v
```
- **Use:** Quickly verify a single module after editing it.

---

## 2. Epic 2 — Document Ingestion (Direct-to-Atlas)

### Preview Extraction Without Writing to Atlas (`--dry-run`)
```powershell
.\.venv\Scripts\python.exe -m src.ingestion.ingest --dry-run
```
- **Use:** Validates `data/raw/sources_manifest.json`, extracts all 5 PDFs in memory (stripping Hindi Devanagari blocks from bilingual Gazette PDFs), and prints page & section counts with **zero** MongoDB writes.

### Ingest All PDFs into MongoDB Atlas
```powershell
.\.venv\Scripts\python.exe -m src.ingestion.ingest
```
- **Use:** Creates unique indexes and idempotently upserts all `LegalDocument` (`legal_documents`) and `LegalSection` (`legal_sections`) records into MongoDB Atlas, pruning stale orphaned sections. Safe to re-run (run twice to verify zero duplicates).

### Ingest a Single Document Only
```powershell
.\.venv\Scripts\python.exe -m src.ingestion.ingest --document-id rti_act_2005
```
- **Use:** Re-ingest just one document from `sources_manifest.json` (also works with `--dry-run`). Valid IDs:
  - `rti_act_2005`
  - `rti_rules_2012`
  - `consumer_protection_act_2019`
  - `consumer_commissions_rules_2020`
  - `consumer_jurisdiction_rules_2021`

### Override Manifest Path
```powershell
.\.venv\Scripts\python.exe -m src.ingestion.ingest --manifest path\to\sources_manifest.json --dry-run
```
- **Use:** Test an alternate manifest JSON file.

---

## 3. Epic 3 — Voyage AI Embeddings (`document_chunks`)

> `VOYAGE_API_KEY` values starting with `al-` automatically route to `https://ai.mongodb.com/v1` via `voyageai 0.6.1`. Default model: **`voyage-4`** (`1024` dimensions). Only **`section_based`** chunks are stored in MongoDB Atlas.

### Preview Chunk Count & Token Estimate (`--dry-run`)
```powershell
.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks --dry-run
```
- **Use:** Loads `legal_sections` from Atlas, runs `section_based` chunking (`max_tokens=800`) in memory, and prints chunk count + estimated token usage with **zero** Voyage API calls and **zero** DB writes.

### Embed & Save All Chunks (Free-Tier Safe Rate Limit Settings)
```powershell
.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks --batch-size 10 --batch-delay 35
```
- **Use:** Embeds all `section_based` chunks (196 total across 5 PDFs, max 4,647 est. tokens/batch) safely under Voyage AI's free-tier limits (**3 RPM / 10k TPM**). Checkpoints each batch to MongoDB Atlas immediately — safe to re-run if interrupted (unchanged already-embedded chunks are automatically skipped).

### Embed Without Delay (Paid / Higher-Tier API Key)
```powershell
.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks
```
- **Use:** Default batch size `32` with zero inter-batch delay when your key is not throttled to 3 RPM.

### Embed a Single Document Only
```powershell
.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks --document-id rti_rules_2012 --batch-size 10 --batch-delay 35
```
- **Use:** Embed newly added or updated sections for one document only (e.g., after dropping a new Rules PDF into `data/raw/`).

### Force Re-Embedding (e.g., Switching Models)
```powershell
.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks --model voyage-4-large --force --batch-size 10 --batch-delay 35
```
- **Use:** Re-computes embeddings for all chunks even if matching text already has a stored vector in Atlas. *(Do this **before** creating the Atlas Vector Search index if you change models or dimensions.)*

### Show CLI Help / All Flags
```powershell
.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks --help
.\.venv\Scripts\python.exe -m src.ingestion.ingest --help
```
- **Use:** Print full supported CLI flags for either pipeline.

---

## 4. Notebooks (Exploration & Experiments)

### Launch Jupyter
```powershell
.\.venv\Scripts\jupyter.exe lab
```
- **Use:** Open and interactively run:
  - `notebooks/01_document_exploration.ipynb` *(Story 2.3 — Atlas audit of documents, sections, anomalies, fees & timelines)*
  - `notebooks/02_chunking_experiments.ipynb` *(Story 3.3 — `section_based` vs. `fixed_500_100` comparison tables, plots, and spot-checks)*
  - `notebooks/03_embedding_retrieval.ipynb` *(Story 3.5 / Epic 4 — Hindi validation & retrieval benchmarks)*
  - `notebooks/04_evaluation.ipynb` *(Epic 7 — evaluation report)*

### Execute a Notebook Headlessly from Terminal
```powershell
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks\01_document_exploration.ipynb
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks\02_chunking_experiments.ipynb
```
- **Use:** Run every cell top-to-bottom and save rendered outputs/plots directly into the notebook file.

---

## 5. Typical End-to-End Refresh Order (When Adding/Updating a PDF)
1. Place the PDF in `data/raw/rti/` or `data/raw/consumer/` and add its entry to `data/raw/sources_manifest.json`.
2. Preview extraction: `.\.venv\Scripts\python.exe -m src.ingestion.ingest --dry-run`
3. Ingest to Atlas: `.\.venv\Scripts\python.exe -m src.ingestion.ingest`
4. Preview embedding cost: `.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks --dry-run`
5. Embed new/changed chunks: `.\.venv\Scripts\python.exe -m src.embeddings.embed_chunks --batch-size 10 --batch-delay 35`
