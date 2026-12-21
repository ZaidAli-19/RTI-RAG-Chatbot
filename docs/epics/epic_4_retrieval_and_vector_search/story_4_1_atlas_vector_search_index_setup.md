# Story 4.1: MongoDB Atlas Vector Search Index Setup

**Epic:** Epic 4 — Retrieval & MongoDB Atlas Vector Search  
**Status:** Planned (Pending Review)

---

## User Story
As a developer, I want a properly configured MongoDB Atlas Vector Search index on `citizen_rights_guide.document_chunks.embedding` (with documented JSON definition) so dense vector similarity queries run natively inside MongoDB Atlas.

---

## Scope & Boundaries
- **In Scope:**
  - *(User Action)* Creating the Atlas Vector Search index on `citizen_rights_guide.document_chunks` using the confirmed Voyage AI model's exact output dimension (`numDimensions`) and `cosine` similarity metric, plus metadata pre-filter fields (`language`, `chunking_strategy`, `document_id`).
  - Recording the exact reproducible index JSON definition and setup instructions in `docs/atlas_vector_search_index.json` (and referencing it from the story).
  - Running a minimal smoke check confirming the Atlas Vector Search index status is `READY` and returns scored matches via `$vectorSearch`.
- **Out of Scope:** Building the production retriever, threshold guardrail, or parent-metadata join (Story 4.2), BM25/hybrid retrieval (Story 4.3), or modifying chunk embeddings (completed in Story 3.4).

---

## Files Created & Purpose

| File | Type | Purpose / Why It Exists |
| :--- | :--- | :--- |
| `docs/atlas_vector_search_index.json` | JSON definition | Canonical, version-controlled MongoDB Atlas Vector Search index definition (`name`, `type: "vectorSearch"`, `fields`: vector `embedding` + filter fields `language`, `chunking_strategy`, `document_id`) for reproducibility and team onboarding. |

---

## Prerequisites
- Story 3.4 completed (`citizen_rights_guide.document_chunks` populated with `section_based` chunks and non-null `embedding` vectors).
- Story 3.5 completed (Voyage AI multilingual model **locked in** and exact `numDimensions` confirmed — creating the index before locking the model risks recreating it if dimensions change).
- MongoDB Atlas project access to create Search Indexes on the cluster.

---

## Detailed Tasks

### T4.1.1 — *(User Action)* Create the Atlas Vector Search Index on `document_chunks`
In MongoDB Atlas UI (*Atlas Search → Create Search Index → Atlas Vector Search → JSON Editor*) — or via Atlas CLI/API if configured:
- **Database:** `citizen_rights_guide`
- **Collection:** `document_chunks`
- **Index Name:** `document_chunks_vector_index` *(keep consistent with the retriever constant in Story 4.2)*
- **Field Definitions:**
  - Vector field: `path: "embedding"`, `type: "vector"`, `numDimensions: <CONFIRMED_DIMENSION_FROM_STORY_3_4>`, `similarity: "cosine"`.
  - Filter fields (enabling fast pre-filtering inside `$vectorSearch`):
    - `{"type": "filter", "path": "language"}`
    - `{"type": "filter", "path": "chunking_strategy"}`
    - `{"type": "filter", "path": "document_id"}`
- Wait until Atlas reports the index status as **`READY`** (Active) before running Story 4.2 queries.

### T4.1.2 — Document Exact Index JSON Definition in `docs/`
- Save the exact applied JSON definition to `docs/atlas_vector_search_index.json`, matching the live Atlas index field-for-field:
  ```json
  {
    "fields": [
      {
        "type": "vector",
        "path": "embedding",
        "numDimensions": 1024,
        "similarity": "cosine"
      },
      {
        "type": "filter",
        "path": "language"
      },
      {
        "type": "filter",
        "path": "chunking_strategy"
      },
      {
        "type": "filter",
        "path": "document_id"
      }
    ]
  }
  ```
  *(Note: Replace `1024` with the exact dimension confirmed in Story 3.4 before creating the index — do not assume `1024` without verifying.)*
- Add a brief comment or note in the story verification log confirming the index name, model name, confirmed `numDimensions`, and cluster `READY` timestamp.
- *(Optional verification note)* Note in code/docs that Atlas Vector Search `cosine` score is normalized by Atlas to `[0, 1]` via `(1 + cos(a, b)) / 2` — important when setting Story 4.2's similarity threshold.

---

## Acceptance Criteria
1. MongoDB Atlas Vector Search index `document_chunks_vector_index` exists on `citizen_rights_guide.document_chunks` with status **`READY`**.
2. `numDimensions` in Atlas matches the exact output vector length of all documents in `document_chunks.embedding` (confirmed from Story 3.4–3.5).
3. Filter fields (`language`, `chunking_strategy`, `document_id`) are indexed to support metadata-filtered `$vectorSearch`.
4. `docs/atlas_vector_search_index.json` matches the live Atlas index definition exactly.

---

## Verification
- Confirm in MongoDB Atlas UI (or via `collection.list_search_indexes()` in PyMongo) that `document_chunks_vector_index` is listed with `status: "READY"` and matching `definition`.
- Confirm a sample `$vectorSearch` aggregation query returns non-empty results with `vectorSearchScore` values (no dimension-mismatch or missing-index errors).
