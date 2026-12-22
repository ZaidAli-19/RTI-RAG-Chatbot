"""Section-based chunking (primary strategy) with strict section-isolation guards.

Pure Python implementation (no LangChain/LlamaIndex text splitters). Every
generated `DocumentChunk` contains pure statutory text copied directly from a
single `LegalSection.content` so `assert_section_isolation()` guarantees every
chunk is a strict whitespace-normalized substring of exactly one parent section.
Parent metadata (`section_number`, `section_title`, `document_date`) is joined
at retrieval/prompt time rather than prepended synthetically to chunk text.
"""

from __future__ import annotations

import re
from typing import Sequence

from src.models.document_chunk import DocumentChunk
from src.models.legal_section import LegalSection

STRATEGY_SECTION_BASED: str = "section_based"
STRATEGY_FIXED_500_100: str = "fixed_500_100"
DEFAULT_MAX_TOKENS: int = 800
DEFAULT_FIXED_CHUNK_SIZE: int = 500
DEFAULT_FIXED_OVERLAP: int = 100

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")
_CLAUSE_BREAK_RE = re.compile(
    r"\n(?=(?:"
    r"\(\d+[A-Z]?\)"
    r"|\([a-z]{1,2}\)"
    r"|\([ivx]+\)"
    r"|Provided\s+(?:that|further|also)\b"
    r"|Explanation(?:\s+\d+)?\.?[—–-]"
    r"))",
    re.IGNORECASE,
)
_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\bRs)(?<!\bNo)(?<!\bs)(?<!\bss)(?<!\bcl)(?<!\bDr)(?<!\bMr)(?<!\bSt)"
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\bw\.e\.f)"
    r"(?<=[.!?])\s+(?=[A-Z(\[\"'])"
)


def estimate_tokens(text: str) -> int:
    """Estimate token count using a deterministic, dependency-free regex heuristic.

    Counts alphanumeric word/number spans and individual punctuation symbols.
    Used consistently across Stories 3.1-3.3 without requiring external tokenizers.
    """
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


def _normalize_ws(text: str) -> str:
    """Collapse all whitespace runs to single spaces for substring verification."""
    return re.sub(r"\s+", " ", text).strip()


def _split_by_regex(text: str, pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    """Split `text` into `(content_slice, trailing_sep)` preserving exact source text."""
    spans: list[tuple[str, str]] = []
    pos = 0
    for match in pattern.finditer(text):
        part = text[pos : match.start()]
        sep = match.group(0)
        if part.strip():
            spans.append((part, sep))
        pos = match.end()
    tail = text[pos:]
    if tail.strip():
        spans.append((tail, ""))
    return spans


def _split_by_words(text: str, max_tokens: int) -> list[tuple[str, str]]:
    """Fallback splitter on whitespace boundaries for oversized single sentences."""
    matches = list(re.finditer(r"\s+", text))
    if not matches:
        return [(text, "")]

    # Build atomic word spans with their original trailing whitespace.
    atoms: list[tuple[str, str]] = []
    pos = 0
    for m in matches:
        word = text[pos : m.start()]
        sep = m.group(0)
        if word:
            atoms.append((word, sep))
        pos = m.end()
    if pos < len(text):
        atoms.append((text[pos:], ""))

    return _pack_atoms(atoms, max_tokens=max_tokens, overlap_units=0)


def _decompose_to_atoms(text: str, max_tokens: int) -> list[tuple[str, str]]:
    """Recursively split oversized text by paragraph -> clause -> sentence -> word."""
    if estimate_tokens(text) <= max_tokens:
        return [(text, "")]

    # 1. Paragraph breaks (\n\n)
    para_parts = _split_by_regex(text, re.compile(r"\n{2,}"))
    if len(para_parts) > 1:
        atoms: list[tuple[str, str]] = []
        for part, sep in para_parts:
            if estimate_tokens(part) <= max_tokens:
                atoms.append((part, sep))
            else:
                sub = _decompose_clause_or_below(part, max_tokens)
                if sub:
                    last_text, _ = sub[-1]
                    sub[-1] = (last_text, sep)
                atoms.extend(sub)
        return atoms

    return _decompose_clause_or_below(text, max_tokens)


def _decompose_clause_or_below(text: str, max_tokens: int) -> list[tuple[str, str]]:
    """Split an oversized paragraph by statutory clause/subsection -> sentence -> word."""
    if estimate_tokens(text) <= max_tokens:
        return [(text, "")]

    # 2. Statutory clause / subsection line starts (e.g., (1), (a), (i), Provided that)
    clause_parts = _split_by_regex(text, _CLAUSE_BREAK_RE)
    if len(clause_parts) > 1:
        atoms: list[tuple[str, str]] = []
        for part, sep in clause_parts:
            if estimate_tokens(part) <= max_tokens:
                atoms.append((part, sep))
            else:
                sub = _decompose_sentence_or_word(part, max_tokens)
                if sub:
                    last_text, _ = sub[-1]
                    sub[-1] = (last_text, sep)
                atoms.extend(sub)
        return atoms

    return _decompose_sentence_or_word(text, max_tokens)


def _decompose_sentence_or_word(text: str, max_tokens: int) -> list[tuple[str, str]]:
    """Split an oversized clause by sentence boundary, then whitespace word fallback."""
    if estimate_tokens(text) <= max_tokens:
        return [(text, "")]

    # 3. Sentence boundaries
    sent_parts = _split_by_regex(text, _SENTENCE_BREAK_RE)
    if len(sent_parts) > 1:
        atoms: list[tuple[str, str]] = []
        for part, sep in sent_parts:
            if estimate_tokens(part) <= max_tokens:
                atoms.append((part, sep))
            else:
                sub = _split_by_words(part, max_tokens)
                if sub:
                    last_text, _ = sub[-1]
                    sub[-1] = (last_text, sep)
                atoms.extend(sub)
        return atoms

    # 4. Last-resort word boundary split
    return _split_by_words(text, max_tokens)


def _render_atoms(atoms: Sequence[tuple[str, str]]) -> str:
    """Join `(slice, sep)` atoms preserving exact internal source separators."""
    if not atoms:
        return ""
    pieces: list[str] = []
    for idx, (text, sep) in enumerate(atoms):
        pieces.append(text)
        if idx < len(atoms) - 1:
            pieces.append(sep)
    return "".join(pieces).strip()


def _pack_atoms(
    atoms: Sequence[tuple[str, str]],
    *,
    max_tokens: int,
    overlap_units: int,
) -> list[tuple[str, str]]:
    """Greedily pack atoms into contiguous chunks up to `max_tokens`."""
    if not atoms:
        return []

    chunks: list[tuple[str, str]] = []
    start = 0
    total = len(atoms)

    while start < total:
        end = start
        # Always take at least one atom so forward progress is guaranteed.
        while end < total:
            candidate = _render_atoms(atoms[start : end + 1])
            if end > start and estimate_tokens(candidate) > max_tokens:
                break
            end += 1

        chunk_text = _render_atoms(atoms[start:end])
        trailing_sep = atoms[end - 1][1]
        if chunk_text:
            chunks.append((chunk_text, trailing_sep))

        if end >= total:
            break

        if overlap_units > 0:
            next_start = max(start + 1, end - overlap_units)
            # Ensure overlap itself leaves room below max_tokens when possible.
            while (
                next_start < end
                and estimate_tokens(_render_atoms(atoms[next_start:end])) >= max_tokens
            ):
                next_start += 1
            start = next_start
        else:
            start = end

    return chunks


def _split_section_text(
    text: str,
    *,
    max_tokens: int,
    overlap_paragraphs: int,
) -> list[str]:
    """Split a single section's text into contiguous chunks within `max_tokens`."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Cannot chunk empty section content.")

    if estimate_tokens(stripped) <= max_tokens:
        return [stripped]

    atoms = _decompose_to_atoms(stripped, max_tokens=max_tokens)
    packed = _pack_atoms(
        atoms,
        max_tokens=max_tokens,
        overlap_units=overlap_paragraphs,
    )
    return [chunk for chunk, _ in packed if chunk.strip()]


def assert_section_isolation(
    chunks: Sequence[DocumentChunk],
    sections: Sequence[LegalSection],
) -> None:
    """Verify strict section purity across generated `DocumentChunk` records.

    Checks:
        1. No duplicate `chunk_id` values.
        2. Every chunk has a non-null `section_id` referencing an input `LegalSection`.
        3. Every chunk's `document_id` matches its parent `LegalSection.document_id`.
        4. Every chunk's whitespace-normalized text is a strict substring of ONLY
           its single parent `LegalSection.content`.

    Raises:
        ValueError: If any isolation or uniqueness invariant fails.
    """
    sections_by_id = {sec.section_id: sec for sec in sections}
    normalized_parent_content = {
        sec.section_id: _normalize_ws(sec.content) for sec in sections
    }

    seen_chunk_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id detected: '{chunk.chunk_id}'.")
        seen_chunk_ids.add(chunk.chunk_id)

        if not chunk.section_id:
            raise ValueError(
                f"Chunk '{chunk.chunk_id}' is missing required section_id."
            )

        parent = sections_by_id.get(chunk.section_id)
        if parent is None:
            raise ValueError(
                f"Chunk '{chunk.chunk_id}' references unknown section_id '{chunk.section_id}'."
            )

        if chunk.document_id != parent.document_id:
            raise ValueError(
                f"Chunk '{chunk.chunk_id}' document_id '{chunk.document_id}' does not "
                f"match parent section '{parent.section_id}' document_id '{parent.document_id}'."
            )

        norm_chunk = _normalize_ws(chunk.content)
        norm_parent = normalized_parent_content[parent.section_id]
        if norm_chunk not in norm_parent:
            raise ValueError(
                f"Chunk '{chunk.chunk_id}' contains text not found inside its parent "
                f"section '{parent.section_id}' (possible cross-section mixing)."
            )


def chunk_sections_section_based(
    sections: Sequence[LegalSection],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_paragraphs: int = 0,
) -> list[DocumentChunk]:
    """Generate validated, section-isolated `DocumentChunk` records.

    Short/normal sections (`<= max_tokens`) stay as a single chunk (`chunk_index=0`).
    Oversized sections (e.g., CPA Section 2 Definitions) are split strictly within
    the same `section_id` along paragraph -> clause -> sentence -> word boundaries.

    Args:
        sections: Ordered `LegalSection` instances (typically loaded from Atlas).
        max_tokens: Estimated token ceiling per chunk (must be >= 1).
        overlap_paragraphs: Number of trailing split units to repeat on the next
            sub-chunk within the same section (default: 0).

    Returns:
        Deterministic list of validated `DocumentChunk` objects with `embedding=None`.
    """
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("'max_tokens' must be an integer >= 1.")
    if (
        isinstance(overlap_paragraphs, bool)
        or not isinstance(overlap_paragraphs, int)
        or overlap_paragraphs < 0
    ):
        raise ValueError("'overlap_paragraphs' must be an integer >= 0.")

    seen_section_ids: set[str] = set()
    all_chunks: list[DocumentChunk] = []

    for section in sections:
        if section.section_id in seen_section_ids:
            raise ValueError(
                f"Duplicate section_id in input sections: '{section.section_id}'."
            )
        seen_section_ids.add(section.section_id)

        parts = _split_section_text(
            section.content,
            max_tokens=max_tokens,
            overlap_paragraphs=overlap_paragraphs,
        )

        for idx, chunk_text in enumerate(parts):
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{section.section_id}__chunk_{idx}",
                    document_id=section.document_id,
                    section_id=section.section_id,
                    content=chunk_text,
                    chunk_index=idx,
                    page_number=section.page_number,
                    language=section.language,
                    chunking_strategy=STRATEGY_SECTION_BASED,
                    embedding=None,
                )
            )

    assert_section_isolation(all_chunks, sections)
    return all_chunks


def _validate_fixed_params(chunk_size: int, overlap: int) -> None:
    """Validate sliding-window parameters for fixed-size chunking."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("'chunk_size' must be an integer >= 1.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("'overlap' must be an integer >= 0.")
    if overlap >= chunk_size:
        raise ValueError(
            f"'overlap' ({overlap}) must be strictly less than 'chunk_size' ({chunk_size})."
        )


def _group_sections_by_document(
    sections: Sequence[LegalSection],
) -> dict[str, list[LegalSection]]:
    """Group sections by `document_id` preserving input order and rejecting duplicates."""
    seen_section_ids: set[str] = set()
    grouped: dict[str, list[LegalSection]] = {}
    for section in sections:
        if section.section_id in seen_section_ids:
            raise ValueError(
                f"Duplicate section_id in input sections: '{section.section_id}'."
            )
        seen_section_ids.add(section.section_id)
        grouped.setdefault(section.document_id, []).append(section)
    return grouped


def _build_fixed_windows_for_doc(
    doc_sections: Sequence[LegalSection],
    *,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, str, int | None, str, list[str]]]:
    """Build sliding-window slices for one document.

    Returns list of `(chunk_text, primary_section_id, page_number, language, source_section_ids)`.
    """
    doc_parts: list[str] = []
    # Each entry: (start_char, end_char, section_id, page_number, language)
    token_meta: list[tuple[int, int, str, int | None, str]] = []
    cursor = 0

    for idx, section in enumerate(doc_sections):
        if idx > 0:
            doc_parts.append("\n\n")
            cursor += 2
        text = section.content.strip()
        doc_parts.append(text)
        for match in _TOKEN_RE.finditer(text):
            token_meta.append(
                (
                    cursor + match.start(),
                    cursor + match.end(),
                    section.section_id,
                    section.page_number,
                    section.language,
                )
            )
        cursor += len(text)

    if not token_meta:
        return []

    full_text = "".join(doc_parts)
    stride = chunk_size - overlap
    windows: list[tuple[str, str, int | None, str, list[str]]] = []
    total_tokens = len(token_meta)
    start = 0

    while start < total_tokens:
        end = min(start + chunk_size, total_tokens)
        char_start = token_meta[start][0]
        char_end = token_meta[end - 1][1]
        chunk_text = full_text[char_start:char_end].strip()

        primary_section_id = token_meta[start][2]
        page_number = token_meta[start][3]
        language = token_meta[start][4]

        source_section_ids: list[str] = []
        seen_ids: set[str] = set()
        for tok in token_meta[start:end]:
            sid = tok[2]
            if sid not in seen_ids:
                seen_ids.add(sid)
                source_section_ids.append(sid)

        if chunk_text:
            windows.append(
                (chunk_text, primary_section_id, page_number, language, source_section_ids)
            )

        if end >= total_tokens:
            break
        start += stride

    return windows


def chunk_sections_fixed_size(
    sections: Sequence[LegalSection],
    *,
    chunk_size: int = DEFAULT_FIXED_CHUNK_SIZE,
    overlap: int = DEFAULT_FIXED_OVERLAP,
) -> list[DocumentChunk]:
    """Generate in-memory fixed-size sliding-window `DocumentChunk` records.

    Baseline comparison strategy (never persisted to MongoDB Atlas `document_chunks`
    and never exposed as a citizen UI toggle). Groups strictly by `document_id` so
    two distinct Acts/documents are never merged into one chunk.
    """
    _validate_fixed_params(chunk_size, overlap)
    strategy = (
        STRATEGY_FIXED_500_100
        if (chunk_size == DEFAULT_FIXED_CHUNK_SIZE and overlap == DEFAULT_FIXED_OVERLAP)
        else f"fixed_{chunk_size}_{overlap}"
    )

    grouped = _group_sections_by_document(sections)
    all_chunks: list[DocumentChunk] = []

    for doc_id, doc_sections in grouped.items():
        windows = _build_fixed_windows_for_doc(
            doc_sections, chunk_size=chunk_size, overlap=overlap
        )
        for idx, (chunk_text, primary_section_id, page_number, language, _) in enumerate(
            windows
        ):
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}__{strategy}__chunk_{idx}",
                    document_id=doc_id,
                    section_id=primary_section_id,
                    content=chunk_text,
                    chunk_index=idx,
                    page_number=page_number,
                    language=language,
                    chunking_strategy=strategy,
                    embedding=None,
                )
            )

    return all_chunks


def measure_section_mixing(
    chunks: Sequence[DocumentChunk],
    sections: Sequence[LegalSection],
    *,
    chunk_size: int = DEFAULT_FIXED_CHUNK_SIZE,
    overlap: int = DEFAULT_FIXED_OVERLAP,
) -> dict[str, object]:
    """Quantify how many chunks span multiple distinct `LegalSection`s.

    Works for both `section_based` chunks (0% mixing verified by parent
    isolation) and fixed-size chunks (tracks exact `source_section_ids` per
    window without altering the `DocumentChunk` schema).
    """
    _validate_fixed_params(chunk_size, overlap)
    grouped = _group_sections_by_document(sections)

    # Precompute window -> source_section_ids lookup for fixed-size chunks.
    fixed_lookup: dict[tuple[str, int], list[str]] = {}
    if any(c.chunking_strategy != STRATEGY_SECTION_BASED for c in chunks):
        for doc_id, doc_sections in grouped.items():
            windows = _build_fixed_windows_for_doc(
                doc_sections, chunk_size=chunk_size, overlap=overlap
            )
            for idx, (_, _, _, _, source_ids) in enumerate(windows):
                fixed_lookup[(doc_id, idx)] = source_ids

    per_chunk: list[dict[str, object]] = []
    mixed_count = 0

    for chunk in chunks:
        if chunk.chunking_strategy == STRATEGY_SECTION_BASED:
            source_ids = [chunk.section_id] if chunk.section_id else []
        else:
            key = (chunk.document_id, chunk.chunk_index)
            if key not in fixed_lookup:
                raise ValueError(
                    f"Unable to map fixed-size chunk '{chunk.chunk_id}' back to sections "
                    f"(check chunk_size={chunk_size}, overlap={overlap})."
                )
            source_ids = list(fixed_lookup[key])

        is_mixed = len(source_ids) > 1
        if is_mixed:
            mixed_count += 1

        per_chunk.append(
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "primary_section_id": chunk.section_id,
                "source_section_ids": source_ids,
                "section_count": len(source_ids),
                "is_mixed": is_mixed,
            }
        )

    total = len(chunks)
    return {
        "total_chunks": total,
        "single_section_chunks": total - mixed_count,
        "mixed_section_chunks": mixed_count,
        "mixing_rate": (mixed_count / total) if total else 0.0,
        "per_chunk": per_chunk,
    }
