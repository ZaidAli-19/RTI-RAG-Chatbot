"""Page-by-page PDF text extraction and cleanup utilities."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader

_WATERMARK_RE = re.compile(r"^\s*india\s*code\s*$", re.IGNORECASE)
_STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*\d{1,4}\s*$")
_ARRANGEMENT_HEADER_RE = re.compile(
    r"^\s*ARRANGEMENT\s+OF\s+SECTIONS\s*$", re.IGNORECASE
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_ENGLISH_NOTIFICATION_START_RE = re.compile(
    r"^\s*MINISTRY\s+OF\s+[A-Z]", re.IGNORECASE
)
_GAZETTE_NOISE_RE = re.compile(
    r"^\s*(?:"
    r"(?:\d+\s+)?THE\s+GAZETTE\s+OF\s+INDIA\s*:\s*EXTRAORDINARY\b.*"
    r"|\[PART\s+[IVX1]+\s*[—–-]\s*Sec\.?\s*3\(i\)\].*"
    r"|\[भाग\s+[IIIVX\d]+.*"
    r"|3\(i\)\]\s*%RR\s*:.*"
    r"|\d{3,5}\s+GI/\d{4}\s*\(\d+\)\s*$"
    r"|Uploaded\s+by\s+Dte\.\s*of\s*Printing\b.*"
    r"|and\s+Published\s+by\s+the\s+Controller\s+of\s+Publications\b.*"
    r"|'g\s+q8\s+6-112--2\s*$"
    r")",
    re.IGNORECASE,
)
_FOOTNOTE_START_RE = re.compile(
    r"^\s*\d+\.\s+(?:"
    r"(?:Subs|Ins|Omitted|Added|Substituted|Inserted|Renumbered|Rep|Read)\b"
    r"|The\s+(?:words|word|figures|brackets|clause|sub-section|section|proviso)\b"
    r"|Serial\s+Number\b"
    r"|Vide\s+(?:notification|S\.O\.|G\.S\.R\.)\b"
    r"|\d{1,2}(?:st|nd|rd|th)\s+[A-Z][a-z]+,?\s+\d{4}\s*[.—–-]"
    r")",
    re.IGNORECASE,
)
_NUMBERED_ITEM_RE = re.compile(r"^\s*\d+\.\s+")
_STRUCTURAL_LINE_RE = re.compile(
    r"^\s*(?:"
    r"CHAPTER\s+[IVXLC\d]+"
    r"|THE\s+(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|\w+)\s+SCHEDULE"
    r"|STATEMENT\s+OF\s+OBJECTS\s+AND\s+REASONS"
    r"|\d+[A-Z]?\.\s+"
    r"|(?:SECTION|Section)\s+\d+"
    r"|\(\d+[A-Z]?\)"
    r"|\([a-z]{1,2}\)"
    r"|\([ivx]+\)"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PageText:
    """Extracted text for a single 1-based PDF page."""

    page_number: int
    text: str


def _normalize_whitespace_line(line: str) -> str:
    """Normalize non-breaking spaces and trailing whitespace on a line."""
    return re.sub(r"[ \t]+", " ", line.replace("\xa0", " ")).strip()


def _detect_repeated_edge_lines(raw_pages: list[str], *, min_occurrences: int = 3) -> set[str]:
    """Find short non-structural lines repeating at top/bottom across pages."""
    if len(raw_pages) < min_occurrences:
        return set()

    edge_counter: Counter[str] = Counter()
    for raw in raw_pages:
        lines = [_normalize_whitespace_line(ln) for ln in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        non_empty = [ln for ln in lines if ln]
        if not non_empty:
            continue

        candidates: list[str] = []
        # Skip line 0 if it's just a page number; also check line 1.
        for ln in non_empty[:2]:
            if not _STANDALONE_PAGE_NUM_RE.match(ln):
                candidates.append(ln)
                break
        # Check last two lines for repeating watermarks/footers.
        for ln in reversed(non_empty[-2:]):
            if not _STANDALONE_PAGE_NUM_RE.match(ln):
                candidates.append(ln)
                break

        for cand in set(candidates):
            if (
                len(cand) <= 120
                and not _STRUCTURAL_LINE_RE.match(cand)
                and not _WATERMARK_RE.match(cand)
            ):
                edge_counter[cand.casefold()] += 1

    return {line for line, count in edge_counter.items() if count >= min_occurrences}


def _strip_trailing_footnotes(lines: list[str]) -> list[str]:
    """Strip bottom-of-page amendment/commencement footnote blocks cleanly.

    Only strips a trailing block after the last blank line if its first line
    matches a strict footnote pattern and every numbered entry in that trailing
    block is also a footnote (never strips Schedule lists or body clauses).
    """
    if not lines:
        return lines

    # Walk backward to find the start of the last contiguous block separated by blank lines.
    idx = len(lines) - 1
    while idx >= 0 and not lines[idx]:
        idx -= 1
    if idx < 0:
        return lines

    block_end = idx + 1
    # Check candidate footnote block starts going backward over blank-line boundaries.
    scan = idx
    while scan >= 0:
        if not lines[scan]:
            candidate = lines[scan + 1 : block_end]
            if _is_footnote_block(candidate):
                return lines[:scan]
            # Stop searching once we encounter a clearly non-footnote numbered section body.
            if any(re.match(r"^\(\d+[A-Z]?\)", ln) for ln in candidate):
                break
            block_end = scan
        scan -= 1

    return lines


def _is_footnote_block(block: list[str]) -> bool:
    """Return True when every numbered entry in a block looks like a statute footnote."""
    non_empty = [ln for ln in block if ln]
    if not non_empty or not _FOOTNOTE_START_RE.match(non_empty[0]):
        return False

    saw_item = False
    for ln in non_empty:
        if _NUMBERED_ITEM_RE.match(ln):
            saw_item = True
            if not _FOOTNOTE_START_RE.match(ln):
                return False
    return saw_item


def assert_no_devanagari(text: str, *, label: str = "text") -> None:
    """Raise ValueError if any Hindi Devanagari character remains in extracted text."""
    match = _DEVANAGARI_RE.search(text)
    if match:
        snippet = text[max(0, match.start() - 20) : match.end() + 20].replace("\n", " ")
        raise ValueError(
            f"Unexpected Devanagari text detected in {label}: {snippet!r}"
        )


def _filter_english_lines(lines: list[str]) -> list[str]:
    """Filter bilingual Gazette PDF pages down to clean English lines only.

    - Hindi-only pages (Devanagari dominates with no `MINISTRY OF ...` header)
      are dropped completely so stray Hindi-side numbers never leak through.
    - Hindi -> English transition pages slice starting at `MINISTRY OF ...`.
    - English -> Hindi transition pages truncate at the first Devanagari line
      after English content begins.
    - Any remaining Devanagari-bearing line is dropped as a final safety net.
    """
    if not any(_DEVANAGARI_RE.search(ln) for ln in lines):
        return lines

    # Check for a Hindi -> English notification boundary.
    eng_start_idx: int | None = None
    for idx, ln in enumerate(lines):
        if _ENGLISH_NOTIFICATION_START_RE.match(ln):
            eng_start_idx = idx
            break

    if eng_start_idx is not None:
        # Keep only from the English ministry header onward.
        lines = lines[eng_start_idx:]
        # If another Hindi notification starts later on the same page, truncate it.
        for idx, ln in enumerate(lines):
            if _DEVANAGARI_RE.search(ln):
                lines = lines[:idx]
                break
    else:
        dev_count = sum(len(_DEVANAGARI_RE.findall(ln)) for ln in lines)
        lat_count = sum(len(_LATIN_RE.findall(ln)) for ln in lines)
        # Drop Hindi-dominant pages completely (prevents stray digits/brackets leaking).
        if dev_count >= lat_count:
            return []
        # English -> Hindi transition page: keep English prefix up to first Devanagari line.
        for idx, ln in enumerate(lines):
            if _DEVANAGARI_RE.search(ln):
                lines = lines[:idx]
                break

    return [ln for ln in lines if not _DEVANAGARI_RE.search(ln)]


def clean_page_text(
    raw_text: str,
    page_number: int,
    *,
    repeated_headers: set[str] | None = None,
    english_only: bool = True,
) -> str:
    """Clean recurring PDF noise from one page while preserving legal text.

    Removes standalone page numbers, trailing India Code watermarks, Gazette
    running headers/printer footers, optional bilingual Hindi blocks, repeating
    edge headers/footers, and bottom-of-page amendment footnotes without altering
    statutory deadlines, fees, subsection markers, or bracketed text.
    """
    headers_cf = repeated_headers or set()
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = [_normalize_whitespace_line(ln) for ln in normalized.split("\n")]

    # Drop Gazette running headers/printer footers first so bilingual headers
    # (e.g., `[भाग II—खण् ड 3(i)]`) don't trigger English-page truncation.
    raw_lines = [ln for ln in raw_lines if not _GAZETTE_NOISE_RE.match(ln)]

    if english_only:
        raw_lines = _filter_english_lines(raw_lines)
        if not raw_lines:
            return ""

    # Drop leading blank lines and standalone page number on line 1.
    while raw_lines and not raw_lines[0]:
        raw_lines.pop(0)
    if raw_lines and (
        raw_lines[0] == str(page_number) or _STANDALONE_PAGE_NUM_RE.match(raw_lines[0])
    ):
        raw_lines.pop(0)

    # Drop trailing blank lines, IndiaCode watermark, and standalone page numbers.
    while raw_lines and (
        not raw_lines[-1]
        or _WATERMARK_RE.match(raw_lines[-1])
        or raw_lines[-1] == str(page_number)
    ):
        raw_lines.pop()

    # Strip repeated running header/footer lines at page edges.
    while raw_lines and (not raw_lines[0] or raw_lines[0].casefold() in headers_cf):
        raw_lines.pop(0)
    while raw_lines and (
        not raw_lines[-1]
        or raw_lines[-1].casefold() in headers_cf
        or _WATERMARK_RE.match(raw_lines[-1])
    ):
        raw_lines.pop()

    # Strip bottom-of-page footnote block (if present and unambiguously footnotes).
    raw_lines = _strip_trailing_footnotes(raw_lines)

    # Remove inline recurring header/footer noise only for exact watermark/header lines.
    cleaned: list[str] = []
    for ln in raw_lines:
        if _WATERMARK_RE.match(ln):
            continue
        if _ARRANGEMENT_HEADER_RE.match(ln):
            cleaned.append("ARRANGEMENT OF SECTIONS")
            continue
        if ln.casefold() in headers_cf:
            continue
        cleaned.append(ln)

    # Collapse consecutive blank lines to a single blank line and trim edges.
    collapsed: list[str] = []
    prev_blank = True
    for ln in cleaned:
        if not ln:
            if not prev_blank:
                collapsed.append("")
            prev_blank = True
        else:
            collapsed.append(ln)
            prev_blank = False
    while collapsed and not collapsed[-1]:
        collapsed.pop()

    return "\n".join(collapsed)


def extract_pdf_pages(
    pdf_path: Path | str,
    *,
    reader: Any = None,
    english_only: bool = True,
) -> list[PageText]:
    """Extract cleaned 1-based page text from a PDF file.

    Args:
        pdf_path: Path to the source PDF on disk.
        reader: Optional pre-built PDF reader object (used for offline testing).
        english_only: When True, strips Devanagari/Hindi blocks from bilingual
            Gazette PDFs so only English text is returned.

    Returns:
        Ordered list of `PageText` entries with 1-based `page_number`.

    Raises:
        FileNotFoundError: If `pdf_path` does not exist and no `reader` is injected.
        ValueError: If the PDF is encrypted or yields zero extractable text.
    """
    if reader is None:
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: '{path}'.")
        pdf_reader = PdfReader(str(path))
    else:
        path = Path(pdf_path)
        pdf_reader = reader

    if getattr(pdf_reader, "is_encrypted", False):
        raise ValueError(
            f"PDF '{path}' is encrypted and cannot be extracted without decryption."
        )

    raw_pages = [(page.extract_text() or "") for page in pdf_reader.pages]
    if not raw_pages:
        raise ValueError(f"PDF '{path}' contains zero pages.")

    repeated_headers = _detect_repeated_edge_lines(raw_pages)
    pages: list[PageText] = []
    total_chars = 0

    for idx, raw_text in enumerate(raw_pages, start=1):
        cleaned = clean_page_text(
            raw_text,
            idx,
            repeated_headers=repeated_headers,
            english_only=english_only,
        )
        total_chars += len(cleaned.strip())
        pages.append(PageText(page_number=idx, text=cleaned))

    if total_chars == 0:
        raise ValueError(
            f"PDF '{path}' yielded zero extractable text (may be scanned/image-only and require OCR)."
        )

    return pages
