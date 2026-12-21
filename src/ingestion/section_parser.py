"""Statutory Act parser producing validated `LegalSection` records."""

from __future__ import annotations

import re
from typing import Optional

from src.ingestion.pdf_extractor import PageText, assert_no_devanagari
from src.models.legal_section import LegalSection

_ENACTING_FORMULA_RE = re.compile(r"BE\s+it\s+enacted\s+by\s+Parliament", re.IGNORECASE)
_RULES_ENACTING_RE = re.compile(r"makes?\s+the\s+following\s+rules", re.IGNORECASE)
_RULES_TITLE_RE = re.compile(
    r"may\s+be\s+called\s+the\s+(?:Consumer\s+Protection\s+)?\(([^)]+)\)\s*Rules",
    re.IGNORECASE,
)
_RULE_HEADING_RE = re.compile(
    r"^\s*([1-9]\d*|I)\.\s+([A-Z][^.:\n]{2,160}?)(?:\.\s*[—–:-]+|\s*[—–:-]+)\s*(.*)$"
)
_RULE_PREFIX_RE = re.compile(r"^\s*([1-9]\d*|I)\.\s+([A-Z].+)$")
_RULE_APPENDIX_RE = re.compile(
    r"^\s*(SCHEDULE\s*[-–]?\s*[IVX\d]+|FORMAT\s+OF\s+APPEAL)\s*$", re.IGNORECASE
)
_GAZETTE_SIGNATURE_RE = re.compile(
    r"^\s*(?:\[F\.\s*No\.|AMIT\s+MEHTA|ANUPAM\s+MISHRA|[A-Z][A-Z\s.]+,\s*Jt\.\s*Secy\.?)",
    re.IGNORECASE,
)
_ARRANGEMENT_RE = re.compile(r"^\s*ARRANGEMENT\s+OF\s+SECTIONS\s*$", re.IGNORECASE)
_CHAPTER_HEADING_RE = re.compile(r"^\s*CHAPTER\s+[IVXLC\d]+\b", re.IGNORECASE)
_OBJECTS_AND_REASONS_RE = re.compile(
    r"^\s*STATEMENT\s+OF\s+OBJECTS\s+AND\s+REASONS\s*$", re.IGNORECASE
)
_SCHEDULE_HEADING_RE = re.compile(
    r"^\s*(?:THE\s+)?(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH)\s+SCHEDULE\s*$",
    re.IGNORECASE,
)

# Section heading matchers (applied only at line start, never inside prose).
_DASH_SECTION_RE = re.compile(
    r"^\s*(\d+[A-Z]?)\.\s+(.+?)\.\s*[—–-]+\s*(.*)$"
)
_SUBSECTION_ONLY_RE = re.compile(
    r"^\s*(\d+[A-Z]?)\.\s*(\(\s*1\s*\).*)$"
)
_EXPLICIT_SECTION_RE = re.compile(
    r"^\s*(?:SECTION|Section)\s+(\d+[A-Z]?)\s*(?:[:.\-—–]+\s*(.*))?$"
)
_NUMBERED_PREFIX_RE = re.compile(r"^\s*(\d+[A-Z]?)\.\s+(.+)$")

# Footnote lines that mimic `N. Title.—` or `N. text`.
_FOOTNOTE_MIMIC_RE = re.compile(
    r"^\s*\d+\.\s+(?:"
    r"(?:Subs|Ins|Omitted|Added|Substituted|Inserted|Renumbered|Rep|Read)\b"
    r"|The\s+(?:words|word|figures|brackets|clause|sub-section|section|proviso)\b"
    r"|Serial\s+Number\b"
    r"|Vide\s+(?:notification|S\.O\.|G\.S\.R\.)\b"
    r"|\d{1,2}(?:st|nd|rd|th)\s+[A-Z][a-z]+,?\s+\d{4}\b"
    r")",
    re.IGNORECASE,
)

# Structural body markers that preserve a newline when joining hard-wrapped lines.
_PARAGRAPH_START_RE = re.compile(
    r"^(?:"
    r"\(\d+[A-Z]?\)"
    r"|\([a-z]{1,2}\)"
    r"|\([ivx]+\)"
    r"|Provided\s+(?:that|further|also)\b"
    r"|Explanation(?:\s+\d+)?\.?[—–-]"
    r"|Illustration[s]?\.?[—–-]"
    r")",
    re.IGNORECASE,
)

# Inline amendment markers in India Code PDFs.
_OMISSION_STARS_RE = re.compile(r"(?<![A-Za-z0-9])\d+\s*(?:\*\s*){3,}")
_BRACKET_FOOTNOTE_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9])\d+\s*(?=\[)")
_BRACKETED_NUMBERED_PREFIX_RE = re.compile(r"^\s*(?:\d+\s*)?\[\s*\d+[A-Z]?\.\s+")

_MAX_TITLE_WRAP_LINES = 3


def normalize_section_key(section_number: str) -> str:
    """Convert a display section number (e.g., `'Section 19A'`) to a slug key."""
    cleaned = section_number.strip().lower()
    if cleaned.startswith("section "):
        cleaned = "sec_" + cleaned[len("section ") :].strip()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return cleaned


def make_section_id(document_id: str, section_number: str) -> str:
    """Build a deterministic `section_id` from document ID and section number."""
    return f"{document_id}__{normalize_section_key(section_number)}"


def strip_amendment_markers(text: str) -> str:
    """Strip inline footnote markers (`1***`, `3[Text]`) while keeping `[Text]`."""
    cleaned = _OMISSION_STARS_RE.sub("", text)
    cleaned = _BRACKET_FOOTNOTE_DIGIT_RE.sub("", cleaned)
    # Clean stray double spaces left by removed omission stars (not newlines).
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    # Remove duplicate period left behind when e.g. `7. 2***.` becomes `7..`
    cleaned = re.sub(r"(?m)^(\d+)\.\.(?!\.)", r"\1.", cleaned)
    return cleaned.strip()


def _split_section_num_parts(raw_num: str) -> tuple[int, str]:
    """Split `'19A'` into `(19, 'A')` and `'6'` into `(6, '')`."""
    match = re.match(r"^(\d+)([A-Z]?)$", raw_num)
    if not match:
        raise ValueError(f"Invalid section number token: '{raw_num}'.")
    return int(match.group(1)), match.group(2)


def _is_valid_next_section(
    raw_num: str,
    last_base: Optional[int],
    seen_numbers: set[str],
) -> bool:
    """Allow monotonic statutory section progression including alphanumeric inserts."""
    if raw_num in seen_numbers:
        return False
    base, suffix = _split_section_num_parts(raw_num)
    if last_base is None:
        return True
    if suffix:
        # Allow e.g. 2 -> 2A, 18 -> 18A, 18A -> 18B, or 18 -> 19A.
        return base in {last_base, last_base + 1}
    # Allow exact next section (or tiny gap up to +5 for omitted/repealed sections).
    return last_base < base <= last_base + 5


def _pages_to_lines(pages: list[PageText]) -> list[tuple[int, str]]:
    """Flatten pages into `(page_number, line)` pairs."""
    pairs: list[tuple[int, str]] = []
    for page in pages:
        for line in page.text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            pairs.append((page.page_number, line.strip()))
    return pairs


def _find_body_start_index(lines: list[tuple[int, str]]) -> int:
    """Skip cover pages, amending-act lists, and Arrangement of Sections (TOC)."""
    for idx, (_, line) in enumerate(lines):
        if _ENACTING_FORMULA_RE.search(line):
            return idx + 1

    # Fallback for excerpts with an explicit Arrangement of Sections header.
    toc_idx: Optional[int] = None
    for idx, (_, line) in enumerate(lines):
        if _ARRANGEMENT_RE.match(line):
            toc_idx = idx
            break

    if toc_idx is not None:
        for idx in range(toc_idx + 1, len(lines)):
            _, line = lines[idx]
            if _CHAPTER_HEADING_RE.match(line):
                return idx
            # Look for an enacted section line containing em-dash + body text (not TOC page number).
            dash_match = _DASH_SECTION_RE.match(line)
            if dash_match and dash_match.group(3).strip():
                return idx
        return toc_idx + 1

    return 0


def _try_match_section_heading(
    lines: list[tuple[int, str]],
    index: int,
    last_base: Optional[int],
    seen_numbers: set[str],
) -> Optional[tuple[str, Optional[str], str, int]]:
    """Match a statutory section heading starting at `index`.

    Stitches up to `_MAX_TITLE_WRAP_LINES` consecutive lines to handle wrapped
    India Code marginal headings (e.g., CPA Sections 13, 21, 30, 44, 71, 90, 91, 95).

    Returns:
        `(raw_num, title, first_body_text, next_index)` or `None`.
    """
    _, first_line = lines[index]
    if not first_line or _FOOTNOTE_MIMIC_RE.match(first_line):
        return None

    # 1. Explicit "Section N" heading.
    explicit = _EXPLICIT_SECTION_RE.match(first_line)
    if explicit:
        raw_num = explicit.group(1)
        if not _is_valid_next_section(raw_num, last_base, seen_numbers):
            return None
        title = explicit.group(2).strip() if explicit.group(2) else None
        return raw_num, (title or None), "", index + 1

    # 2. Single-line `N. Title.—body`.
    dash = _DASH_SECTION_RE.match(first_line)
    if dash:
        raw_num, title, rest = dash.group(1), dash.group(2).strip(), dash.group(3).strip()
        if not _is_valid_next_section(raw_num, last_base, seen_numbers):
            return None
        # Reject TOC-like lines that end with a bare page number and no body text.
        if not rest and re.search(r"\b\d+$", title):
            return None
        return raw_num, (title or None), rest, index + 1

    # 3. Single-line `N. (1) body` with no marginal title.
    sub_only = _SUBSECTION_ONLY_RE.match(first_line)
    if sub_only:
        raw_num, rest = sub_only.group(1), sub_only.group(2).strip()
        if not _is_valid_next_section(raw_num, last_base, seen_numbers):
            return None
        return raw_num, None, rest, index + 1

    # 4. Multi-line wrapped title: `N. Start of title \n continuation.—body`.
    prefix = _NUMBERED_PREFIX_RE.match(first_line)
    if not prefix:
        return None
    raw_num = prefix.group(1)
    if not _is_valid_next_section(raw_num, last_base, seen_numbers):
        return None

    # Guard: don't stitch across subsection markers or already-terminated sentences.
    if first_line.endswith(".") or _PARAGRAPH_START_RE.match(prefix.group(2)):
        return None

    combined = first_line
    for offset in range(1, _MAX_TITLE_WRAP_LINES):
        next_idx = index + offset
        if next_idx >= len(lines):
            break
        _, next_line = lines[next_idx]
        if not next_line or _CHAPTER_HEADING_RE.match(next_line) or _SCHEDULE_HEADING_RE.match(next_line):
            break
        if _NUMBERED_PREFIX_RE.match(next_line) or _EXPLICIT_SECTION_RE.match(next_line):
            break
        combined = f"{combined} {next_line}"
        stitched = _DASH_SECTION_RE.match(combined)
        if stitched:
            title = stitched.group(2).strip()
            rest = stitched.group(3).strip()
            return raw_num, (title or None), rest, next_idx + 1

    return None


def _is_chapter_title_line(line: str) -> bool:
    """Detect all-caps chapter title lines immediately following `CHAPTER X`."""
    if not line or len(line) > 120:
        return False
    # Exclude lines with lowercase letters (prose or section titles).
    if re.search(r"[a-z]", line):
        return False
    return bool(re.search(r"[A-Z]", line))


def _format_body_lines(lines: list[str], *, preserve_list_lines: bool = False) -> str:
    """Rejoin hard-wrapped lines while preserving paragraphs and subsection markers."""
    paragraphs: list[str] = []
    current_lines: list[str] = []

    def _flush() -> None:
        if current_lines:
            paragraphs.append("\n".join(current_lines))
            current_lines.clear()

    for raw_line in lines:
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            _flush()
            continue

        if (
            not current_lines
            or _PARAGRAPH_START_RE.match(line)
            or (
                preserve_list_lines
                and (
                    _NUMBERED_PREFIX_RE.match(line)
                    or _BRACKETED_NUMBERED_PREFIX_RE.match(line)
                )
            )
        ):
            current_lines.append(line)
        else:
            current_lines[-1] = f"{current_lines[-1]} {line}"

    _flush()
    joined = "\n\n".join(paragraphs).strip()
    return strip_amendment_markers(joined)


def _finalize_section(
    *,
    document_id: str,
    section_number: str,
    section_title: Optional[str],
    body_lines: list[str],
    page_number: Optional[int],
    language: str,
    preserve_list_lines: bool = False,
) -> LegalSection:
    """Build a validated `LegalSection`, cleaning trailing chapter noise."""
    cleaned_lines = list(body_lines)
    # Trim trailing blank lines.
    while cleaned_lines and not cleaned_lines[-1].strip():
        cleaned_lines.pop()

    # Drop a trailing `CHAPTER ...` header + its all-caps subtitle if captured at the end.
    for cut_idx in range(max(0, len(cleaned_lines) - 4), len(cleaned_lines)):
        if _CHAPTER_HEADING_RE.match(cleaned_lines[cut_idx]):
            tail = cleaned_lines[cut_idx + 1 :]
            if all((not ln.strip() or _is_chapter_title_line(ln)) for ln in tail):
                cleaned_lines = cleaned_lines[:cut_idx]
                break

    content = _format_body_lines(cleaned_lines, preserve_list_lines=preserve_list_lines)
    if section_title:
        title = strip_amendment_markers(section_title)
        full_content = f"{section_number}. {title}.—{content}" if content else f"{section_number}. {title}"
    else:
        title = None
        full_content = content

    return LegalSection(
        section_id=make_section_id(document_id, section_number),
        document_id=document_id,
        section_number=section_number,
        section_title=title,
        content=full_content,
        page_number=page_number,
        language=language,
    )


def _validate_sections(sections: list[LegalSection], document_id: str) -> list[LegalSection]:
    """Ensure parsed sections are non-empty and have unique `section_id`s."""
    if not sections:
        raise ValueError(f"No sections could be parsed for document '{document_id}'.")

    seen_ids: set[str] = set()
    for section in sections:
        if section.section_id in seen_ids:
            raise ValueError(
                f"Duplicate section_id '{section.section_id}' detected in '{document_id}'."
            )
        seen_ids.add(section.section_id)
    return sections


def parse_act_pages(
    pages: list[PageText],
    *,
    document_id: str,
    language: str,
) -> list[LegalSection]:
    """Parse statutory Act pages into ordered, validated `LegalSection` objects.

    Skips cover/TOC/Arrangement of Sections front matter, stops before
    `STATEMENT OF OBJECTS AND REASONS`, and parses Schedules (e.g., First
    Schedule, Second Schedule) separately from numbered sections.
    """
    lines = _pages_to_lines(pages)
    if not lines:
        raise ValueError(f"Document '{document_id}' has no text lines to parse.")

    start_idx = _find_body_start_index(lines)
    sections: list[LegalSection] = []

    current_num: Optional[str] = None
    current_title: Optional[str] = None
    current_page: Optional[int] = None
    current_body: list[str] = []

    last_base: Optional[int] = None
    seen_numbers: set[str] = set()

    schedule_mode = False
    schedule_name: Optional[str] = None
    schedule_title: Optional[str] = None
    schedule_page: Optional[int] = None
    schedule_body: list[str] = []

    def _flush_statutory() -> None:
        nonlocal current_num, current_title, current_page, current_body
        if current_num is not None:
            sections.append(
                _finalize_section(
                    document_id=document_id,
                    section_number=f"Section {current_num}",
                    section_title=current_title,
                    body_lines=current_body,
                    page_number=current_page,
                    language=language,
                )
            )
            current_num = None
            current_title = None
            current_page = None
            current_body = []

    def _flush_schedule() -> None:
        nonlocal schedule_name, schedule_title, schedule_page, schedule_body
        if schedule_name is not None:
            sections.append(
                _finalize_section(
                    document_id=document_id,
                    section_number=schedule_name,
                    section_title=schedule_title,
                    body_lines=schedule_body,
                    page_number=schedule_page,
                    language=language,
                    preserve_list_lines=True,
                )
            )
            schedule_name = None
            schedule_title = None
            schedule_page = None
            schedule_body = []

    idx = start_idx
    skip_chapter_subtitle = False
    while idx < len(lines):
        page_num, line = lines[idx]

        # Stop before non-enacted Statement of Objects and Reasons.
        if _OBJECTS_AND_REASONS_RE.match(line):
            break

        # Detect start of Schedules (only once statutory sections have begun).
        sched_match = _SCHEDULE_HEADING_RE.match(line)
        if sched_match and (current_num is not None or sections):
            _flush_statutory()
            _flush_schedule()
            schedule_mode = True
            ordinal = sched_match.group(1).title()
            schedule_name = f"{ordinal} Schedule"
            schedule_page = page_num
            schedule_title = None
            schedule_body = []
            idx += 1
            # Capture optional `[See section ...]` or all-caps title lines immediately after heading.
            title_parts: list[str] = []
            while idx < len(lines) and len(title_parts) < 3:
                _, cand = lines[idx]
                if not cand:
                    idx += 1
                    continue
                if re.match(r"^[\[(]See\s+section", cand, re.IGNORECASE):
                    schedule_body.append(cand)
                    idx += 1
                    continue
                if _is_chapter_title_line(cand) and not _NUMBERED_PREFIX_RE.match(cand):
                    title_parts.append(cand.title())
                    idx += 1
                    continue
                break
            if title_parts:
                schedule_title = " ".join(title_parts)
            continue

        if schedule_mode:
            schedule_body.append(line)
            idx += 1
            continue

        # Skip standalone Chapter headings and their immediate all-caps subtitles.
        if _CHAPTER_HEADING_RE.match(line):
            skip_chapter_subtitle = True
            idx += 1
            continue
        if skip_chapter_subtitle:
            if not line:
                idx += 1
                continue
            if _is_chapter_title_line(line) and not _NUMBERED_PREFIX_RE.match(line):
                idx += 1
                continue
            skip_chapter_subtitle = False

        # Try matching a new statutory section heading.
        matched = _try_match_section_heading(lines, idx, last_base, seen_numbers)
        if matched is not None:
            raw_num, title, first_body, next_idx = matched
            _flush_statutory()
            current_num = raw_num
            current_title = title
            current_page = page_num
            current_body = [first_body] if first_body else []
            base_num, _ = _split_section_num_parts(raw_num)
            last_base = base_num
            seen_numbers.add(raw_num)
            idx = next_idx
            continue

        if current_num is not None:
            current_body.append(line)
        idx += 1

    _flush_statutory()
    _flush_schedule()
    return _validate_sections(sections, document_id)


def _format_rule_label(raw_num: int, prefix: Optional[str]) -> str:
    """Format a rule label like `'Rule 7'` or `'General Rules - Rule 5'`."""
    if prefix:
        return f"{prefix} - Rule {raw_num}"
    return f"Rule {raw_num}"


def _extract_rule_prefix(text: str) -> Optional[str]:
    """Extract a short label like `'General Rules'` from `'called the ... (General) Rules'`."""
    match = _RULES_TITLE_RE.search(text)
    if match:
        short = re.sub(r"\s+", " ", match.group(1)).strip().title()
        return f"{short} Rules"
    return None


def parse_rules_pages(
    pages: list[PageText],
    *,
    document_id: str,
    language: str,
) -> list[LegalSection]:
    """Parse Indian Gazette Rules PDFs into validated `LegalSection` objects.

    Handles OCR `I.` for Rule 1, trailing Gazette signatures, `SCHEDULE-I` /
    `FORMAT OF APPEAL` appendices, and multi-notification Gazette PDFs where
    rule numbering restarts at Rule 1 (e.g., Commissions Rules 2020 followed by
    General Rules 2020).
    """
    lines = _pages_to_lines(pages)
    if not lines:
        raise ValueError(f"Document '{document_id}' has no text lines to parse.")

    # Skip preamble up to `makes the following rules` when present.
    start_idx = 0
    for idx, (_, ln) in enumerate(lines):
        if _RULES_ENACTING_RE.search(ln):
            start_idx = idx + 1
            break

    sections: list[LegalSection] = []
    current_num: Optional[int] = None
    current_title: Optional[str] = None
    current_page: Optional[int] = None
    current_body: list[str] = []
    current_prefix: Optional[str] = None

    appendix_name: Optional[str] = None
    appendix_page: Optional[int] = None
    appendix_body: list[str] = []

    last_num: Optional[int] = None
    seen_labels: set[str] = set()
    notification_count = 0

    def _flush_rule() -> None:
        nonlocal current_num, current_title, current_page, current_body
        if current_num is not None:
            label = _format_rule_label(current_num, current_prefix)
            # Strip trailing Gazette signature / file-number lines.
            while current_body and (
                not current_body[-1].strip()
                or _GAZETTE_SIGNATURE_RE.match(current_body[-1])
            ):
                current_body.pop()
            sec = _finalize_section(
                document_id=document_id,
                section_number=label,
                section_title=current_title,
                body_lines=current_body,
                page_number=current_page,
                language=language,
                preserve_list_lines=True,
            )
            if language.lower() == "en":
                assert_no_devanagari(sec.content, label=sec.section_id)
                if sec.section_title:
                    assert_no_devanagari(sec.section_title, label=sec.section_id)
            sections.append(sec)
            seen_labels.add(label)
            current_num = None
            current_title = None
            current_page = None
            current_body = []

    def _flush_appendix() -> None:
        nonlocal appendix_name, appendix_page, appendix_body
        if appendix_name is not None:
            while appendix_body and (
                not appendix_body[-1].strip()
                or _GAZETTE_SIGNATURE_RE.match(appendix_body[-1])
            ):
                appendix_body.pop()
            sec = _finalize_section(
                document_id=document_id,
                section_number=appendix_name,
                section_title=None,
                body_lines=appendix_body,
                page_number=appendix_page,
                language=language,
                preserve_list_lines=True,
            )
            if language.lower() == "en":
                assert_no_devanagari(sec.content, label=sec.section_id)
            sections.append(sec)
            appendix_name = None
            appendix_page = None
            appendix_body = []

    idx = start_idx
    while idx < len(lines):
        page_num, line = lines[idx]

        # Skip stray Gazette file-number / signature lines between blocks.
        if _GAZETTE_SIGNATURE_RE.match(line):
            idx += 1
            continue

        # Detect start of a rule (including wrapped 2-3 line titles like Rule 10)
        # or restart of a second notification inside the same Gazette PDF.
        rule_match = _RULE_HEADING_RE.match(line)
        matched_next_idx = idx + 1
        if rule_match is None:
            prefix_match = _RULE_PREFIX_RE.match(line)
            if prefix_match and not line.endswith("."):
                combined = line
                for offset in range(1, _MAX_TITLE_WRAP_LINES):
                    cand_idx = idx + offset
                    if cand_idx >= len(lines):
                        break
                    _, cand_line = lines[cand_idx]
                    if not cand_line or _RULE_PREFIX_RE.match(cand_line):
                        break
                    combined = f"{combined} {cand_line}"
                    stitched = _RULE_HEADING_RE.match(combined)
                    if stitched:
                        rule_match = stitched
                        matched_next_idx = cand_idx + 1
                        break

        if rule_match:
            raw_token = rule_match.group(1)
            rule_num = 1 if raw_token == "I" else int(raw_token)
            rule_title = rule_match.group(2).strip()
            rest = rule_match.group(3).strip()

            is_restart = (
                rule_num == 1
                and last_num is not None
                and last_num >= 2
                and "short title" in rule_title.lower()
            )
            is_valid_next = (
                last_num is None
                or (last_num < rule_num <= last_num + 3 and appendix_name is None)
                or is_restart
            )

            if is_valid_next:
                _flush_rule()
                _flush_appendix()
                if is_restart:
                    notification_count += 1
                    # Peek ahead a few lines to read the new notification's short title.
                    peek = " ".join(
                        lines[j][1] for j in range(idx, min(idx + 5, len(lines)))
                    )
                    current_prefix = _extract_rule_prefix(peek) or f"Part {notification_count + 1}"
                current_num = rule_num
                current_title = rule_title
                current_page = page_num
                current_body = [rest] if rest else []
                last_num = rule_num
                idx = matched_next_idx
                continue

        # Detect appendices like `SCHEDULE-I` or `FORMAT OF APPEAL`.
        app_match = _RULE_APPENDIX_RE.match(line)
        if app_match and (current_num is not None or sections):
            _flush_rule()
            _flush_appendix()
            raw_app = re.sub(r"\s+", " ", app_match.group(1)).strip()
            appendix_name = raw_app.title().replace("-I", "-I").replace("Of", "of")
            appendix_page = page_num
            appendix_body = []
            idx += 1
            continue

        if appendix_name is not None:
            appendix_body.append(line)
        elif current_num is not None:
            current_body.append(line)
        idx += 1

    _flush_rule()
    _flush_appendix()
    return _validate_sections(sections, document_id)
