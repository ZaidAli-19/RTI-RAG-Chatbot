"""Orchestrator converting `RetrievalResponse` into grounded `GeneratedAnswer`."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Optional, Sequence

from src.llm.gemini_client import DEFAULT_TEMPERATURE, GeminiClient
from src.llm.history import normalize_conversation_history
from src.llm.guardrails import (
    GuardrailResult,
    check_dispute_outcome_query,
    check_prompt_injection,
    format_unverified_number_warning,
    get_refusal_message_for_language,
    is_not_found_response,
    verify_grounded_numbers,
)
from src.llm.models import (
    CitationInfo,
    GUARDRAIL_FLAG_INSUFFICIENT_CONTEXT,
    GUARDRAIL_FLAG_LOW_SIMILARITY,
    GUARDRAIL_FLAG_UNVERIFIED_NUMBER,
    GeneratedAnswer,
    HINDI_DISCLAIMER_NOTE,
    HINDI_NOT_FOUND_MESSAGE,
    MANDATORY_DISCLAIMER,
    NOT_FOUND_MESSAGE,
    REFUSAL_REASON_INSUFFICIENT_CONTEXT,
    REFUSAL_REASON_LOW_SIMILARITY,
    format_citation_date,
    format_section_label,
    validate_language,
)
from src.llm.prompts import build_system_instruction, build_user_prompt
from src.retrieval.models import RetrievalResponse, RetrievedChunk

_DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Inline statutory references used for deterministic citation relevance filtering.
_SECTION_MENTION_RE = re.compile(
    r"\b(?:Section|Sec\.?|Rule|Regulation)\s+(\d+[A-Za-z]?(?:-\d+)?)(?:\s*\([^)]+\))?",
    re.IGNORECASE,
)
_HINDI_SECTION_MENTION_RE = re.compile(
    r"(?:^|[\s,?.!।;:'\"()\[\]-])(धारा|नियम)\s+([0-9०-९]+[A-Za-z]?)(?:\s*\([^)]+\))?"
)
_SCHEDULE_MENTION_RE = re.compile(r"\b(Schedule[\s-]*[IVX0-9]+)\b", re.IGNORECASE)

# Markdown-aware disclaimer matching (plain, *italic*, _italic_, **bold**, __bold__).
_EN_DISCLAIMER_INLINE_RE = re.compile(
    r"(?:^|\n|\s)(?:[-*—]\s*)?(?:[*_]{1,2}\s*)?"
    + re.escape(MANDATORY_DISCLAIMER)
    + r"\.?(?:\s*[*_]{1,2})?(?=$|\n|\s|[.;।])",
    re.IGNORECASE,
)
_HI_DISCLAIMER_INLINE_RE = re.compile(
    r"(?:^|\n|\s)(?:[-*—]\s*)?(?:[*_]{1,2}\s*)?"
    + re.escape(HINDI_DISCLAIMER_NOTE)
    + r"(?:\s*[*_]{1,2})?(?=$|\n|\s)"
)


def _normalize_ref_key(label: Optional[str]) -> Optional[str]:
    """Normalize a statutory label (e.g., `'Section 6(1)'` -> `'section 6'`)."""
    formatted = format_section_label(label)
    if formatted is None:
        return None
    normalized = formatted.translate(_DEVANAGARI_TO_ASCII_DIGITS).strip().lower()
    # Strip trailing subsection clause like "(1)" or "(a)" for matching.
    normalized = re.sub(r"\s*\([^)]*\).*$", "", normalized).strip()
    # Normalize "Schedule I" / "Schedule-I" to "schedule-i".
    if normalized.startswith("schedule"):
        normalized = re.sub(r"^schedule[\s-]+", "schedule-", normalized)
    return normalized or None


def _extract_referenced_sections(text: str) -> set[str]:
    """Extract normalized section/rule/schedule keys referenced in `text`."""
    refs: set[str] = set()
    if not text:
        return refs

    for match in _SECTION_MENTION_RE.finditer(text):
        prefix = match.group(0).split()[0].lower().rstrip(".")
        kind = "rule" if prefix == "rule" else ("regulation" if prefix == "regulation" else "section")
        num = match.group(1).lower()
        refs.add(f"{kind} {num}")

    for match in _HINDI_SECTION_MENTION_RE.finditer(text):
        word = match.group(1)
        kind = "rule" if word == "नियम" else "section"
        num = match.group(2).translate(_DEVANAGARI_TO_ASCII_DIGITS).lower()
        refs.add(f"{kind} {num}")

    for match in _SCHEDULE_MENTION_RE.finditer(text):
        sched = re.sub(r"^schedule[\s-]+", "schedule-", match.group(1).lower())
        refs.add(sched)

    return refs


def _select_relevant_chunks(
    chunks: Sequence[RetrievedChunk],
    answer_text: str,
) -> list[RetrievedChunk]:
    """Keep chunks whose section is cited in `answer_text`; fallback to top chunk."""
    if not chunks:
        return []
    referenced = _extract_referenced_sections(answer_text)
    if not referenced:
        return [chunks[0]]

    matched: list[RetrievedChunk] = []
    for chunk in chunks:
        key = _normalize_ref_key(chunk.section_number)
        if key is not None and key in referenced:
            matched.append(chunk)

    return matched if matched else [chunks[0]]


def _extract_citations(chunks: Sequence[RetrievedChunk]) -> list[CitationInfo]:
    """Build deduplicated, page-merged `CitationInfo` objects from chunk metadata."""
    citations: list[CitationInfo] = []
    by_key: dict[tuple[str, Optional[str], Optional[str], str], CitationInfo] = {}
    for chunk in chunks:
        citation = CitationInfo(
            document_title=chunk.document_title,
            source_url=chunk.source_url,
            document_date=chunk.document_date,
            section_number=chunk.section_number,
            section_title=chunk.section_title,
            page_number=chunk.page_number,
            act_year=chunk.act_year,
        )
        key = citation.dedup_key()
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = citation
            citations.append(citation)
        else:
            if citation.page_numbers:
                merged = sorted(set(existing.page_numbers) | set(citation.page_numbers))
                existing.page_numbers = merged
                if existing.page_number is None:
                    existing.page_number = merged[0]
            if existing.act_year is None and citation.act_year is not None:
                existing.act_year = citation.act_year
            if existing.section_title is None and citation.section_title is not None:
                existing.section_title = citation.section_title
    return citations


def _extract_passages_and_labels(
    chunks: Sequence[RetrievedChunk],
    *,
    language: str = "en",
) -> tuple[list[str], list[str]]:
    """Extract deduplicated verbatim passages paired with exact source labels."""
    passages: list[str] = []
    labels: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.content in seen:
            continue
        seen.add(chunk.content)
        passages.append(chunk.content)
        section_label = format_section_label(chunk.section_number)
        meta_bits = [bit for bit in (section_label, chunk.document_title) if bit]
        date_str = format_citation_date(
            chunk.document_date, chunk.act_year, language=language
        )
        details = [date_str]
        if chunk.page_number is not None:
            details.append(f"p. {chunk.page_number}")
        labels.append(f"{', '.join(meta_bits)} ({', '.join(details)})")
    return passages, labels


def _extract_source_passages(chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Extract deduplicated verbatim passage strings while preserving rank order."""
    passages, _ = _extract_passages_and_labels(chunks)
    return passages


def strip_disclaimer_occurrences(text: str) -> str:
    """Remove plain or Markdown-wrapped mandatory disclaimers anywhere in `text`."""
    cleaned = text
    while True:
        updated = _EN_DISCLAIMER_INLINE_RE.sub("", cleaned)
        updated = _HI_DISCLAIMER_INLINE_RE.sub("", updated)
        updated = re.sub(r"[ \t]+\n", "\n", updated)
        updated = re.sub(r"\n{3,}", "\n\n", updated).strip()
        if updated == cleaned:
            return cleaned
        cleaned = updated


def _strip_trailing_disclaimers(text: str) -> str:
    """Remove mandatory disclaimers before re-appending canonically at the end."""
    return strip_disclaimer_occurrences(text)


def _build_sources_block(citations: Sequence[CitationInfo], language: str) -> str:
    """Format a deterministic summary of cited sections and document dates."""
    if not citations:
        return ""
    header = "स्रोत / Sources:" if language == "hi" else "Sources:"
    lines = [header] + [
        f"- {citation.format_line(language=language)}" for citation in citations
    ]
    return "\n".join(lines)


def _finalize_answer_text(
    raw_text: str,
    citations: Sequence[CitationInfo],
    language: str,
    *,
    warning_note: Optional[str] = None,
) -> str:
    """Ensure cited sources, optional guardrail warning, and disclaimer appear cleanly once."""
    body = strip_disclaimer_occurrences(raw_text)
    parts: list[str] = [body] if body else []

    if citations:
        sources_block = _build_sources_block(citations, language)
        # Avoid appending a duplicate Sources block if already present verbatim.
        if sources_block not in body:
            parts.append(sources_block)

    if warning_note:
        parts.append(warning_note)

    if language == "hi":
        parts.append(HINDI_DISCLAIMER_NOTE)

    parts.append(MANDATORY_DISCLAIMER)
    return "\n\n".join(parts)


def _format_refusal_text(message: str, language: str) -> str:
    """Append the required closing disclaimer(s) to a refusal message."""
    if language == "hi":
        return f"{message}\n\n{HINDI_DISCLAIMER_NOTE}\n\n{MANDATORY_DISCLAIMER}"
    return f"{message}\n\n{MANDATORY_DISCLAIMER}"


def _build_guardrail_refusal_answer(
    query: str,
    guardrail_result: GuardrailResult,
    language: str,
) -> GeneratedAnswer:
    """Construct a refusal `GeneratedAnswer` from a pre-LLM safety guardrail."""
    message = get_refusal_message_for_language(guardrail_result, language)
    return GeneratedAnswer(
        answer=_format_refusal_text(message, language),
        language=language,
        citations=[],
        source_passages=[],
        is_refused=True,
        disclaimer=MANDATORY_DISCLAIMER,
        model=None,
        query=query,
        refusal_reason=guardrail_result.refusal_reason,
        unverified_numbers=[],
        guardrail_flags=list(guardrail_result.flags),
    )


def _build_insufficient_context_answer(
    query: str,
    language: str,
    *,
    model: Optional[str] = None,
) -> GeneratedAnswer:
    """Construct a normalized insufficient-context refusal after Gemini responds."""
    if language == "hi":
        message = f"{NOT_FOUND_MESSAGE} ({HINDI_NOT_FOUND_MESSAGE})"
    else:
        message = NOT_FOUND_MESSAGE
    return GeneratedAnswer(
        answer=_format_refusal_text(message, language),
        language=language,
        citations=[],
        source_passages=[],
        is_refused=True,
        disclaimer=MANDATORY_DISCLAIMER,
        model=model,
        query=query,
        refusal_reason=REFUSAL_REASON_INSUFFICIENT_CONTEXT,
        unverified_numbers=[],
        guardrail_flags=[GUARDRAIL_FLAG_INSUFFICIENT_CONTEXT],
    )


def _build_refusal_answer(
    retrieval_response: RetrievalResponse,
    language: str,
) -> GeneratedAnswer:
    """Construct a standardized refusal `GeneratedAnswer` without calling Gemini."""
    message = retrieval_response.refusal_message or NOT_FOUND_MESSAGE
    if NOT_FOUND_MESSAGE.lower() not in message.lower():
        message = f"{NOT_FOUND_MESSAGE}: {message}"

    if retrieval_response.is_refused:
        refusal_reason = REFUSAL_REASON_LOW_SIMILARITY
        guardrail_flags = [GUARDRAIL_FLAG_LOW_SIMILARITY]
    else:
        refusal_reason = REFUSAL_REASON_INSUFFICIENT_CONTEXT
        guardrail_flags = [GUARDRAIL_FLAG_INSUFFICIENT_CONTEXT]

    return GeneratedAnswer(
        answer=_format_refusal_text(message, language),
        language=language,
        citations=[],
        source_passages=[],
        is_refused=True,
        disclaimer=MANDATORY_DISCLAIMER,
        model=None,
        query=retrieval_response.query,
        refusal_reason=refusal_reason,
        unverified_numbers=[],
        guardrail_flags=guardrail_flags,
    )


class AnswerGenerator:
    """Generates grounded, cited, bilingual answers from `RetrievalResponse` objects."""

    def __init__(
        self,
        gemini_client: Any = None,
        *,
        default_language: str = "en",
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        self._gemini_client = gemini_client
        self.default_language = validate_language(default_language)
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not (0.0 <= float(temperature) <= 2.0)
        ):
            raise ValueError("'temperature' must be a finite float between 0.0 and 2.0.")
        self.temperature = float(temperature)

    def _get_client(self) -> Any:
        """Lazily initialize `GeminiClient` so refused queries need no API key."""
        if self._gemini_client is None:
            self._gemini_client = GeminiClient()
        return self._gemini_client

    def generate(
        self,
        retrieval_response: RetrievalResponse,
        *,
        language: Optional[str] = None,
        temperature: Optional[float] = None,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> GeneratedAnswer:
        """Generate a structured `GeneratedAnswer` or short-circuit on refusal."""
        resolved_language = (
            self.default_language if language is None else validate_language(language)
        )
        if temperature is None:
            resolved_temperature = self.temperature
        elif (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not (0.0 <= float(temperature) <= 2.0)
        ):
            raise ValueError("'temperature' must be a finite float between 0.0 and 2.0.")
        else:
            resolved_temperature = float(temperature)

        # Pre-LLM safety & scope guardrails (never forward obvious overrides/predictions).
        injection_check = check_prompt_injection(retrieval_response.query)
        if injection_check.triggered:
            return _build_guardrail_refusal_answer(
                retrieval_response.query, injection_check, resolved_language
            )

        outcome_check = check_dispute_outcome_query(retrieval_response.query)
        if outcome_check.triggered:
            return _build_guardrail_refusal_answer(
                retrieval_response.query, outcome_check, resolved_language
            )

        # Pre-LLM refusal short-circuit: never invoke Gemini on refused/empty results.
        if retrieval_response.is_refused or not retrieval_response.results:
            return _build_refusal_answer(retrieval_response, resolved_language)

        # Normalize optional session history (untrusted conversational context only).
        sanitized_history = normalize_conversation_history(history)

        chunks = retrieval_response.results

        system_instruction = build_system_instruction(resolved_language)
        user_prompt = build_user_prompt(
            retrieval_response.query,
            chunks,
            language=resolved_language,
            history=sanitized_history,
        )

        client = self._get_client()
        raw_text = client.generate(
            system_instruction,
            user_prompt,
            temperature=resolved_temperature,
        )
        model_name = getattr(client, "model", None)

        # Post-LLM insufficient-context refusal normalization.
        if is_not_found_response(raw_text):
            return _build_insufficient_context_answer(
                retrieval_response.query, resolved_language, model=model_name
            )

        # Keep citations/passages aligned with referenced sections (top-chunk fallback).
        relevant_chunks = _select_relevant_chunks(chunks, raw_text)
        citations = _extract_citations(relevant_chunks)
        source_passages, passage_labels = _extract_passages_and_labels(
            relevant_chunks, language=resolved_language
        )

        # Post-LLM numeric faithfulness check (transparent warning policy).
        numeric_check = verify_grounded_numbers(raw_text, chunks)
        unverified_numbers = list(numeric_check.unverified_numbers)
        guardrail_flags: list[str] = []
        warning_note: Optional[str] = None
        if not numeric_check.is_grounded:
            guardrail_flags.append(GUARDRAIL_FLAG_UNVERIFIED_NUMBER)
            warning_note = format_unverified_number_warning(
                unverified_numbers, resolved_language
            )

        final_answer = _finalize_answer_text(
            raw_text,
            citations,
            resolved_language,
            warning_note=warning_note,
        )

        return GeneratedAnswer(
            answer=final_answer,
            language=resolved_language,
            citations=citations,
            source_passages=source_passages,
            passage_labels=passage_labels,
            is_refused=False,
            disclaimer=MANDATORY_DISCLAIMER,
            model=model_name,
            query=retrieval_response.query,
            refusal_reason=None,
            unverified_numbers=unverified_numbers,
            guardrail_flags=guardrail_flags,
        )
