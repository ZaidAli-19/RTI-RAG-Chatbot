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
    validate_language,
)
from src.llm.prompts import build_system_instruction, build_user_prompt
from src.retrieval.models import RetrievalResponse, RetrievedChunk

_TRAILING_DISCLAIMER_RE = re.compile(
    r"(?:\s*[-*—]?\s*" + re.escape(MANDATORY_DISCLAIMER) + r"\.?\s*)+$",
    re.IGNORECASE,
)
_TRAILING_HINDI_DISCLAIMER_RE = re.compile(
    r"(?:\s*[-*—]?\s*" + re.escape(HINDI_DISCLAIMER_NOTE) + r"\s*)+$"
)


def _extract_citations(chunks: Sequence[RetrievedChunk]) -> list[CitationInfo]:
    """Build deduplicated `CitationInfo` objects directly from retrieved metadata."""
    citations: list[CitationInfo] = []
    seen: set[tuple[str, Optional[str], Optional[str], Optional[int], str]] = set()
    for chunk in chunks:
        citation = CitationInfo(
            document_title=chunk.document_title,
            source_url=chunk.source_url,
            document_date=chunk.document_date,
            section_number=chunk.section_number,
            section_title=chunk.section_title,
            page_number=chunk.page_number,
        )
        key = citation.dedup_key()
        if key not in seen:
            seen.add(key)
            citations.append(citation)
    return citations


def _extract_source_passages(chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Extract deduplicated verbatim passage strings while preserving rank order."""
    passages: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.content not in seen:
            seen.add(chunk.content)
            passages.append(chunk.content)
    return passages


def _strip_trailing_disclaimers(text: str) -> str:
    """Remove trailing mandatory disclaimer lines before re-appending canonically."""
    cleaned = text.strip()
    while True:
        updated = _TRAILING_DISCLAIMER_RE.sub("", cleaned).strip()
        updated = _TRAILING_HINDI_DISCLAIMER_RE.sub("", updated).strip()
        if updated == cleaned:
            return cleaned
        cleaned = updated


def _build_sources_block(citations: Sequence[CitationInfo], language: str) -> str:
    """Format a deterministic summary of cited sections and document dates."""
    if not citations:
        return ""
    header = "स्रोत / Sources:" if language == "hi" else "Sources:"
    lines = [header] + [f"- {citation.format_line()}" for citation in citations]
    return "\n".join(lines)


def _finalize_answer_text(
    raw_text: str,
    citations: Sequence[CitationInfo],
    language: str,
    *,
    warning_note: Optional[str] = None,
) -> str:
    """Ensure cited sources, optional guardrail warning, and disclaimer appear cleanly once."""
    body = _strip_trailing_disclaimers(raw_text)
    parts: list[str] = [body] if body else []

    if citations:
        sources_block = _build_sources_block(citations, language)
        # Avoid appending a duplicate Sources block if already present verbatim.
        if sources_block not in body:
            parts.append(sources_block)

    if warning_note:
        parts.append(warning_note)

    if language == "hi":
        if HINDI_DISCLAIMER_NOTE not in body:
            parts.append(HINDI_DISCLAIMER_NOTE)

    # Also ensure the mandatory English disclaimer is not duplicated if it appeared mid-text.
    if MANDATORY_DISCLAIMER.lower() in body.lower():
        if parts:
            parts[0] = re.sub(
                re.escape(MANDATORY_DISCLAIMER) + r"\.?",
                "",
                parts[0],
                flags=re.IGNORECASE,
            ).strip()
            parts = [p for p in parts if p]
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
        citations = _extract_citations(chunks)
        source_passages = _extract_source_passages(chunks)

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
            is_refused=False,
            disclaimer=MANDATORY_DISCLAIMER,
            model=model_name,
            query=retrieval_response.query,
            refusal_reason=None,
            unverified_numbers=unverified_numbers,
            guardrail_flags=guardrail_flags,
        )
