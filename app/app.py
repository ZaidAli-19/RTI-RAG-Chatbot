"""Bilingual Gradio chat interface for Citizen Rights Guide (Story 6.1).

Supports both `python -m app.app` and `python app/app.py`.

Architecture:
    - Uses ONLY the primary `section_based` retrieval pipeline (no experimental
      `fixed_500_100` toggle is exposed in the citizen UI).
    - Hindi queries are embedded directly without a pre-translation step and
      matched against English statutory chunks in MongoDB Atlas.
    - Orchestration (`handle_query`, `DefaultRAGPipeline`) and deterministic
      formatting helpers are separated from Gradio layout so they can be unit
      tested completely offline.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Protocol, Sequence

logger = logging.getLogger(__name__)

# Ensure imports of `src.*` and `app.*` work whether invoked via
# `python app/app.py` or `python -m app.app`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import gradio as gr

from app.rti_draft import (
    FEE_STATUS_CHOICES,
    FEE_STATUS_LABEL_FEE_PAYING,
    RTIDraftInput,
    generate_rti_draft,
    resolve_fee_status,
)
from app.ui_helpers import (
    COMPOSER_PLACEHOLDER,
    DISCLAIMER_CAPTION,
    STYLES_PATH,
    SUGGESTED_QUESTIONS,
    build_brand_html,
    build_head_html,
    build_theme_toggle_html,
    build_welcome_html,
    chunk_for_progressive_render,
    format_status_html,
    format_suggestion_label,
    get_suggestion_for_index,
    is_safe_http_url,
)

from pymongo.errors import (
    ConnectionFailure,
    PyMongoError,
    ServerSelectionTimeoutError,
)

from src.config import get_required_env
from src.database.mongodb_client import (
    MongoDBConnectionError,
    close_mongo_client,
)
from src.embeddings.voyage_client import VoyageEmbeddingClient, VoyageEmbeddingError
from src.llm import (
    AnswerGenerator,
    CitationInfo,
    ContextualQueryRewriter,
    GUARDRAIL_FLAG_UNVERIFIED_NUMBER,
    GeminiClient,
    GeminiGenerationError,
    GeneratedAnswer,
    HINDI_DISCLAIMER_NOTE,
    MANDATORY_DISCLAIMER,
    REFUSAL_REASON_DISPUTE_OUTCOME,
    REFUSAL_REASON_INSUFFICIENT_CONTEXT,
    REFUSAL_REASON_LOW_SIMILARITY,
    REFUSAL_REASON_PROMPT_INJECTION,
    build_system_instruction,
    build_user_prompt,
    check_dispute_outcome_query,
    check_prompt_injection,
    format_citation_date,
    format_unverified_number_warning,
    is_not_found_response,
    needs_query_rewrite,
    normalize_conversation_history,
    strip_disclaimer_occurrences,
    verify_grounded_numbers,
)
from src.llm.generator import (
    _build_guardrail_refusal_answer,
    _build_insufficient_context_answer,
    _build_refusal_answer,
    _extract_citations,
    _extract_passages_and_labels,
    _finalize_answer_text,
    _select_relevant_chunks,
)
from src.retrieval import (
    BM25Retriever,
    DEFAULT_CHUNKING_STRATEGY,
    DEFAULT_SIMILARITY_THRESHOLD,
    HybridRetriever,
    VectorRetriever,
)
from src.retrieval.models import RetrievalResponse
from src.retrieval.vector_retriever import DEFAULT_TOP_K

APP_TITLE: str = "Citizen Rights Guide — RTI & Consumer Protection Assistant"
LANGUAGE_CHOICES: list[str] = ["English", "Hindi"]
LANGUAGE_MAP: dict[str, str] = {
    "english": "en",
    "hindi": "hi",
}

DEFAULT_RETRIEVAL_MODE: str = "hybrid"
VALID_RETRIEVAL_MODES: frozenset[str] = frozenset({"vector", "hybrid"})

DEFAULT_CITATIONS_PLACEHOLDER: str = (
    "*Cited statutory sections, document titles, dates, and page numbers will "
    "appear here after you ask a question.*"
)
DEFAULT_PASSAGES_PLACEHOLDER: str = (
    "*Original verbatim English source passages from the indexed official Acts "
    "and Rules will appear here so you can verify every claim and number.*"
)

EXAMPLE_QUESTIONS: list[list[str]] = [
    ["How do I file an RTI application and where should I submit it?", "English"],
    [
        "What is the time limit for a CPIO to respond to an RTI request?",
        "English",
    ],
    [
        "How do I file a first appeal if my RTI request is rejected or unanswered?",
        "English",
    ],
    [
        "Where can I file a consumer complaint under the Consumer Protection Act, 2019?",
        "English",
    ],
    ["RTI आवेदन कैसे दायर करें और इसे कहाँ जमा करना होता है?", "Hindi"],
    ["RTI के तहत जन सूचना अधिकारी को कितने दिनों में जवाब देना होता है?", "Hindi"],
    ["उपभोक्ता संरक्षण अधिनियम 2019 के तहत शिकायत कहाँ दर्ज की जा सकती है?", "Hindi"],
]

_REFUSAL_TITLES: dict[str, tuple[str, str]] = {
    REFUSAL_REASON_LOW_SIMILARITY: (
        "Not Found in Indexed Documents",
        "दस्तावेज़ों में उपलब्ध नहीं",
    ),
    REFUSAL_REASON_INSUFFICIENT_CONTEXT: (
        "Insufficient Source Context",
        "पर्याप्त स्रोत जानकारी नहीं मिली",
    ),
    REFUSAL_REASON_PROMPT_INJECTION: (
        "Request Blocked by Safety Guardrail",
        "सुरक्षा नियम के कारण अनुरोध रोका गया",
    ),
    REFUSAL_REASON_DISPUTE_OUTCOME: (
        "Cannot Predict Legal Dispute Outcomes",
        "कानूनी विवाद के नतीजे की भविष्यवाणी नहीं की जा सकती",
    ),
}

_REFUSAL_EXPLANATIONS: dict[str, tuple[str, str]] = {
    REFUSAL_REASON_LOW_SIMILARITY: (
        "This question did not closely match any section in the indexed RTI or "
        "Consumer Protection documents, so no passages are displayed.",
        "यह प्रश्न अनुक्रमित RTI या उपभोक्ता संरक्षण दस्तावेज़ों के किसी भी अंश से पर्याप्त "
        "रूप से मेल नहीं खाता, इसलिए कोई स्रोत अंश नहीं दिखाया गया है।",
    ),
    REFUSAL_REASON_INSUFFICIENT_CONTEXT: (
        "The indexed documents did not contain enough information to answer this "
        "question reliably.",
        "उपलब्ध आधिकारिक दस्तावेज़ों में इस प्रश्न का विश्वसनीय उत्तर देने के लिए पर्याप्त "
        "जानकारी नहीं मिली।",
    ),
    REFUSAL_REASON_PROMPT_INJECTION: (
        "Instructions attempting to override grounding rules, reveal internal "
        "prompts, or invent legal figures are blocked.",
        "नियम बदलने, आंतरिक निर्देश दिखाने या बिना स्रोत जानकारी बनाने वाले अनुरोध "
        "स्वीकार नहीं किए जाते।",
    ),
    REFUSAL_REASON_DISPUTE_OUTCOME: (
        "This assistant explains general statutory procedures only and cannot "
        "predict case verdicts, guarantee refunds, or provide personalized legal advice.",
        "यह सहायक केवल सामान्य कानूनी प्रक्रिया बताता है; यह किसी केस के फैसले की "
        "भविष्यवाणी या व्यक्तिगत कानूनी सलाह नहीं दे सकता।",
    ),
}

_FORCE_DARK_HEAD: str = """
<meta name="color-scheme" content="dark">
<script>
(() => {
    const applyDark = () => {
        document.documentElement.classList.add('dark');
        document.documentElement.style.colorScheme = 'dark';
        if (document.body) {
            document.body.classList.add('dark');
            document.body.style.colorScheme = 'dark';
        }
    };
    applyDark();
    document.addEventListener('DOMContentLoaded', applyDark);
    new MutationObserver(applyDark).observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['class'],
    });
})();
</script>
"""

CHAT_EMPTY_PLACEHOLDER: str = (
    "<div class='crg-empty-state'>"
    "<h2>Hello, how can I help?</h2>"
    "<p>Ask about India's RTI Act &amp; Rules or Consumer Protection Act &amp; Rules. "
    "Answers cite exact sections, dates, and English source text.</p>"
    "</div>"
)

CHAT_STARTER_EXAMPLES: list[dict[str, str]] = [
    {
        "text": "How do I file an RTI application and where should I submit it?",
        "display_text": "File an RTI application",
    },
    {
        "text": "Where can I file a consumer complaint under the Consumer Protection Act, 2019?",
        "display_text": "File a consumer complaint",
    },
    {
        "text": "RTI आवेदन कैसे दायर करें और इसे कहाँ जमा करना होता है?",
        "display_text": "RTI आवेदन कैसे करें?",
    },
    {
        "text": "उपभोक्ता संरक्षण अधिनियम 2019 के तहत शिकायत कहाँ दर्ज की जा सकती है?",
        "display_text": "उपभोक्ता शिकायत कहाँ करें?",
    },
]


def _detect_example_language(text: str) -> str:
    """Return `'Hindi'` when a starter prompt contains Devanagari script."""
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "Hindi"
    return "English"


def build_dark_theme() -> gr.themes.Base:
    """Build a minimal Gemini-inspired dark Gradio 6 theme."""
    sans_fonts = [
        gr.themes.GoogleFont("Inter"),
        gr.themes.GoogleFont("Noto Sans Devanagari"),
        "system-ui",
        "-apple-system",
        "Segoe UI",
        "sans-serif",
    ]
    mono_fonts = [
        gr.themes.GoogleFont("JetBrains Mono"),
        "ui-monospace",
        "SFMono-Regular",
        "Consolas",
        "monospace",
    ]
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        text_size="md",
        spacing_size="md",
        radius_size="lg",
        font=sans_fonts,
        font_mono=mono_fonts,
    )
    return theme.set(
        # Gemini dark palette
        body_background_fill="#131314",
        body_background_fill_dark="#131314",
        body_text_color="#e3e3e3",
        body_text_color_dark="#e3e3e3",
        body_text_color_subdued="#9aa0a6",
        body_text_color_subdued_dark="#9aa0a6",
        background_fill_primary="#131314",
        background_fill_primary_dark="#131314",
        background_fill_secondary="#1e1f20",
        background_fill_secondary_dark="#1e1f20",
        # Subtle hairline borders
        border_color_primary="rgba(255, 255, 255, 0.08)",
        border_color_primary_dark="rgba(255, 255, 255, 0.08)",
        border_color_accent="#8ab4f8",
        border_color_accent_dark="#8ab4f8",
        border_color_accent_subdued="rgba(138, 180, 248, 0.28)",
        border_color_accent_subdued_dark="rgba(138, 180, 248, 0.28)",
        # Minimal flat blocks & inputs
        block_background_fill="#1e1f20",
        block_background_fill_dark="#1e1f20",
        block_border_color="rgba(255, 255, 255, 0.08)",
        block_border_color_dark="rgba(255, 255, 255, 0.08)",
        block_border_width="1px",
        block_label_text_color="#9aa0a6",
        block_label_text_color_dark="#9aa0a6",
        block_title_text_color="#e3e3e3",
        block_title_text_color_dark="#e3e3e3",
        block_shadow="none",
        block_shadow_dark="none",
        input_background_fill="#1e1f20",
        input_background_fill_dark="#1e1f20",
        input_border_color="rgba(255, 255, 255, 0.12)",
        input_border_color_dark="rgba(255, 255, 255, 0.12)",
        input_border_color_focus="#8ab4f8",
        input_border_color_focus_dark="#8ab4f8",
        input_placeholder_color="#7e848c",
        input_placeholder_color_dark="#7e848c",
        input_radius="24px",
        input_shadow="none",
        input_shadow_dark="none",
        # Buttons
        button_primary_background_fill="#8ab4f8",
        button_primary_background_fill_dark="#8ab4f8",
        button_primary_background_fill_hover="#a8c7fa",
        button_primary_background_fill_hover_dark="#a8c7fa",
        button_primary_text_color="#0d1117",
        button_primary_text_color_dark="#0d1117",
        button_primary_border_color="transparent",
        button_primary_border_color_dark="transparent",
        button_secondary_background_fill="#282a2c",
        button_secondary_background_fill_dark="#282a2c",
        button_secondary_background_fill_hover="#333639",
        button_secondary_background_fill_hover_dark="#333639",
        button_secondary_text_color="#e3e3e3",
        button_secondary_text_color_dark="#e3e3e3",
        button_secondary_border_color="rgba(255, 255, 255, 0.08)",
        button_secondary_border_color_dark="rgba(255, 255, 255, 0.08)",
        # Accents & links
        link_text_color="#8ab4f8",
        link_text_color_dark="#8ab4f8",
        link_text_color_hover="#a8c7fa",
        link_text_color_hover_dark="#a8c7fa",
        color_accent_soft="rgba(138, 180, 248, 0.12)",
        color_accent_soft_dark="rgba(138, 180, 248, 0.12)",
    )


_pipeline_lock = threading.Lock()
_default_pipeline: Optional["QueryPipeline"] = None


class QueryPipeline(Protocol):
    """Protocol implemented by the live RAG pipeline and offline test doubles."""

    def answer(
        self,
        question: str,
        language: str,
        *,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> GeneratedAnswer:
        """Return a grounded `GeneratedAnswer` for `question` in `language`."""


def resolve_language_code(language_label: Any) -> str:
    """Map UI language toggle (`'English'` / `'Hindi'`) to `'en'` / `'hi'`.

    Raises:
        ValueError: For blank or unsupported language selections.
    """
    if not isinstance(language_label, str):
        raise ValueError(
            "Unsupported language selection. Please choose 'English' or 'Hindi'."
        )
    normalized = language_label.strip().lower()
    if normalized not in LANGUAGE_MAP:
        raise ValueError(
            f"Unsupported language selection '{language_label}'. "
            "Please choose 'English' or 'Hindi'."
        )
    return LANGUAGE_MAP[normalized]


def _resolve_retrieval_mode() -> str:
    """Read server-side `RETRIEVAL_MODE` (`'vector'` or `'hybrid'`)."""
    raw = os.getenv("RETRIEVAL_MODE", DEFAULT_RETRIEVAL_MODE).strip().lower()
    if not raw:
        return DEFAULT_RETRIEVAL_MODE
    if raw not in VALID_RETRIEVAL_MODES:
        allowed = ", ".join(sorted(VALID_RETRIEVAL_MODES))
        raise ValueError(
            f"Invalid RETRIEVAL_MODE '{raw}'. Expected one of: [{allowed}]."
        )
    return raw


def _resolve_similarity_threshold() -> float:
    """Read optional `SIMILARITY_THRESHOLD` override on Atlas's `[0, 1]` scale."""
    raw = os.getenv("SIMILARITY_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_SIMILARITY_THRESHOLD
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SIMILARITY_THRESHOLD '{raw}'. Expected a number in [0.0, 1.0]."
        ) from exc
    if not (0.0 <= value <= 1.0):
        raise ValueError(
            f"Invalid SIMILARITY_THRESHOLD '{raw}'. Expected a number in [0.0, 1.0]."
        )
    return value


def _check_missing_env_vars() -> list[str]:
    """Return names of any missing required environment variables (never values)."""
    missing: list[str] = []
    for var_name in ("MONGODB_URI", "VOYAGE_API_KEY", "GEMINI_API_KEY"):
        try:
            get_required_env(var_name)
        except ValueError:
            missing.append(var_name)
    return missing


def _validate_runtime_config() -> None:
    """Validate required environment configuration without exposing secret values."""
    missing = _check_missing_env_vars()
    if missing:
        names = ", ".join(missing)
        raise ValueError(
            f"Missing required environment variable(s): {names}. "
            "Configure them in '.env' (see '.env.example') before querying live services."
        )


def _run_pre_llm_guardrails(question: str, language: str) -> Optional[GeneratedAnswer]:
    """Run prompt-injection and dispute-outcome checks before touching any API."""
    injection_check = check_prompt_injection(question)
    if injection_check.triggered:
        return _build_guardrail_refusal_answer(question, injection_check, language)

    outcome_check = check_dispute_outcome_query(question)
    if outcome_check.triggered:
        return _build_guardrail_refusal_answer(question, outcome_check, language)

    return None


class DefaultRAGPipeline:
    """End-to-end `section_based` pipeline: Guardrails -> Rewrite -> Retrieval -> Gemini."""

    def __init__(
        self,
        retriever: Any,
        generator: AnswerGenerator,
        *,
        query_rewriter: Optional[ContextualQueryRewriter] = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._query_rewriter = query_rewriter
        self._top_k = top_k

    def answer(
        self,
        question: str,
        language: str,
        *,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> GeneratedAnswer:
        """Execute safety checks, optional rewrite, retrieval, and generation."""
        blocked = _run_pre_llm_guardrails(question, language)
        if blocked is not None:
            return blocked

        sanitized_history = normalize_conversation_history(history)
        retrieval_query = question
        was_rewritten = False
        if self._query_rewriter is not None:
            rewrite_result = self._query_rewriter.rewrite(
                question,
                sanitized_history,
                language=language,
            )
            retrieval_query = rewrite_result.rewritten_query
            was_rewritten = rewrite_result.was_rewritten

        # Default language=None embeds Hindi queries directly against English chunks.
        retrieval_response = self._retriever.retrieve(
            retrieval_query,
            top_k=self._top_k,
            language=None,
        )
        logger.info(
            "pipeline_turn lang=%s mode=%s rewritten=%s max_score=%.4f "
            "threshold=%.2f refused=%s chunks=%d",
            language,
            getattr(retrieval_response, "retrieval_method", "unknown"),
            was_rewritten,
            getattr(retrieval_response, "max_score", 0.0),
            getattr(retrieval_response, "threshold", 0.0),
            getattr(retrieval_response, "is_refused", False),
            len(getattr(retrieval_response, "results", [])),
        )

        # Keep generation anchored on the citizen's original phrasing.
        if (
            is_dataclass(retrieval_response)
            and not isinstance(retrieval_response, type)
            and getattr(retrieval_response, "query", None) != question
        ):
            retrieval_response = replace(retrieval_response, query=question)

        return self._generator.generate(
            retrieval_response,
            language=language,
            history=sanitized_history,
        )


def build_default_pipeline() -> DefaultRAGPipeline:
    """Validate config and construct the live `section_based` RAG pipeline."""
    _validate_runtime_config()
    mode = _resolve_retrieval_mode()
    threshold = _resolve_similarity_threshold()

    vector_retriever = VectorRetriever(
        # Interactive chat uses max_retries=0 to avoid duplicate API calls or
        # multi-minute waits when free-tier Voyage AI (3 RPM) returns HTTP 429.
        embedding_client=VoyageEmbeddingClient(max_retries=0),
        chunking_strategy=DEFAULT_CHUNKING_STRATEGY,
        default_language=None,
        similarity_threshold=threshold,
    )
    if mode == "hybrid":
        bm25_retriever = BM25Retriever.from_mongodb(
            chunking_strategy=DEFAULT_CHUNKING_STRATEGY,
            language=None,
        )
        # Favor Voyage dense semantics while letting stop-word-filtered BM25
        # boost exact statutory identifiers, numbers, and rules in RRF fusion.
        retriever: Any = HybridRetriever(
            vector_retriever,
            bm25_retriever,
            dense_weight=1.0,
            bm25_weight=0.2,
        )
    else:
        retriever = vector_retriever

    gemini_client = GeminiClient(max_retries=1, rate_limit_backoff_seconds=2.0)
    query_rewriter = ContextualQueryRewriter(gemini_client=gemini_client)
    generator = AnswerGenerator(gemini_client=gemini_client)
    logger.info(
        "Initialized pipeline: retrieval_mode=%s similarity_threshold=%.2f "
        "chunking_strategy=%s query_rewriting=%s",
        mode,
        threshold,
        DEFAULT_CHUNKING_STRATEGY,
        query_rewriter._is_enabled(),
    )
    return DefaultRAGPipeline(
        retriever,
        generator,
        query_rewriter=query_rewriter,
    )


def get_default_pipeline() -> QueryPipeline:
    """Return a lazily initialized singleton pipeline instance."""
    global _default_pipeline
    with _pipeline_lock:
        if _default_pipeline is None:
            _default_pipeline = build_default_pipeline()
        return _default_pipeline


def reset_default_pipeline() -> None:
    """Clear the cached singleton pipeline instance."""
    global _default_pipeline
    with _pipeline_lock:
        _default_pipeline = None


def _is_safe_http_url(url: str) -> bool:
    """Allow only standard http/https links when rendering source URLs."""
    lowered = url.strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def _format_refusal_label(reason: Optional[str], language: str) -> tuple[str, str]:
    """Return `(title, explanation)` for a refusal reason in the active language."""
    key = reason or REFUSAL_REASON_INSUFFICIENT_CONTEXT
    titles = _REFUSAL_TITLES.get(key, _REFUSAL_TITLES[REFUSAL_REASON_INSUFFICIENT_CONTEXT])
    explanations = _REFUSAL_EXPLANATIONS.get(
        key, _REFUSAL_EXPLANATIONS[REFUSAL_REASON_INSUFFICIENT_CONTEXT]
    )
    idx = 1 if language == "hi" else 0
    return titles[idx], explanations[idx]


def _has_unverified_numbers(answer: GeneratedAnswer) -> bool:
    """Return True when the answer carries unverified numeric warnings."""
    return bool(
        answer.unverified_numbers
        or GUARDRAIL_FLAG_UNVERIFIED_NUMBER in answer.guardrail_flags
    )


def format_citations_markdown(answer: GeneratedAnswer) -> str:
    """Render cited sections, document dates, page numbers, and guardrail notices."""
    if answer.is_refused:
        title, explanation = _format_refusal_label(answer.refusal_reason, answer.language)
        return (
            f"### {title}\n\n"
            f"{explanation}\n\n"
            f"*{answer.disclaimer or MANDATORY_DISCLAIMER}*"
        )

    blocks: list[str] = []

    if _has_unverified_numbers(answer):
        if answer.unverified_numbers:
            warning = format_unverified_number_warning(
                answer.unverified_numbers, answer.language
            )
        else:
            warning = (
                "सत्यापन चेतावनी: कृपया उत्तर में दिए गए सभी आंकड़ों की पुष्टि नीचे दिए गए "
                "मूल दस्तावेज़ अंशों से करें।"
                if answer.language == "hi"
                else "Verification note: Please verify all numeric figures against "
                "the original source passages shown below."
            )
        blocks.append(f"> **Warning:** {warning}")

    if not answer.citations:
        blocks.append(
            "No structured section citations were attached to this response."
        )
    else:
        heading = (
            "### उद्धृत धाराएँ और दस्तावेज़ / Cited Sources"
            if answer.language == "hi"
            else "### Cited Sources"
        )
        lines: list[str] = [heading]
        for idx, citation in enumerate(answer.citations, start=1):
            lines.append(_format_single_citation(idx, citation, language=answer.language))
        blocks.append("\n\n".join(lines))

    blocks.append(f"*{answer.disclaimer or MANDATORY_DISCLAIMER}*")
    return "\n\n".join(blocks)


def _format_single_citation(
    index: int,
    citation: CitationInfo,
    *,
    language: str = "en",
) -> str:
    """Format one `CitationInfo` entry as a concise readable Markdown bullet."""
    header_parts: list[str] = []
    if citation.section_number:
        header_parts.append(f"**{citation.section_number}**")
    if citation.section_title:
        header_parts.append(citation.section_title)
    if header_parts:
        section_line = f"{index}. " + " — ".join(header_parts)
    else:
        section_line = f"{index}. **{citation.document_title}**"

    if citation.document_date is not None:
        date_str = citation.formatted_date
        if citation.act_year is not None and citation.act_year != citation.document_date.year:
            date_detail = (
                f"दस्तावेज़ तिथि: `{date_str}` (अधिनियम वर्ष: `{citation.act_year}`)"
                if language == "hi"
                else f"Snapshot Date: `{date_str}` (Act Year: `{citation.act_year}`)"
            )
        else:
            date_detail = f"Date: `{date_str}`"
    elif citation.act_year is not None:
        date_detail = (
            f"Date: `Date not available` (Act Year: `{citation.act_year}`)"
        )
    else:
        date_detail = "Date: `Date not available`"

    details = [
        f"Document: {citation.document_title}",
        date_detail,
    ]
    page_label = citation.formatted_pages
    if page_label is not None:
        if page_label.startswith("pp. "):
            details.append(f"Pages: {page_label[4:]}")
        elif page_label.startswith("p. "):
            details.append(f"Page: {page_label[3:]}")
        else:
            details.append(f"Page: {page_label}")
    if _is_safe_http_url(citation.source_url):
        details.append(f"[Official Source]({citation.source_url})")

    return f"{section_line}  \n   " + " · ".join(details)


def format_passages_markdown(answer: GeneratedAnswer) -> str:
    """Render verbatim English source passages for citizen verification."""
    if answer.is_refused:
        message = (
            "इस अस्वीकृत अनुरोध के लिए कोई स्रोत अंश प्रदर्शित नहीं किया गया है।"
            if answer.language == "hi"
            else "No source passages are displayed for this refused query."
        )
        return f"*{message}*\n\n*{answer.disclaimer or MANDATORY_DISCLAIMER}*"

    if not answer.source_passages:
        message = (
            "No verbatim source passages were returned."
            if answer.language == "en"
            else "कोई मूल स्रोत अंश उपलब्ध नहीं हुआ।"
        )
        return f"*{message}*\n\n*{answer.disclaimer or MANDATORY_DISCLAIMER}*"

    heading = (
        "### मूल अंग्रेज़ी स्रोत अंश / Original Verbatim Source Passages"
        if answer.language == "hi"
        else "### Original Verbatim Source Passages"
    )
    parts: list[str] = [heading]
    has_passage_labels = len(answer.passage_labels) == len(answer.source_passages)
    align_citations = len(answer.source_passages) == len(answer.citations)
    for idx, passage in enumerate(answer.source_passages, start=1):
        label = f"**Passage {idx}**"
        if has_passage_labels and answer.passage_labels[idx - 1].strip():
            label = f"**Passage {idx} — {answer.passage_labels[idx - 1].strip()}**"
        elif align_citations:
            citation = answer.citations[idx - 1]
            label_bits = [
                bit for bit in (citation.section_number, citation.document_title) if bit
            ]
            if label_bits:
                date_text = format_citation_date(
                    citation.document_date,
                    citation.act_year,
                    language=answer.language,
                )
                label = f"**Passage {idx} — {', '.join(label_bits)} ({date_text})**"
        quoted = "\n".join(
            f"> {line}" if line.strip() else ">" for line in passage.splitlines()
        )
        parts.append(f"{label}\n\n{quoted}")

    parts.append(f"*{answer.disclaimer or MANDATORY_DISCLAIMER}*")
    return "\n\n".join(parts)


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    """Walk `exc` and its `__cause__` / `__context__` chain safely."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def classify_error(exc: Exception) -> str:
    """Classify runtime exceptions into clear user-facing error categories."""
    if isinstance(exc, ValueError):
        return "configuration"

    chain = _iter_exception_chain(exc)

    # Rate limits (HTTP 429 / Voyage / Gemini quota windows).
    for item in chain:
        status = getattr(item, "code", None) or getattr(item, "http_status", None) or getattr(item, "status_code", None)
        type_name = type(item).__name__.lower()
        msg = str(item).lower()
        if (
            status == 429
            or "ratelimit" in type_name
            or any(
                m in msg
                for m in (
                    "ratelimiterror",
                    "rate limit",
                    "too many requests",
                    "resource_exhausted",
                    "http 429",
                )
            )
        ):
            return "rate_limit"

    # Timeouts (must precede generic network/service checks).
    for item in chain:
        type_name = type(item).__name__.lower()
        msg = str(item).lower()
        if (
            isinstance(item, TimeoutError)
            and not isinstance(item, ServerSelectionTimeoutError)
            or "timeout" in type_name
            and not isinstance(item, ServerSelectionTimeoutError)
            or any(m in msg for m in ("timed out", "deadline exceeded", "read timeout", "connect timeout"))
        ):
            if not isinstance(item, (MongoDBConnectionError, PyMongoError)):
                return "timeout"

    # Database connection / query failures (includes raw PyMongo errors).
    for item in chain:
        if isinstance(
            item,
            (MongoDBConnectionError, PyMongoError, ServerSelectionTimeoutError, ConnectionFailure),
        ):
            return "database"

    # External embedding / generation service failures.
    if isinstance(exc, VoyageEmbeddingError):
        return "embedding_service"
    if isinstance(exc, GeminiGenerationError):
        return "generation_service"
    for item in chain:
        if isinstance(item, ConnectionError):
            return "external_service"

    return "unexpected"


def _append_disclaimers(message: str, language: str) -> str:
    """Append required disclaimer(s) exactly once to a safe user-facing message."""
    if language == "hi":
        return f"{message}\n\n{HINDI_DISCLAIMER_NOTE}\n\n{MANDATORY_DISCLAIMER}"
    return f"{message}\n\n{MANDATORY_DISCLAIMER}"


def format_assistant_message(answer: GeneratedAnswer) -> str:
    """Format `GeneratedAnswer` into the chat bubble markdown string."""
    parts: list[str] = []

    disclaimer = answer.disclaimer or MANDATORY_DISCLAIMER
    body = strip_disclaimer_occurrences(answer.answer)
    if disclaimer != MANDATORY_DISCLAIMER:
        body = body.replace(disclaimer, "").strip()

    if answer.is_refused:
        if answer.refusal_reason in {
            REFUSAL_REASON_LOW_SIMILARITY,
            REFUSAL_REASON_INSUFFICIENT_CONTEXT,
        }:
            # Avoid redundant bold heading + raw "not found in the documents" line.
            if answer.language == "hi":
                parts.append(
                    "दस्तावेज़ों में यह जानकारी उपलब्ध नहीं है (not found in the documents)।"
                )
            else:
                parts.append("This information was not found in the documents.")
        else:
            title, _ = _format_refusal_label(answer.refusal_reason, answer.language)
            parts.append(f"**{title}**")
            if body:
                parts.append(body)
    elif body:
        parts.append(body)

    if not answer.is_refused and _has_unverified_numbers(answer):
        warning = (
            format_unverified_number_warning(answer.unverified_numbers, answer.language)
            if answer.unverified_numbers
            else (
                "Verification note: Please verify numeric figures against the "
                "source passages panel."
            )
        )
        if warning not in body:
            parts.append(f"> {warning}")

    if answer.language == "hi":
        parts.append(HINDI_DISCLAIMER_NOTE)
    parts.append(disclaimer)

    return "\n\n".join(parts)


def format_safe_error_message(exc: Exception, language: str = "en") -> str:
    """Translate runtime exceptions into safe citizen-facing messages.

    Never returns raw tracebacks, MongoDB URIs, API keys, or arbitrary
    exception text that might embed credentials.
    """
    category = classify_error(exc)

    if category == "configuration":
        missing = _check_missing_env_vars()
        if missing:
            names = ", ".join(missing)
            msg = (
                f"सेवा कॉन्फ़िगरेशन अधूरा है। अनुपलब्ध पर्यावरण चर: **{names}**। "
                "कृपया `.env` कॉन्फ़िगर करें और ऐप को पुनः प्रारंभ करें।"
                if language == "hi"
                else f"Service configuration is incomplete. Missing environment "
                f"variable(s): **{names}**. Please configure `.env` and restart the app."
            )
            return _append_disclaimers(msg, language)
        msg = (
            "सेवा कॉन्फ़िगरेशन या इनपुट में समस्या आई। कृपया `.env` सेटिंग्स जाँचें और पुनः प्रयास करें।"
            if language == "hi"
            else "There is a configuration or request validation issue. Please verify your local setup and try again."
        )
        return _append_disclaimers(msg, language)

    if category == "rate_limit":
        msg = (
            "अभी अनुरोध सीमा (rate limit) पूरी हो गई है। कृपया लगभग एक मिनट प्रतीक्षा करें और पुनः प्रयास करें।"
            if language == "hi"
            else "Too many requests were sent in a short time. Please wait a minute and try again."
        )
        return _append_disclaimers(msg, language)

    if category == "timeout":
        msg = (
            "बाहरी सेवा से उत्तर मिलने में समय समाप्त हो गया। कृपया थोड़ी देर बाद पुनः प्रयास करें।"
            if language == "hi"
            else "The request timed out while waiting for an external service. Please try again."
        )
        return _append_disclaimers(msg, language)

    if category == "database":
        msg = (
            "दस्तावेज़ डेटाबेस से अभी संपर्क नहीं हो पा रहा है। कृपया थोड़ी देर बाद पुनः प्रयास करें।"
            if language == "hi"
            else "Unable to reach the document database right now. Please try again shortly."
        )
        return _append_disclaimers(msg, language)

    if category == "embedding_service":
        msg = (
            "खोज (embedding) सेवा अभी उपलब्ध नहीं है। कृपया थोड़ी देर बाद पुनः प्रयास करें।"
            if language == "hi"
            else "The search service is temporarily unavailable. Please try again shortly."
        )
        return _append_disclaimers(msg, language)

    if category == "generation_service":
        msg = (
            "उत्तर तैयार करने वाली सेवा अभी उपलब्ध नहीं है। कृपया थोड़ी देर बाद पुनः प्रयास करें।"
            if language == "hi"
            else "The answer generation service is temporarily unavailable. Please try again shortly."
        )
        return _append_disclaimers(msg, language)

    if category == "external_service":
        msg = (
            "एक आवश्यक बाहरी सेवा अभी उपलब्ध नहीं है। कृपया थोड़ी देर बाद पुनः प्रयास करें।"
            if language == "hi"
            else "An external service is temporarily unavailable. Please try again shortly."
        )
        return _append_disclaimers(msg, language)

    msg = (
        "आपका अनुरोध संसाधित करते समय एक तकनीकी समस्या आई। कृपया थोड़ी देर बाद पुनः प्रयास करें।"
        if language == "hi"
        else "Something went wrong while processing your question. Please try again shortly."
    )
    return _append_disclaimers(msg, language)


def handle_query(
    question: str,
    language_label: str,
    history: Optional[Sequence[Mapping[str, Any]]],
    *,
    pipeline: Optional[QueryPipeline] = None,
    pipeline_factory: Callable[[], QueryPipeline] = get_default_pipeline,
) -> tuple[list[dict[str, Any]], str, str, str, str]:
    """Process one chat turn cleanly and return updated Gradio component outputs.

    Returns:
        `(updated_history, citations_markdown, passages_markdown, status_markdown, input_text)`
    """
    current_history: list[dict[str, Any]] = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in (history or [])
        if isinstance(msg, Mapping) and "role" in msg and "content" in msg
    ]

    cleaned_question = question.strip() if isinstance(question, str) else ""
    if not cleaned_question:
        return (
            current_history,
            DEFAULT_CITATIONS_PLACEHOLDER,
            DEFAULT_PASSAGES_PLACEHOLDER,
            "**Please enter a question** about RTI or Consumer Protection.",
            "",
        )

    try:
        language_code = resolve_language_code(language_label)
    except ValueError:
        return (
            current_history,
            DEFAULT_CITATIONS_PLACEHOLDER,
            DEFAULT_PASSAGES_PLACEHOLDER,
            "**Invalid language selection.** Please choose **English** or **Hindi**.",
            cleaned_question,
        )

    try:
        # Run local safety guardrails before initializing live API/DB clients.
        blocked = _run_pre_llm_guardrails(cleaned_question, language_code)
        if blocked is not None:
            answer = blocked
        else:
            prior_history = normalize_conversation_history(current_history)
            active_pipeline = pipeline if pipeline is not None else pipeline_factory()
            answer = active_pipeline.answer(
                cleaned_question,
                language_code,
                history=prior_history,
            )
    except Exception as exc:
        error_category = classify_error(exc)
        if error_category == "unexpected":
            logger.exception(
                "query_error category=%s lang=%s type=%s",
                error_category,
                language_code,
                type(exc).__name__,
            )
        else:
            logger.error(
                "query_error category=%s lang=%s type=%s cause=%s",
                error_category,
                language_code,
                type(exc).__name__,
                type(exc.__cause__).__name__ if exc.__cause__ else "None",
            )
        safe_message = format_safe_error_message(exc, language=language_code)
        current_history.append({"role": "user", "content": cleaned_question})
        current_history.append({"role": "assistant", "content": safe_message})
        return (
            current_history,
            f"*{safe_message}*",
            DEFAULT_PASSAGES_PLACEHOLDER,
            "**Notice:** Could not complete request safely. See chat message for details.",
            "",
        )

    assistant_message = format_assistant_message(answer)
    citations_md = format_citations_markdown(answer)
    passages_md = format_passages_markdown(answer)

    current_history.append({"role": "user", "content": cleaned_question})
    current_history.append({"role": "assistant", "content": assistant_message})

    if answer.is_refused:
        status_md = "**Status:** Request refused safely (see explanation in panel)."
    elif _has_unverified_numbers(answer):
        status_md = (
            "**Status:** Answer generated — please verify flagged numbers in the "
            "source passages below."
        )
    else:
        status_md = (
            f"**Status:** Grounded answer generated ({len(answer.citations)} citation(s))."
        )

    return (
        current_history,
        citations_md,
        passages_md,
        status_md,
        "",
    )


def handle_clear() -> tuple[list[dict[str, str]], str, str, str, str]:
    """Reset the chat conversation and verification panels."""
    return (
        [],
        DEFAULT_CITATIONS_PLACEHOLDER,
        DEFAULT_PASSAGES_PLACEHOLDER,
        "",
        "",
    )


def handle_fee_status_change(fee_status_label: str) -> Any:
    """Show payment reference textbox only for fee-paying RTI draft applicants."""
    try:
        is_fee_paying = resolve_fee_status(fee_status_label) == "fee_paying"
    except ValueError:
        is_fee_paying = True
    return gr.update(visible=is_fee_paying)


def _write_temp_draft_file(draft_text: str) -> str:
    """Write a temporary `.txt` file outside the repository for browser download."""
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="rti_application_draft_",
        suffix=".txt",
        delete=False,
    ) as tmp_file:
        tmp_file.write(draft_text)
        return tmp_file.name


def handle_generate_rti_draft(
    template_language: str,
    applicant_name: str,
    applicant_address: str,
    applicant_contact: str,
    public_authority: str,
    pio_address: str,
    subject: str,
    information_sought: str,
    period_covered: str,
    fee_status_label: str,
    payment_details: str,
    preferred_format: str,
    *,
    write_file: bool = True,
) -> tuple[str, Optional[str], str]:
    """Validate form inputs and build a deterministic RTI draft preview + `.txt` path."""
    try:
        details = RTIDraftInput(
            language=template_language,
            applicant_name=applicant_name,
            applicant_address=applicant_address,
            applicant_contact=applicant_contact,
            public_authority=public_authority,
            pio_address=pio_address,
            subject=subject,
            information_sought=information_sought,
            period_covered=period_covered,
            fee_status=fee_status_label,
            payment_details=payment_details,
            preferred_format=preferred_format,
        )
        draft_text = generate_rti_draft(details)
    except ValueError as exc:
        return "", None, f"**Please check your form:** {exc}"

    file_path = _write_temp_draft_file(draft_text) if write_file else None
    status = (
        "**Draft ready.** Review all authority details, applicable RTI Rules fees, "
        "enclosures, and facts before submitting."
    )
    return draft_text, file_path, status


def handle_clear_rti_draft() -> tuple[Any, ...]:
    """Reset the RTI Draft Generator form and preview output."""
    return (
        "English",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        FEE_STATUS_LABEL_FEE_PAYING,
        gr.update(value="", visible=True),
        "",
        "",
        None,
        "",
    )


def _build_validated_answer_from_raw(
    raw_text: str,
    retrieval_response: RetrievalResponse,
    language: str,
    *,
    model_name: Optional[str],
) -> GeneratedAnswer:
    """Apply full Story 5.2 / 8.4 validation to buffered Gemini output."""
    if is_not_found_response(raw_text):
        return _build_insufficient_context_answer(
            retrieval_response.query, language, model=model_name
        )

    chunks = retrieval_response.results
    relevant_chunks = _select_relevant_chunks(chunks, raw_text)
    citations = _extract_citations(relevant_chunks)
    source_passages, passage_labels = _extract_passages_and_labels(
        relevant_chunks, language=language
    )

    numeric_check = verify_grounded_numbers(raw_text, chunks)
    unverified_numbers = list(numeric_check.unverified_numbers)
    guardrail_flags: list[str] = []
    warning_note: Optional[str] = None
    if not numeric_check.is_grounded:
        guardrail_flags.append(GUARDRAIL_FLAG_UNVERIFIED_NUMBER)
        warning_note = format_unverified_number_warning(unverified_numbers, language)

    final_answer = _finalize_answer_text(
        raw_text,
        citations,
        language,
        warning_note=warning_note,
    )
    return GeneratedAnswer(
        answer=final_answer,
        language=language,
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


def stream_query(
    question: str,
    language_code: str,
    history: Optional[Sequence[Mapping[str, Any]]],
    *,
    is_busy: bool = False,
    pipeline: Optional[QueryPipeline] = None,
    pipeline_factory: Callable[[], QueryPipeline] = get_default_pipeline,
) -> Iterator[tuple[Any, Any, Any, Any, str, str, Any, Any, bool]]:
    """Stream one chat turn with native Markdown messages, external status bar,
    and native collapsed Accordion sources (zero raw HTML in message history).

    Yields:
        `(chatbot_upd, welcome_upd, status_upd, sources_acc_upd, citations_md, passages_md, input_upd, send_btn_upd, busy_flag)`
    """
    current_history: list[dict[str, Any]] = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in (history or [])
        if isinstance(msg, Mapping) and "role" in msg and "content" in msg
    ]
    cleaned_question = question.strip() if isinstance(question, str) else ""
    if not cleaned_question or is_busy:
        has_msgs = len(current_history) > 0
        yield (
            gr.update(value=current_history, visible=has_msgs),
            gr.update(visible=not has_msgs),
            gr.update(),
            gr.update(),
            DEFAULT_CITATIONS_PLACEHOLDER,
            DEFAULT_PASSAGES_PLACEHOLDER,
            gr.update() if is_busy else gr.update(value=""),
            gr.update(interactive=not is_busy),
            is_busy,
        )
        return

    lang = "hi" if language_code == "hi" else "en"
    prior_history = normalize_conversation_history(current_history)

    # 1. Immediately display plain user message, hide welcome screen, clear & lock composer.
    base_history = list(current_history) + [{"role": "user", "content": cleaned_question}]
    yield (
        gr.update(value=base_history, visible=True),
        gr.update(visible=False),
        gr.update(value="", visible=False),
        gr.update(visible=False, open=False),
        DEFAULT_CITATIONS_PLACEHOLDER,
        DEFAULT_PASSAGES_PLACEHOLDER,
        gr.update(value=""),
        gr.update(interactive=False),
        True,
    )

    try:
        # 2. Pre-LLM safety guardrails run before initializing API/DB clients.
        blocked = _run_pre_llm_guardrails(cleaned_question, lang)
        if blocked is not None:
            refusal_md = format_assistant_message(blocked)
            yield (
                gr.update(
                    value=base_history + [{"role": "assistant", "content": refusal_md}],
                    visible=True,
                ),
                gr.update(visible=False),
                gr.update(value="", visible=False),
                gr.update(visible=False, open=False),
                format_citations_markdown(blocked),
                format_passages_markdown(blocked),
                gr.update(value=""),
                gr.update(interactive=True),
                False,
            )
            return

        active_pipeline = pipeline if pipeline is not None else pipeline_factory()

        if isinstance(active_pipeline, DefaultRAGPipeline):
            retrieval_query = cleaned_question
            rewriter = active_pipeline._query_rewriter
            if (
                rewriter is not None
                and getattr(rewriter, "_is_enabled", lambda: True)()
                and needs_query_rewrite(cleaned_question, prior_history)
            ):
                yield (
                    gr.update(value=base_history, visible=True),
                    gr.update(visible=False),
                    gr.update(value=format_status_html("understanding", lang), visible=True),
                    gr.update(visible=False, open=False),
                    DEFAULT_CITATIONS_PLACEHOLDER,
                    DEFAULT_PASSAGES_PLACEHOLDER,
                    gr.update(value=""),
                    gr.update(interactive=False),
                    True,
                )
                rw_result = rewriter.rewrite(
                    cleaned_question, prior_history, language=lang
                )
                retrieval_query = rw_result.rewritten_query

            yield (
                gr.update(value=base_history, visible=True),
                gr.update(visible=False),
                gr.update(value=format_status_html("searching", lang), visible=True),
                gr.update(visible=False, open=False),
                DEFAULT_CITATIONS_PLACEHOLDER,
                DEFAULT_PASSAGES_PLACEHOLDER,
                gr.update(value=""),
                gr.update(interactive=False),
                True,
            )
            retrieval_response = active_pipeline._retriever.retrieve(
                retrieval_query,
                top_k=active_pipeline._top_k,
                language=None,
            )
            if (
                is_dataclass(retrieval_response)
                and not isinstance(retrieval_response, type)
                and getattr(retrieval_response, "query", None) != cleaned_question
            ):
                retrieval_response = replace(retrieval_response, query=cleaned_question)

            if retrieval_response.is_refused or not retrieval_response.results:
                refused_ans = _build_refusal_answer(retrieval_response, lang)
                yield (
                    gr.update(
                        value=base_history
                        + [{"role": "assistant", "content": format_assistant_message(refused_ans)}],
                        visible=True,
                    ),
                    gr.update(visible=False),
                    gr.update(value="", visible=False),
                    gr.update(visible=False, open=False),
                    format_citations_markdown(refused_ans),
                    format_passages_markdown(refused_ans),
                    gr.update(value=""),
                    gr.update(interactive=True),
                    False,
                )
                return

            yield (
                gr.update(value=base_history, visible=True),
                gr.update(visible=False),
                gr.update(value=format_status_html("generating", lang), visible=True),
                gr.update(visible=False, open=False),
                DEFAULT_CITATIONS_PLACEHOLDER,
                DEFAULT_PASSAGES_PLACEHOLDER,
                gr.update(value=""),
                gr.update(interactive=False),
                True,
            )

            generator = active_pipeline._generator
            client = generator._get_client()
            system_instruction = build_system_instruction(lang)
            user_prompt = build_user_prompt(
                retrieval_response.query,
                retrieval_response.results,
                language=lang,
                history=prior_history,
            )
            if callable(getattr(client, "generate_stream", None)):
                buffered_parts: list[str] = []
                for chunk_text in client.generate_stream(
                    system_instruction,
                    user_prompt,
                    temperature=generator.temperature,
                ):
                    buffered_parts.append(chunk_text)
                raw_text = "".join(buffered_parts).strip()
            else:
                raw_text = client.generate(
                    system_instruction,
                    user_prompt,
                    temperature=generator.temperature,
                )

            yield (
                gr.update(value=base_history, visible=True),
                gr.update(visible=False),
                gr.update(value=format_status_html("validating", lang), visible=True),
                gr.update(visible=False, open=False),
                DEFAULT_CITATIONS_PLACEHOLDER,
                DEFAULT_PASSAGES_PLACEHOLDER,
                gr.update(value=""),
                gr.update(interactive=False),
                True,
            )
            answer = _build_validated_answer_from_raw(
                raw_text,
                retrieval_response,
                lang,
                model_name=getattr(client, "model", None),
            )
        else:
            yield (
                gr.update(value=base_history, visible=True),
                gr.update(visible=False),
                gr.update(value=format_status_html("searching", lang), visible=True),
                gr.update(visible=False, open=False),
                DEFAULT_CITATIONS_PLACEHOLDER,
                DEFAULT_PASSAGES_PLACEHOLDER,
                gr.update(value=""),
                gr.update(interactive=False),
                True,
            )
            answer = active_pipeline.answer(
                cleaned_question, lang, history=prior_history
            )
    except Exception as exc:
        error_category = classify_error(exc)
        if error_category == "unexpected":
            logger.exception(
                "query_error category=%s lang=%s type=%s",
                error_category,
                lang,
                type(exc).__name__,
            )
        else:
            logger.error(
                "query_error category=%s lang=%s type=%s cause=%s",
                error_category,
                lang,
                type(exc).__name__,
                type(exc.__cause__).__name__ if exc.__cause__ else "None",
            )
        safe_message = format_safe_error_message(exc, language=lang)
        yield (
            gr.update(
                value=base_history + [{"role": "assistant", "content": safe_message}],
                visible=True,
            ),
            gr.update(visible=False),
            gr.update(value="", visible=False),
            gr.update(visible=False, open=False),
            DEFAULT_CITATIONS_PLACEHOLDER,
            DEFAULT_PASSAGES_PLACEHOLDER,
            gr.update(value=""),
            gr.update(interactive=True),
            False,
        )
        return

    # 3. Progressively render pure finalized Markdown (hide status bar immediately).
    final_md = format_assistant_message(answer)
    citations_md_val = format_citations_markdown(answer)
    passages_md_val = format_passages_markdown(answer)
    has_sources = not answer.is_refused and bool(answer.citations or answer.source_passages)

    progressive_frames = chunk_for_progressive_render(final_md, words_per_chunk=12)
    for frame in progressive_frames[:-1]:
        yield (
            gr.update(
                value=base_history + [{"role": "assistant", "content": frame}],
                visible=True,
            ),
            gr.update(visible=False),
            gr.update(value="", visible=False),
            gr.update(visible=False, open=False),
            citations_md_val,
            passages_md_val,
            gr.update(value=""),
            gr.update(interactive=False),
            True,
        )

    yield (
        gr.update(
            value=base_history + [{"role": "assistant", "content": final_md}],
            visible=True,
        ),
        gr.update(visible=False),
        gr.update(value="", visible=False),
        gr.update(visible=has_sources, open=False),
        citations_md_val,
        passages_md_val,
        gr.update(value=""),
        gr.update(interactive=True),
        False,
    )


def build_app(
    *,
    pipeline: Optional[QueryPipeline] = None,
) -> gr.Blocks:
    """Build and return the modern light/dark Gradio 6 Blocks interface."""

    def _toggle_sidebar(is_open: bool) -> tuple[bool, Any]:
        next_state = not bool(is_open)
        return next_state, gr.update(visible=next_state)

    def _switch_view(view: str) -> tuple[Any, ...]:
        is_chat = view == "chat"
        return (
            gr.update(visible=is_chat),
            gr.update(visible=not is_chat),
            gr.update(
                elem_classes=["crg-nav-btn", "crg-nav-active"]
                if is_chat
                else ["crg-nav-btn"]
            ),
            gr.update(
                elem_classes=["crg-nav-btn", "crg-nav-active"]
                if not is_chat
                else ["crg-nav-btn"]
            ),
        )

    def _switch_language(lang_code: str) -> tuple[Any, ...]:
        lang = "hi" if lang_code == "hi" else "en"
        suggestions = SUGGESTED_QUESTIONS[lang]
        return (
            lang,
            gr.update(
                elem_classes=["crg-lang-btn", "crg-lang-active"]
                if lang == "en"
                else ["crg-lang-btn"]
            ),
            gr.update(
                elem_classes=["crg-lang-btn", "crg-lang-active"]
                if lang == "hi"
                else ["crg-lang-btn"]
            ),
            build_welcome_html(lang),
            *[
                gr.update(value=format_suggestion_label(q, idx))
                for idx, q in enumerate(suggestions)
            ],
            gr.update(placeholder=COMPOSER_PLACEHOLDER[lang]),
            DISCLAIMER_CAPTION[lang],
        )

    def _on_new_chat() -> tuple[Any, ...]:
        return (
            gr.update(value=[], visible=False),
            gr.update(visible=True),
            gr.update(value="", visible=False),
            gr.update(visible=False, open=False),
            DEFAULT_CITATIONS_PLACEHOLDER,
            DEFAULT_PASSAGES_PLACEHOLDER,
            gr.update(value=""),
            gr.update(interactive=True),
            False,
        )

    def _on_stream_submit(
        question: str,
        lang_code: str,
        history: Optional[list[dict[str, Any]]],
        is_busy: bool,
    ) -> Iterator[tuple[Any, ...]]:
        yield from stream_query(
            question,
            lang_code,
            history,
            is_busy=is_busy,
            pipeline=pipeline,
        )

    def _make_suggestion_handler(index: int) -> Callable[..., Iterator[tuple[Any, ...]]]:
        def _handler(
            lang_code: str,
            history: Optional[list[dict[str, Any]]],
            is_busy: bool,
        ) -> Iterator[tuple[Any, ...]]:
            suggestion = get_suggestion_for_index(lang_code, index) or ""
            yield from stream_query(
                suggestion,
                lang_code,
                history,
                is_busy=is_busy,
                pipeline=pipeline,
            )

        return _handler

    with gr.Blocks(title=APP_TITLE) as demo:
        active_lang = gr.State(value="en")
        is_generating = gr.State(value=False)
        sidebar_open = gr.State(value=True)

        # Native flex two-column shell: sidebar occupies real space on desktop!
        with gr.Row(elem_id="crg-app-shell", elem_classes=["crg-app-shell"]):
            with gr.Column(
                visible=True,
                scale=0,
                min_width=0,
                elem_id="crg-sidebar",
                elem_classes=["crg-sidebar"],
            ) as sidebar_col:
                with gr.Row(elem_classes=["crg-sidebar-top"]):
                    gr.HTML(build_brand_html(), elem_classes=["crg-brand-wrap"])
                    sidebar_close_btn = gr.Button(
                        "✕",
                        elem_classes=["crg-sidebar-close-btn"],
                        min_width=0,
                    )
                new_chat_btn = gr.Button(
                    "+  New chat",
                    variant="secondary",
                    elem_classes=["crg-new-chat-btn"],
                    min_width=0,
                )
                gr.Markdown(
                    "Answers are grounded in official **RTI Act & Rules** and "
                    "**Consumer Protection Act & Rules**. Avoid sharing personal IDs, "
                    "phone numbers, or sensitive details.",
                    elem_classes=["crg-sidebar-note"],
                )

            with gr.Column(
                scale=1,
                min_width=0,
                elem_id="crg-main-pane",
                elem_classes=["crg-main-pane"],
            ):
                # Shared minimal header bar with persistent sidebar toggle
                with gr.Row(elem_id="crg-header-bar", elem_classes=["crg-header-bar"]):
                    with gr.Row(elem_id="crg-nav-group", elem_classes=["crg-nav-group"]):
                        sidebar_toggle_btn = gr.Button(
                            "☰",
                            elem_id="crg-sidebar-toggle",
                            elem_classes=["crg-sidebar-toggle"],
                            min_width=0,
                        )
                        nav_chat_btn = gr.Button(
                            "Ask Citizen Rights Guide",
                            elem_classes=["crg-nav-btn", "crg-nav-active"],
                            min_width=0,
                        )
                        nav_draft_btn = gr.Button(
                            "Generate RTI Draft",
                            elem_classes=["crg-nav-btn"],
                            min_width=0,
                        )
                    with gr.Row(
                        elem_id="crg-header-controls",
                        elem_classes=["crg-header-controls"],
                    ):
                        with gr.Row(
                            elem_id="crg-lang-segment",
                            elem_classes=["crg-lang-segment"],
                        ):
                            lang_en_btn = gr.Button(
                                "English",
                                elem_classes=["crg-lang-btn", "crg-lang-active"],
                                min_width=0,
                            )
                            lang_hi_btn = gr.Button(
                                "हिन्दी",
                                elem_classes=["crg-lang-btn"],
                                min_width=0,
                            )
                        gr.HTML(build_theme_toggle_html(), elem_classes=["crg-theme-wrap"])

                # Primary Chat View
                with gr.Column(
                    visible=True,
                    elem_id="crg-chat-shell",
                    elem_classes=["crg-chat-shell"],
                ) as chat_view:
                    with gr.Column(
                        visible=True,
                        elem_id="crg-welcome-wrap",
                        elem_classes=["crg-welcome-wrap"],
                    ) as welcome_wrap:
                        welcome_html = gr.HTML(
                            build_welcome_html("en"),
                            elem_classes=["crg-welcome-html"],
                        )
                        with gr.Column(
                            elem_id="crg-suggestion-grid",
                            elem_classes=["crg-suggestion-grid"],
                        ):
                            suggestion_btns: list[gr.Button] = [
                                gr.Button(
                                    format_suggestion_label(q, idx),
                                    elem_classes=["crg-suggestion-card"],
                                    min_width=0,
                                )
                                for idx, q in enumerate(SUGGESTED_QUESTIONS["en"])
                            ]

                    chatbot = gr.Chatbot(
                        label="Conversation",
                        show_label=False,
                        container=False,
                        visible=False,
                        layout="bubble",
                        autoscroll=True,
                        sanitize_html=True,
                        render_markdown=True,
                        buttons=["copy"],
                        elem_id="crg-chatbot",
                        elem_classes=["crg-chatbot"],
                    )

                    # Dedicated external processing status indicator (never inside history)
                    status_bar = gr.HTML(
                        value="",
                        visible=False,
                        elem_id="crg-status-bar",
                        elem_classes=["crg-status-bar"],
                    )

                    # Native collapsed-by-default Accordion for latest response sources
                    with gr.Accordion(
                        "Sources & Verbatim Passages",
                        open=False,
                        visible=False,
                        elem_id="crg-sources-accordion",
                        elem_classes=["crg-sources-accordion"],
                    ) as sources_accordion:
                        with gr.Tabs(elem_classes=["crg-source-tabs"]):
                            with gr.Tab("Citations"):
                                citations_md = gr.Markdown(
                                    value=DEFAULT_CITATIONS_PLACEHOLDER,
                                    buttons=["copy"],
                                    elem_classes=["crg-source-md"],
                                )
                            with gr.Tab("Source Passages"):
                                passages_md = gr.Markdown(
                                    value=DEFAULT_PASSAGES_PLACEHOLDER,
                                    buttons=["copy"],
                                    elem_classes=["crg-source-md"],
                                )

                    with gr.Column(
                        elem_id="crg-composer-outer",
                        elem_classes=["crg-composer-outer"],
                    ):
                        with gr.Column(
                            elem_id="crg-composer-box",
                            elem_classes=["crg-composer-box"],
                        ):
                            question_box = gr.Textbox(
                                label="Message",
                                show_label=False,
                                container=False,
                                placeholder=COMPOSER_PLACEHOLDER["en"],
                                lines=2,
                                max_lines=6,
                                elem_classes=["crg-composer-input"],
                            )
                            send_btn = gr.Button(
                                "↑",
                                elem_classes=["crg-send-btn"],
                                min_width=0,
                            )
                        disclaimer_md = gr.Markdown(
                            DISCLAIMER_CAPTION["en"],
                            elem_classes=["crg-disclaimer-caption"],
                        )

                # RTI Draft Generator View (unified design system)
                with gr.Column(
                    visible=False,
                    elem_id="crg-draft-shell",
                    elem_classes=["crg-draft-shell"],
                ) as draft_view:
                    gr.HTML('<h1 class="crg-draft-title">Generate RTI Draft</h1>')
                    gr.Markdown(
                        "Create a structured **Section 6(1) RTI Act, 2005** draft in English or "
                        "Hindi. Uses a deterministic template (no LLM) and stays in memory only.",
                        elem_classes=["crg-draft-subtitle"],
                    )
                    with gr.Row():
                        with gr.Column(scale=3, elem_classes=["crg-draft-card"]):
                            draft_lang = gr.Radio(
                                choices=LANGUAGE_CHOICES,
                                value="English",
                                label="Template Language",
                            )
                            gr.Markdown("Applicant", elem_classes=["crg-section-label"])
                            with gr.Row():
                                applicant_name = gr.Textbox(
                                    label="Applicant Name *",
                                    placeholder="Aarav Sharma",
                                )
                                applicant_contact = gr.Textbox(
                                    label="Contact (optional)",
                                    placeholder="email / phone",
                                )
                            applicant_address = gr.Textbox(
                                label="Postal Address *",
                                placeholder="Flat 101, Example Residency, New Delhi - 110001",
                                lines=2,
                            )
                            gr.Markdown(
                                "Public Authority & PIO",
                                elem_classes=["crg-section-label"],
                            )
                            public_authority = gr.Textbox(
                                label="Public Authority Name *",
                                placeholder="Ministry / Department / Municipal Corporation",
                            )
                            pio_address = gr.Textbox(
                                label="PIO Designation & Office Address *",
                                placeholder="Central/State PIO, Office Address, PIN",
                                lines=2,
                            )
                            gr.Markdown("Request Details", elem_classes=["crg-section-label"])
                            with gr.Row():
                                draft_subject = gr.Textbox(
                                    label="Subject (optional)",
                                    placeholder="Status of road repair work",
                                )
                                period_covered = gr.Textbox(
                                    label="Period Covered (optional)",
                                    placeholder="01 Jan 2025 - 31 Dec 2025",
                                )
                            information_sought = gr.Textbox(
                                label="Specific Information / Records Sought *",
                                placeholder="1. Copy of approved work order...\n2. Completion date...",
                                lines=4,
                            )
                            with gr.Row():
                                fee_status = gr.Radio(
                                    choices=FEE_STATUS_CHOICES,
                                    value=FEE_STATUS_LABEL_FEE_PAYING,
                                    label="Fee / BPL Status *",
                                )
                                preferred_format = gr.Textbox(
                                    label="Preferred Format (optional)",
                                    placeholder="Certified copies / Inspection",
                                )
                            payment_details = gr.Textbox(
                                label="Payment Reference / Mode (optional, fee-paying only)",
                                placeholder="Indian Postal Order / Demand Draft / Online receipt",
                                visible=True,
                            )
                            with gr.Row():
                                generate_draft_btn = gr.Button(
                                    "Generate Draft",
                                    variant="primary",
                                    scale=2,
                                    elem_classes=["crg-primary-btn"],
                                )
                                clear_draft_btn = gr.Button(
                                    "Clear Form",
                                    variant="secondary",
                                    scale=1,
                                    elem_classes=["crg-secondary-btn"],
                                )

                        with gr.Column(scale=2, elem_classes=["crg-draft-card"]):
                            draft_status_md = gr.Markdown(
                                value="",
                                elem_classes=["crg-status-line"],
                            )
                            draft_preview = gr.Textbox(
                                label="Draft Preview (Verify Before Submission)",
                                lines=22,
                                interactive=False,
                                buttons=["copy"],
                                elem_classes=["crg-draft-preview"],
                            )
                            draft_download = gr.File(
                                label="Download Draft (.txt)",
                                interactive=False,
                            )

        # Event wiring
        sidebar_toggle_btn.click(
            fn=_toggle_sidebar,
            inputs=[sidebar_open],
            outputs=[sidebar_open, sidebar_col],
            show_progress="hidden",
        )
        sidebar_close_btn.click(
            fn=lambda: (False, gr.update(visible=False)),
            inputs=[],
            outputs=[sidebar_open, sidebar_col],
            show_progress="hidden",
        )

        stream_outputs = [
            chatbot,
            welcome_wrap,
            status_bar,
            sources_accordion,
            citations_md,
            passages_md,
            question_box,
            send_btn,
            is_generating,
        ]
        question_box.submit(
            fn=_on_stream_submit,
            inputs=[question_box, active_lang, chatbot, is_generating],
            outputs=stream_outputs,
        )
        send_btn.click(
            fn=_on_stream_submit,
            inputs=[question_box, active_lang, chatbot, is_generating],
            outputs=stream_outputs,
        )
        for idx, btn in enumerate(suggestion_btns):
            btn.click(
                fn=_make_suggestion_handler(idx),
                inputs=[active_lang, chatbot, is_generating],
                outputs=stream_outputs,
            )
        new_chat_btn.click(
            fn=_on_new_chat,
            inputs=[],
            outputs=stream_outputs,
            show_progress="hidden",
        )

        nav_outputs = [chat_view, draft_view, nav_chat_btn, nav_draft_btn]
        nav_chat_btn.click(
            fn=lambda: _switch_view("chat"),
            inputs=[],
            outputs=nav_outputs,
            show_progress="hidden",
        )
        nav_draft_btn.click(
            fn=lambda: _switch_view("draft"),
            inputs=[],
            outputs=nav_outputs,
            show_progress="hidden",
        )

        lang_outputs = [
            active_lang,
            lang_en_btn,
            lang_hi_btn,
            welcome_html,
            *suggestion_btns,
            question_box,
            disclaimer_md,
        ]
        lang_en_btn.click(
            fn=lambda: _switch_language("en"),
            inputs=[],
            outputs=lang_outputs,
            show_progress="hidden",
        )
        lang_hi_btn.click(
            fn=lambda: _switch_language("hi"),
            inputs=[],
            outputs=lang_outputs,
            show_progress="hidden",
        )

        fee_status.change(
            fn=handle_fee_status_change,
            inputs=[fee_status],
            outputs=[payment_details],
        )
        generate_draft_btn.click(
            fn=handle_generate_rti_draft,
            inputs=[
                draft_lang,
                applicant_name,
                applicant_address,
                applicant_contact,
                public_authority,
                pio_address,
                draft_subject,
                information_sought,
                period_covered,
                fee_status,
                payment_details,
                preferred_format,
            ],
            outputs=[draft_preview, draft_download, draft_status_md],
        )
        clear_draft_btn.click(
            fn=handle_clear_rti_draft,
            inputs=[],
            outputs=[
                draft_lang,
                applicant_name,
                applicant_address,
                applicant_contact,
                public_authority,
                pio_address,
                draft_subject,
                information_sought,
                period_covered,
                fee_status,
                payment_details,
                preferred_format,
                draft_preview,
                draft_download,
                draft_status_md,
            ],
        )

    return demo


def main() -> int:
    """Launch the modern light/dark Gradio web server and close MongoDB on exit."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    missing = _check_missing_env_vars()
    if missing:
        names = ", ".join(missing)
        print(
            f"[Citizen Rights Guide] Warning: Missing environment variable(s): {names}. "
            "Configure '.env' (see '.env.example') to enable live retrieval and answers.",
            file=sys.stderr,
        )

    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = os.getenv("GRADIO_SERVER_PORT", "7860").strip()
    server_port = int(raw_port) if raw_port.isdigit() else 7860

    demo = build_app()
    try:
        demo.launch(
            server_name=server_name,
            server_port=server_port,
            share=False,
            theme=build_dark_theme(),
            css_paths=[STYLES_PATH] if STYLES_PATH.is_file() else None,
            head=build_head_html(),
            footer_links=[],
        )
        return 0
    finally:
        reset_default_pipeline()
        close_mongo_client()


if __name__ == "__main__":
    raise SystemExit(main())
