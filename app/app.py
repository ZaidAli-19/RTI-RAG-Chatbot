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

logger = logging.getLogger(__name__)
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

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
    check_dispute_outcome_query,
    check_prompt_injection,
    format_citation_date,
    format_unverified_number_warning,
    normalize_conversation_history,
    strip_disclaimer_occurrences,
)
from src.llm.generator import _build_guardrail_refusal_answer
from src.retrieval import (
    BM25Retriever,
    DEFAULT_CHUNKING_STRATEGY,
    DEFAULT_SIMILARITY_THRESHOLD,
    HybridRetriever,
    VectorRetriever,
)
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


_CUSTOM_CSS: str = """
/* === Minimal Gemini-Style Dark CSS (Zero Layout Hacks / Zero Overlap) === */
html, body, .gradio-container {
    background: #131314 !important;
    color: #e3e3e3 !important;
    font-family: "Inter", "Noto Sans Devanagari", system-ui, -apple-system, sans-serif !important;
    -webkit-font-smoothing: antialiased;
}
footer {
    display: none !important;
}

/* Subtle dark scrollbars */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: transparent;
}
::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.14);
    border-radius: 999px;
}

/* Left Sidebar: calm, clean, natural spacing */
.crg-sidebar {
    background: #1a1b1e !important;
    border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
}
.crg-brand {
    padding: 0.25rem 0 0.75rem 0;
}
.crg-brand-title {
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: #f1f3f4;
    line-height: 1.25;
}
.crg-brand-sub {
    font-size: 0.78rem;
    color: #9aa0a6;
    margin-top: 2px;
}
.crg-new-chat-btn button {
    border-radius: 999px !important;
    font-weight: 500 !important;
}
.crg-sidebar-note {
    font-size: 0.76rem;
    color: #80868b;
    line-height: 1.5;
    padding-top: 0.5rem;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
}
.crg-sidebar-note p {
    margin: 0 !important;
}

/* Centered single-column chat container */
.crg-chat-shell {
    max-width: 820px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 0 0.5rem !important;
    gap: 0.75rem !important;
}
.crg-draft-shell {
    max-width: 1060px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 0 0.5rem !important;
}

/* Top tabs: quiet & minimal */
.crg-tabs > div[role="tablist"] {
    border-bottom: 1px solid rgba(255, 255, 255, 0.07) !important;
    justify-content: center;
    gap: 0.5rem;
}
.crg-tabs button[role="tab"] {
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: #9aa0a6 !important;
    padding: 0.5rem 0.9rem !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    background: transparent !important;
}
.crg-tabs button[role="tab"][aria-selected="true"] {
    color: #e3e3e3 !important;
    border-bottom-color: #8ab4f8 !important;
}

/* Open Gemini-style chatbot stream */
.crg-chatbot {
    background: transparent !important;
    border: none !important;
}
.crg-chatbot [data-testid="user"] {
    background: #282a2c !important;
    border: none !important;
    border-radius: 18px !important;
    color: #f1f3f4 !important;
}
.crg-chatbot [data-testid="bot"] {
    background: transparent !important;
    border: none !important;
    color: #e3e3e3 !important;
    line-height: 1.72 !important;
}
.crg-chatbot [data-testid="bot"] p,
.crg-chatbot [data-testid="bot"] li {
    line-height: 1.72 !important;
}
.crg-chatbot code {
    font-family: "JetBrains Mono", ui-monospace, monospace !important;
    font-size: 0.85em !important;
}

/* Minimal empty greeting */
.crg-empty-state {
    max-width: 520px;
    margin: 2rem auto 0.75rem auto;
    text-align: center;
    padding: 0 1rem;
}
.crg-empty-state h2 {
    font-size: 1.75rem;
    font-weight: 500;
    letter-spacing: -0.025em;
    color: #e3e3e3;
    margin: 0 0 0.5rem 0;
}
.crg-empty-state p {
    font-size: 0.92rem;
    color: #9aa0a6;
    line-height: 1.55;
    margin: 0;
}

/* Starter chips */
.crg-chatbot .example {
    background: #1e1f20 !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 14px !important;
    color: #d7dbe0 !important;
}
.crg-chatbot .example:hover {
    background: #282a2c !important;
    border-color: rgba(138, 180, 248, 0.4) !important;
}

/* Subtle disclaimer caption below composer */
.crg-disclaimer-caption {
    text-align: center !important;
    font-size: 0.75rem !important;
    color: #80868b !important;
}
.crg-disclaimer-caption p {
    margin: 0 !important;
    color: #80868b !important;
}

/* Clean sources accordion below chat */
.crg-sources-accordion {
    background: #1a1b1e !important;
    border: 1px solid rgba(255, 255, 255, 0.07) !important;
    border-radius: 14px !important;
}
.crg-status-line {
    font-size: 0.80rem !important;
    color: #9aa0a6 !important;
}
.crg-status-line p {
    margin: 0 !important;
}
.crg-source-md {
    font-size: 0.86rem !important;
    color: #cfd5dd !important;
    line-height: 1.6 !important;
}
.crg-source-md code {
    font-family: "JetBrains Mono", ui-monospace, monospace !important;
    font-size: 0.8em !important;
    color: #a8c7fa !important;
}
.crg-source-md blockquote {
    border-left: 2px solid #8ab4f8 !important;
    background: #151618 !important;
    border-radius: 0 8px 8px 0 !important;
    padding: 0.55rem 0.85rem !important;
    margin: 0.45rem 0 0.85rem 0 !important;
    color: #c7cdd6 !important;
}

/* RTI Draft tab */
.crg-draft-subtitle {
    color: #9aa0a6 !important;
    font-size: 0.88rem !important;
    margin-bottom: 0.5rem !important;
}
.crg-draft-subtitle p {
    margin: 0 !important;
}
.crg-section-label {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: #8ab4f8 !important;
    margin-top: 0.5rem !important;
}
.crg-section-label p {
    margin: 0 !important;
}
.crg-draft-preview textarea {
    font-family: "JetBrains Mono", "Noto Sans Devanagari", ui-monospace, monospace !important;
    font-size: 0.82rem !important;
    line-height: 1.55 !important;
}
"""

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


def build_app(
    *,
    pipeline: Optional[QueryPipeline] = None,
) -> gr.Blocks:
    """Build and return the dark-mode Gradio 6 Blocks interface."""

    def _on_submit(
        question: str,
        language_label: str,
        history: Optional[list[dict[str, str]]],
    ) -> tuple[list[dict[str, str]], str, str, str, str]:
        return handle_query(
            question,
            language_label,
            history,
            pipeline=pipeline,
        )

    def _on_example_select(
        evt: gr.SelectData,
        history: Optional[list[dict[str, str]]],
    ) -> tuple[list[dict[str, str]], str, str, str, str, str]:
        raw_value = evt.value
        question = ""
        if isinstance(raw_value, dict):
            msg = raw_value.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("text"), str):
                question = msg["text"]
            elif isinstance(raw_value.get("text"), str):
                question = raw_value["text"]
        elif isinstance(raw_value, str):
            question = raw_value

        detected_lang = _detect_example_language(question)
        updated_hist, citations_md, passages_md, status_md, cleared = handle_query(
            question,
            detected_lang,
            history,
            pipeline=pipeline,
        )
        return updated_hist, citations_md, passages_md, status_md, cleared, detected_lang

    with gr.Blocks(title=APP_TITLE) as demo:
        with gr.Sidebar(
            position="left",
            open=True,
            width=250,
            elem_classes=["crg-sidebar"],
        ):
            gr.HTML(
                "<div class='crg-brand'>"
                "<div class='crg-brand-title'>Citizen Rights Guide</div>"
                "<div class='crg-brand-sub'>RTI &amp; Consumer Protection</div>"
                "</div>"
            )
            new_chat_btn = gr.Button(
                "+  New chat",
                variant="secondary",
                elem_classes=["crg-new-chat-btn"],
            )
            language_radio = gr.Radio(
                choices=LANGUAGE_CHOICES,
                value="English",
                label="Response Language",
            )
            gr.Markdown(
                "Grounded on official **RTI Act/Rules** & **Consumer Protection "
                "Act/Rules**. Avoid entering personal IDs or phone numbers.",
                elem_classes=["crg-sidebar-note"],
            )

        with gr.Tabs(elem_classes=["crg-tabs"]):
            with gr.Tab("Ask Citizen Rights Guide"):
                with gr.Column(elem_classes=["crg-chat-shell"]):
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        show_label=False,
                        container=False,
                        layout="bubble",
                        height=470,
                        buttons=["copy"],
                        placeholder=CHAT_EMPTY_PLACEHOLDER,
                        examples=CHAT_STARTER_EXAMPLES,
                        elem_classes=["crg-chatbot"],
                    )
                    question_box = gr.Textbox(
                        label="Your Question / आपका प्रश्न",
                        show_label=False,
                        container=False,
                        placeholder="Ask Citizen Rights Guide (English or Hindi)...",
                        lines=1,
                        max_lines=4,
                        submit_btn="Send",
                    )
                    gr.Markdown(
                        f"{MANDATORY_DISCLAIMER}. · {HINDI_DISCLAIMER_NOTE}",
                        elem_classes=["crg-disclaimer-caption"],
                    )
                    with gr.Accordion(
                        "Sources & Verbatim Passages",
                        open=False,
                        elem_classes=["crg-sources-accordion"],
                    ):
                        status_md = gr.Markdown(
                            value="",
                            elem_classes=["crg-status-line"],
                        )
                        with gr.Tabs():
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

                outputs = [chatbot, citations_md, passages_md, status_md, question_box]
                question_box.submit(
                    fn=_on_submit,
                    inputs=[question_box, language_radio, chatbot],
                    outputs=outputs,
                )
                chatbot.example_select(
                    fn=_on_example_select,
                    inputs=[chatbot],
                    outputs=outputs + [language_radio],
                )
                new_chat_btn.click(
                    fn=handle_clear,
                    inputs=[],
                    outputs=outputs,
                )

            with gr.Tab("Generate RTI Draft"):
                with gr.Column(elem_classes=["crg-draft-shell"]):
                    gr.Markdown(
                        "Draft a **Section 6(1) RTI Act, 2005** application in English or "
                        "Hindi. Deterministic template (no LLM); stays in memory only.",
                        elem_classes=["crg-draft-subtitle"],
                    )
                    with gr.Row():
                        with gr.Column(scale=3):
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
                            gr.Markdown(
                                "Request Details",
                                elem_classes=["crg-section-label"],
                            )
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
                                    "Generate Draft", variant="primary", scale=2
                                )
                                clear_draft_btn = gr.Button(
                                    "Clear Form", variant="secondary", scale=1
                                )

                        with gr.Column(scale=2):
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
    """Launch the dark-mode Gradio web server and close MongoDB cleanly on exit."""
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
            css=_CUSTOM_CSS,
            head=_FORCE_DARK_HEAD,
        )
        return 0
    finally:
        reset_default_pipeline()
        close_mongo_client()


if __name__ == "__main__":
    raise SystemExit(main())
