"""UI constants, localization, SVG icons, and safe HTML renderers for Citizen Rights Guide."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Optional

from src.llm import (
    CitationInfo,
    GeneratedAnswer,
    HINDI_DISCLAIMER_NOTE,
    MANDATORY_DISCLAIMER,
    format_citation_date,
)

APP_DIR: Path = Path(__file__).resolve().parent
STYLES_PATH: Path = APP_DIR / "styles.css"
CLIENT_JS_PATH: Path = APP_DIR / "client.js"

# Minimal, crisp inline SVG icons (stroke-only, inherits currentColor).
SCALE_ICON_SVG: str = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3v18"/><path d="M5 7h14"/><path d="m5 7-3 7h6l-3-7Z"/>'
    '<path d="m19 7-3 7h6l-3-7Z"/><path d="M8 21h8"/></svg>'
)

SUN_ICON_SVG: str = (
    '<span class="crg-icon-sun" aria-hidden="true">'
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/>'
    '<path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/>'
    '<path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/>'
    '<path d="m19.07 4.93-1.41 1.41"/></svg></span>'
)

MOON_ICON_SVG: str = (
    '<span class="crg-icon-moon" aria-hidden="true">'
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg></span>'
)

SUGGESTED_QUESTIONS: dict[str, list[str]] = {
    "en": [
        "How do I file an RTI application?",
        "What is the RTI application fee?",
        "What if my RTI application gets no reply?",
        "How do I file a consumer complaint?",
        "What are my consumer rights?",
        "How do I appeal an RTI decision?",
    ],
    "hi": [
        "RTI आवेदन कैसे करें?",
        "RTI आवेदन का शुल्क कितना है?",
        "RTI का जवाब न मिले तो क्या करें?",
        "उपभोक्ता शिकायत कैसे करें?",
        "मेरे उपभोक्ता अधिकार क्या हैं?",
        "RTI की अपील कैसे करें?",
    ],
}

# Subtle icon glyphs prefixed on suggestion cards (clean, uniform, monochrome-friendly).
SUGGESTION_CARD_PREFIXES: tuple[str, ...] = ("📄", "₹", "⏱", "📝", "⚖", "↪")

WELCOME_COPY: dict[str, tuple[str, str]] = {
    "en": (
        "How can I help you today?",
        "Ask about India's RTI Act & Rules or Consumer Protection Act & Rules. "
        "Every answer cites official sections, document dates, and source text.",
    ),
    "hi": (
        "आज मैं आपकी कैसे सहायता कर सकता हूँ?",
        "भारत के RTI अधिनियम/नियम और उपभोक्ता संरक्षण अधिनियम/नियम के बारे में पूछें। "
        "हर उत्तर में आधिकारिक धाराएँ, दिनांक और मूल स्रोत अंश दिए जाते हैं।",
    ),
}

COMPOSER_PLACEHOLDER: dict[str, str] = {
    "en": "Ask about RTI applications, deadlines, fees, or consumer complaints...",
    "hi": "RTI आवेदन, समय सीमा, शुल्क या उपभोक्ता शिकायत के बारे में पूछें...",
}

DISCLAIMER_CAPTION: dict[str, str] = {
    "en": f"{MANDATORY_DISCLAIMER}. Verify details against the cited official source passages.",
    "hi": f"{HINDI_DISCLAIMER_NOTE} · {MANDATORY_DISCLAIMER}.",
}

STAGE_LABELS: dict[str, dict[str, str]] = {
    "understanding": {
        "en": "Understanding your question",
        "hi": "आपका प्रश्न समझा जा रहा है",
    },
    "searching": {
        "en": "Searching legal documents",
        "hi": "कानूनी दस्तावेज़ खोजे जा रहे हैं",
    },
    "generating": {
        "en": "Generating response",
        "hi": "उत्तर तैयार किया जा रहा है",
    },
    "validating": {
        "en": "Validating response",
        "hi": "उत्तर की पुष्टि की जा रही है",
    },
}

# Allowed HTML tags inside gr.Chatbot when rendering collapsed per-message sources.
CHATBOT_ALLOWED_TAGS: list[str] = [
    "details",
    "summary",
    "div",
    "span",
    "a",
    "p",
    "ul",
    "ol",
    "li",
    "strong",
    "em",
    "code",
    "pre",
    "blockquote",
    "br",
    "hr",
    "h1",
    "h2",
    "h3",
    "h4",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
]


def is_safe_http_url(url: str) -> bool:
    """Allow only standard http/https links when rendering source URLs."""
    lowered = url.strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def build_head_html() -> str:
    """Return `<meta>` and inline client script loaded from `app/client.js`."""
    script_text = ""
    if CLIENT_JS_PATH.is_file():
        script_text = CLIENT_JS_PATH.read_text(encoding="utf-8")
    return (
        '<meta name="color-scheme" content="dark light">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<script>\n{script_text}\n</script>\n"
    )


def build_brand_html() -> str:
    """Render minimal sidebar branding header."""
    return (
        '<div class="crg-brand">'
        f'<div class="crg-brand-icon" aria-hidden="true">{SCALE_ICON_SVG}</div>'
        "<div>"
        '<div class="crg-brand-title">Citizen Rights Guide</div>'
        '<div class="crg-brand-sub">RTI &amp; Consumer Protection</div>'
        "</div>"
        "</div>"
    )


def build_theme_toggle_html() -> str:
    """Render the compact sun/moon theme toggle button."""
    return (
        '<button type="button" class="crg-theme-toggle" '
        'onclick="window.crgToggleTheme()" '
        'title="Toggle light/dark theme" '
        'aria-label="Toggle light/dark theme">'
        f"{SUN_ICON_SVG}{MOON_ICON_SVG}"
        "</button>"
    )


def build_welcome_html(language_code: str) -> str:
    """Render the centered empty-state welcome icon, heading, and description."""
    lang = "hi" if language_code == "hi" else "en"
    heading, subtitle = WELCOME_COPY[lang]
    return (
        '<div class="crg-welcome-inner">'
        f'<div class="crg-welcome-icon" aria-hidden="true">{SCALE_ICON_SVG}</div>'
        f'<h1 class="crg-welcome-title">{html.escape(heading)}</h1>'
        f'<p class="crg-welcome-sub">{html.escape(subtitle)}</p>'
        "</div>"
    )


def format_suggestion_label(question: str, index: int) -> str:
    """Prefix a suggestion button with its matching minimal glyph."""
    prefix = SUGGESTION_CARD_PREFIXES[index % len(SUGGESTION_CARD_PREFIXES)]
    return f"{prefix}  {question}"


def format_status_html(stage_key: str, language_code: str) -> str:
    """Render a subtle pulsing-dot processing indicator for an active backend stage."""
    lang = "hi" if language_code == "hi" else "en"
    label = STAGE_LABELS.get(stage_key, STAGE_LABELS["generating"])[lang]
    return (
        '<div class="crg-status-indicator" role="status" aria-live="polite">'
        '<span class="crg-dots" aria-hidden="true"><span></span><span></span><span></span></span>'
        f"<span>{html.escape(label)}…</span>"
        "</div>"
    )


def _format_citation_html(index: int, citation: CitationInfo, language_code: str) -> str:
    """Render one escaped citation line for the collapsed per-message sources panel."""
    parts: list[str] = []
    if citation.section_number:
        parts.append(f"<strong>{html.escape(citation.section_number)}</strong>")
    if citation.section_title:
        parts.append(html.escape(citation.section_title))
    title_line = " — ".join(parts) if parts else f"<strong>{html.escape(citation.document_title)}</strong>"

    date_text = format_citation_date(
        citation.document_date, citation.act_year, language=language_code
    )
    meta_bits = [html.escape(citation.document_title), html.escape(date_text)]
    if citation.formatted_pages:
        meta_bits.append(html.escape(citation.formatted_pages))
    if is_safe_http_url(citation.source_url):
        safe_url = html.escape(citation.source_url, quote=True)
        meta_bits.append(
            f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">Official Source</a>'
        )
    return f'<div class="crg-citation-item">{index}. {title_line}<br>{" · ".join(meta_bits)}</div>'


def format_inline_sources_html(answer: GeneratedAnswer) -> str:
    """Build a collapsed-by-default `<details>` block attached to an assistant reply."""
    if answer.is_refused or (not answer.citations and not answer.source_passages):
        return ""

    lang = "hi" if answer.language == "hi" else "en"
    count = len(answer.citations)
    if lang == "hi":
        summary = f"स्रोत और मूल अंग्रेज़ी अंश ({count})" if count else "मूल स्रोत अंश"
        cites_heading = "उद्धृत धाराएँ और दस्तावेज़"
        passages_heading = "मूल अंग्रेज़ी स्रोत अंश (सत्यापन हेतु)"
    else:
        summary = (
            f"Sources &amp; verbatim passages ({count})"
            if count
            else "Verbatim source passages"
        )
        cites_heading = "Cited Sections"
        passages_heading = "Original English Source Text"

    body_parts: list[str] = []
    if answer.citations:
        body_parts.append(f'<div class="crg-inline-sources-section-title">{cites_heading}</div>')
        for idx, citation in enumerate(answer.citations, start=1):
            body_parts.append(_format_citation_html(idx, citation, lang))

    if answer.source_passages:
        body_parts.append(f'<div class="crg-inline-sources-section-title">{passages_heading}</div>')
        has_labels = len(answer.passage_labels) == len(answer.source_passages)
        align_citations = len(answer.source_passages) == len(answer.citations)
        for idx, passage in enumerate(answer.source_passages, start=1):
            if has_labels and answer.passage_labels[idx - 1].strip():
                label = answer.passage_labels[idx - 1].strip()
            elif align_citations:
                cit = answer.citations[idx - 1]
                bits = [b for b in (cit.section_number, cit.document_title) if b]
                label = ", ".join(bits) if bits else f"Passage {idx}"
            else:
                label = f"Passage {idx}"
            body_parts.append(
                '<div class="crg-passage-box">'
                f'<div class="crg-passage-label">{html.escape(label)}</div>'
                f"{html.escape(passage)}"
                "</div>"
            )

    return (
        '<details class="crg-inline-sources">'
        f"<summary>{summary}</summary>"
        f'<div class="crg-inline-sources-body">{"".join(body_parts)}</div>'
        "</details>"
    )


def chunk_for_progressive_render(text: str, *, words_per_chunk: int = 10) -> list[str]:
    """Split finalized validated text into smooth word-group increments.

    Preserves Markdown newlines and formatting cleanly while avoiding
    character-by-character flicker or artificial sleeps.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    tokens = re.findall(r"\S+\s*", cleaned)
    if len(tokens) <= words_per_chunk:
        return [cleaned]
    chunks: list[str] = []
    current = ""
    for idx in range(0, len(tokens), words_per_chunk):
        current += "".join(tokens[idx : idx + words_per_chunk])
        chunks.append(current)
    return chunks


def get_suggestion_for_index(language_code: str, index: int) -> Optional[str]:
    """Return the exact suggestion text for `(language_code, index)`."""
    lang = "hi" if language_code == "hi" else "en"
    items = SUGGESTED_QUESTIONS[lang]
    if 0 <= index < len(items):
        return items[index]
    return None
