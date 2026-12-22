"""Pure-Python conversation history normalization and windowing (Story 8.1).

Prepares bounded, sanitized session turns from Gradio 6 `gr.Chatbot` state for
downstream query rewriting (Story 8.2) and prompt context (Story 8.3). Uses
standard library only and never persists chat history to disk or MongoDB.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

from src.llm.models import HINDI_DISCLAIMER_NOTE, MANDATORY_DISCLAIMER

ALLOWED_HISTORY_ROLES: frozenset[str] = frozenset({"user", "assistant"})
DEFAULT_MAX_HISTORY_TURNS: int = 4
DEFAULT_MAX_HISTORY_CHARS: int = 2400

# Markdown-wrapped or plain mandatory disclaimer lines.
_DISCLAIMER_LINE_RE = re.compile(
    r"^\s*(?:[*_]{1,2}\s*)?(?:[-—]\s*)?"
    + re.escape(MANDATORY_DISCLAIMER)
    + r"\.?(?:\s*[*_]{1,2})?\s*$",
    re.IGNORECASE,
)
_HINDI_DISCLAIMER_LINE_RE = re.compile(
    r"^\s*(?:[*_]{1,2}\s*)?(?:[-—]\s*)?"
    + re.escape(HINDI_DISCLAIMER_NOTE)
    + r"(?:\s*[*_]{1,2})?\s*$"
)
_SOURCES_HEADER_RE = re.compile(
    r"^\s*(?:[*_]{1,2})?(?:स्रोत\s*/\s*Sources:|Sources:)(?:[*_]{1,2})?\s*$",
    re.IGNORECASE,
)
_WARNING_LINE_RE = re.compile(
    r"^\s*(?:>\s*)?(?:\*\*Warning:\*\*\s*)?"
    r"(?:Verification note:|सत्यापन चेतावनी:)",
    re.IGNORECASE,
)
_SOURCE_BULLET_RE = re.compile(r"^\s*[-*]\s+")

# Safe runtime error messages emitted by `app.app.format_safe_error_message`.
_EXCLUDED_ERROR_PREFIXES: tuple[str, ...] = (
    "service configuration is incomplete.",
    "there is a configuration or request validation issue.",
    "too many requests were sent in a short time.",
    "the request timed out while waiting for an external service.",
    "unable to reach the document database right now.",
    "the search service is temporarily unavailable.",
    "the answer generation service is temporarily unavailable.",
    "an external service is temporarily unavailable.",
    "something went wrong while processing your question.",
    "this information was not found in the documents.",
    "not found in the documents",
    "दस्तावेज़ों में यह जानकारी उपलब्ध नहीं है",
    "सेवा कॉन्फ़िगरेशन या इनपुट में समस्या आई।",
    "अभी अनुरोध सीमा (rate limit) पूरी हो गई है।",
    "बाहरी सेवा से उत्तर मिलने में समय समाप्त हो गया।",
    "दस्तावेज़ डेटाबेस से अभी संपर्क नहीं हो पा रहा है।",
    "खोज (embedding) सेवा अभी उपलब्ध नहीं है।",
    "उत्तर तैयार करने वाली सेवा अभी उपलब्ध नहीं है।",
    "एक आवश्यक बाहरी सेवा अभी उपलब्ध नहीं है।",
    "आपका अनुरोध संसाधित करते समय एक तकनीकी समस्या आई।",
)

# Refusal banner headings emitted by `app.app.format_assistant_message`.
_EXCLUDED_REFUSAL_HEADERS: tuple[str, ...] = (
    "**not found in indexed documents**",
    "**insufficient source context**",
    "**request blocked by safety guardrail**",
    "**cannot predict legal dispute outcomes**",
    "**दस्तावेज़ों में उपलब्ध नहीं**",
    "**पर्याप्त स्रोत जानकारी नहीं मिली**",
    "**सुरक्षा नियम के कारण अनुरोध रोका गया**",
    "**कानूनी विवाद के नतीजे की भविष्यवाणी नहीं की जा सकती**",
)


def _extract_text_content(content: Any) -> str:
    """Safely extract plain text from Gradio 6 message `content` payloads."""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        text_val = content.get("text")
        if isinstance(text_val, str):
            item_type = content.get("type")
            if item_type is None or item_type == "text":
                return text_val
        return ""
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            extracted = _extract_text_content(item).strip()
            if extracted:
                parts.append(extracted)
        return "\n".join(parts)
    return ""


def _is_excluded_assistant_turn(text: str) -> bool:
    """Return True for prior safe error notices or refusal banner messages."""
    lowered = text.strip().lower()
    if any(lowered.startswith(prefix) for prefix in _EXCLUDED_ERROR_PREFIXES):
        return True
    first_line = lowered.splitlines()[0].strip() if lowered else ""
    if first_line in _EXCLUDED_REFUSAL_HEADERS:
        return True
    return False


def _strip_assistant_boilerplate(text: str) -> str:
    """Strip UI-only footers, warnings, inline sources, and disclaimers."""
    # Remove collapsed per-message <details class="crg-inline-sources">...</details>.
    without_details = re.sub(
        r"<details\b[^>]*class=[\"'][^\"']*crg-inline-sources[^\"']*[\"'][^>]*>.*?</details>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    lines = without_details.splitlines()
    kept: list[str] = []
    in_sources_block = False

    for line in lines:
        stripped = line.strip()

        if _SOURCES_HEADER_RE.match(stripped):
            in_sources_block = True
            continue

        if in_sources_block:
            if _SOURCE_BULLET_RE.match(line):
                continue
            if not stripped:
                in_sources_block = False
                continue
            in_sources_block = False

        if _DISCLAIMER_LINE_RE.match(stripped):
            continue
        if _HINDI_DISCLAIMER_LINE_RE.match(stripped):
            continue
        if _WARNING_LINE_RE.match(line):
            continue

        kept.append(line.rstrip())

    cleaned = "\n".join(kept).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def normalize_conversation_history(
    history: Optional[Sequence[Mapping[str, Any]]],
    *,
    max_turns: int = DEFAULT_MAX_HISTORY_TURNS,
    max_chars: int = DEFAULT_MAX_HISTORY_CHARS,
) -> list[dict[str, str]]:
    """Normalize, sanitize, and bound Gradio conversation history.

    Args:
        history: Optional sequence of message mappings (`{"role": ..., "content": ...}`).
        max_turns: Maximum number of recent user/assistant exchanges to retain
            (up to `max_turns * 2` messages).
        max_chars: Maximum total character budget across retained messages.

    Returns:
        Chronologically ordered list of `{"role": "user"|"assistant", "content": str}`.
    """
    if max_turns < 0:
        raise ValueError("'max_turns' must be >= 0.")
    if max_chars < 0:
        raise ValueError("'max_chars' must be >= 0.")

    if not history or max_turns == 0 or max_chars == 0:
        return []

    sanitized: list[dict[str, str]] = []
    for entry in history:
        if not isinstance(entry, Mapping):
            continue
        raw_role = entry.get("role")
        if not isinstance(raw_role, str):
            continue
        role = raw_role.strip().lower()
        if role not in ALLOWED_HISTORY_ROLES:
            continue

        text = _extract_text_content(entry.get("content")).strip()
        if not text:
            continue

        if role == "assistant":
            if _is_excluded_assistant_turn(text):
                continue
            text = _strip_assistant_boilerplate(text)
            if not text:
                continue

        sanitized.append({"role": role, "content": text})

    if not sanitized:
        return []

    # Bound by most recent `max_turns` user/assistant exchanges.
    max_messages = max_turns * 2
    trimmed = len(sanitized) > max_messages
    if trimmed:
        sanitized = sanitized[-max_messages:]

    # Bound by total character budget from newest back to oldest.
    bounded_reversed: list[dict[str, str]] = []
    remaining = max_chars
    for msg in reversed(sanitized):
        content = msg["content"]
        content_len = len(content)
        if content_len <= remaining:
            bounded_reversed.append(msg)
            remaining -= content_len
        elif not bounded_reversed:
            truncated = content[-remaining:].strip() if msg["role"] == "user" else content[:remaining].strip()
            if truncated:
                bounded_reversed.append({"role": msg["role"], "content": truncated})
            trimmed = True
            break
        else:
            trimmed = True
            break

    bounded = list(reversed(bounded_reversed))

    # Avoid starting a trimmed window with a dangling assistant half-turn.
    if trimmed and len(bounded) > 1 and bounded[0]["role"] == "assistant":
        bounded = bounded[1:]

    return bounded
