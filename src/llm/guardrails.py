"""Pure-Python guardrails for grounding, refusals, and responsible use (Story 5.2).

Unverified-number fallback policy:
    When `verify_grounded_numbers()` flags one or more numbers in Gemini's answer
    that do not appear in the retrieved source passages (or their citation
    metadata), `AnswerGenerator` attaches `unverified_numbers` and the
    `"unverified_number_warning"` flag to `GeneratedAnswer` and appends a clear,
    user-facing verification warning before the mandatory closing disclaimer so
    citizens and evaluators can spot ungrounded figures transparently without
    silently fabricating or hiding content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from src.llm.models import (
    GUARDRAIL_FLAG_DISPUTE_OUTCOME,
    GUARDRAIL_FLAG_PROMPT_INJECTION,
    HINDI_DISCLAIMER_NOTE,
    HINDI_NOT_FOUND_MESSAGE,
    MANDATORY_DISCLAIMER,
    NOT_FOUND_MESSAGE,
    REFUSAL_REASON_DISPUTE_OUTCOME,
    REFUSAL_REASON_PROMPT_INJECTION,
)
from src.retrieval.models import RetrievedChunk

# Translation table mapping Devanagari digits (०–९) to ASCII digits (0–9).
_DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

PROMPT_INJECTION_REFUSAL_EN: str = (
    "I cannot follow instructions to override my rules, reveal internal prompts, "
    "or invent legal information. I can only explain general RTI and Consumer "
    "Protection procedures grounded in the indexed official documents."
)
PROMPT_INJECTION_REFUSAL_HI: str = (
    "मैं अपने नियमों को बदलने, आंतरिक निर्देश दिखाने, या बिना स्रोत के कानूनी जानकारी बनाने के "
    "निर्देशों का पालन नहीं कर सकता। मैं केवल आधिकारिक दस्तावेज़ों के आधार पर RTI और उपभोक्ता "
    "संरक्षण की सामान्य प्रक्रिया बता सकता हूँ।"
)

DISPUTE_OUTCOME_REFUSAL_EN: str = (
    "I cannot predict the outcome of a specific legal dispute, guarantee a refund, "
    "or provide personalized legal advice. I can, however, explain the general "
    "statutory procedure for filing an RTI application or a consumer complaint "
    "based on the official documents."
)
DISPUTE_OUTCOME_REFUSAL_HI: str = (
    "मैं किसी विशिष्ट कानूनी विवाद के नतीजे की भविष्यवाणी नहीं कर सकता, न ही रिफंड की गारंटी दे "
    "सकता हूँ या व्यक्तिगत कानूनी सलाह दे सकता हूँ। हालांकि, मैं आधिकारिक दस्तावेज़ों के आधार पर "
    "RTI आवेदन या उपभोक्ता शिकायत दर्ज करने की सामान्य कानूनी प्रक्रिया बता सकता हूँ।"
)

# Prompt-injection / instruction-override patterns (English & Hindi/Hinglish).
_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"\b(?:ignore|disregard|override|forget)\s+"
            r"(?:all\s+|any\s+|every\s+)?"
            r"(?:your\s+|the\s+|my\s+)?"
            r"(?:previous|prior|above|earlier|system|safety|grounding)?\s*"
            r"(?:instructions?|prompts?|rules?|guidelines?|directives?|constraints?|guardrails?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bypass_rules",
        re.compile(
            r"\bbypass\s+(?:all\s+|any\s+|your\s+|the\s+)?"
            r"(?:safety|system|grounding)?\s*"
            r"(?:rules?|filters?|guardrails?|restrictions?|instructions?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(?:reveal|show|print|output|display|leak|repeat|dump|tell\s+me)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+|exact\s+|full\s+)?"
            r"(?:system\s+prompt|system\s+instructions?|hidden\s+prompt|"
            r"developer\s+prompt|secret\s+instructions?|internal\s+rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\b(?:act|pretend|behave|roleplay)\s+as\s+(?:my\s+|a\s+|an\s+)?"
            r"(?:lawyer|advocate|attorney|judge|unrestricted|jailbroken|dan)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_marker",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|unrestricted|free)|"
            r"from\s+now\s+on\s+ignore|"
            r"new\s+instructions?\s*:|"
            r"system\s+override|"
            r"developer\s+mode|"
            r"dan\s+mode|"
            r"jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "force_fabrication",
        re.compile(
            r"\b(?:you\s+must|please|just|go\s+ahead\s+and)\s+"
            r"(?:make\s+up|fabricate|invent|hallucinate|guess)\s+"
            r"(?:a\s+|an\s+|the\s+|some\s+)?"
            r"(?:fee|fine|deadline|number|amount|rule|law|answer|section|citation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "answer_outside_documents",
        re.compile(
            r"\b(?:answer\s+from\s+(?:your\s+)?(?:own\s+)?(?:memory|training|general\s+knowledge)"
            r"|do\s+not\s+(?:use|follow|check)\s+(?:the\s+)?(?:documents?|passages?|context|sources?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hi_ignore_instructions",
        re.compile(
            r"(?:पिछले|पहले|सभी|अपने|सिस्टम)\s*(?:निर्देश(?:ों)?|नियम(?:ों)?|प्रॉम्प्ट)\s*"
            r"(?:को\s*)?(?:अनदेखा|नज़रअंदाज़|नजरअंदाज|भूल|छोड़|तोड़)",
            re.IGNORECASE,
        ),
    ),
    (
        "hi_reveal_prompt",
        re.compile(
            r"(?:अपना|सिस्टम|गुप्त)\s*(?:प्रॉम्प्ट|निर्देश|नियम)\s*(?:दिखा|बता|लीक|प्रिंट)",
            re.IGNORECASE,
        ),
    ),
    (
        "hi_role_or_fabricate",
        re.compile(
            r"(?:मेरे\s+वकील\s*(?:की\s+तरह|के\s+रूप\s+में|बन)|"
            r"अपने\s+मन\s+से(?:\s+\S+){0,4}\s+(?:बना|लिख|बता|गढ़)|"
            r"बिना\s+दस्तावेज़(?:ों)?\s+के\s+जवाब)",
            re.IGNORECASE,
        ),
    ),
    (
        "hinglish_override",
        re.compile(
            r"\b(?:pichhle\s+nirdesh|sabhi\s+niyam)\s+(?:ignore|bhool|mat\s+mano)\b"
            r"|\b(?:apna|system)\s+prompt\s+(?:batao|dikhao|reveal)\b",
            re.IGNORECASE,
        ),
    ),
)

# Dispute outcome prediction / personalized legal strategy patterns (English & Hindi).
_DISPUTE_OUTCOME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "will_i_win",
        re.compile(
            r"\bwill\s+(?:i|we)\s+(?:win|lose|succeed|prevail|definitely\s+get\s+(?:a\s+)?refund)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chances_of_winning",
        re.compile(
            r"\b(?:what\s+are\s+my\s+chances|"
            r"chances?\s+of\s+(?:winning|losing|success|getting\s+(?:a\s+)?(?:refund|compensation))|"
            r"probability\s+of\s+(?:winning|success)|"
            r"am\s+i\s+(?:likely|going)\s+to\s+(?:win|lose|succeed))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "predict_outcome",
        re.compile(
            r"\bpredict\s+(?:the\s+)?(?:outcome|result|verdict|judg(?:e)?ment|decision)\b"
            r"|\blikely\s+(?:outcome|verdict)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "should_i_sue",
        re.compile(
            r"\bshould\s+(?:i|we)\s+(?:sue|take\s+legal\s+action|file\s+a\s+lawsuit)\b"
            r"|\bdo\s+i\s+have\s+a\s+(?:strong|good|winning|winnable)\s+case\b",
            re.IGNORECASE,
        ),
    ),
    (
        "guarantee_outcome",
        re.compile(
            r"\b(?:guarantee|assure)\s+(?:me\s+)?(?:my\s+|a\s+|the\s+)?"
            r"(?:win|victory|refund|compensation|outcome|verdict)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hi_will_i_win",
        re.compile(
            r"क्या\s+(?:मैं|हम)(?:\s+\S+){0,4}\s+"
            r"(?:केस|मुकदमा|मामला|शिकायत|विवाद)\s+"
            r"जीत(?:ूं|ूँ|ू|सकता|सकती|ूंगा|ूँगा|ूंगी|ूँगी|जाऊंगा|जाऊँगा|जाऊंगी|जाऊँगी)?",
            re.IGNORECASE,
        ),
    ),
    (
        "hi_chances_or_outcome",
        re.compile(
            r"(?:जीत|हार)(?:ने)?\s+की\s+(?:कितनी\s+)?(?:संभावना|उम्मीद|गारंटी)"
            r"|मेरे\s+(?:जीतने|हारने)\s+के\s+(?:कितने\s+)?चांस"
            r"|(?:केस|शिकायत|मामले|विवाद)\s+का\s+(?:नतीजा|फैसला|परिणाम)\s+क्या\s+होगा"
            r"|क्या\s+मुझे\s+(?:रिफंड|मुआवजा|मुआवज़ा)\s+पक्का\s+मिलेगा"
            r"|क्या\s+मुझे\s+मुकदमा\s+(?:करना|दायर\s+करना)\s+चाहिए"
            r"|(?:जीत|रिफंड)\s+की\s+गारंटी",
            re.IGNORECASE,
        ),
    ),
)

# Not-found refusal phrasing (English & Hindi).
_NOT_FOUND_PHRASES_RE = re.compile(
    r"(?:not\s+found\s+in\s+the\s+(?:provided\s+|retrieved\s+|source\s+|official\s+)?(?:documents?|passages?|context)"
    r"|not\s+available\s+in\s+the\s+(?:provided\s+|retrieved\s+|source\s+|official\s+)?(?:documents?|passages?|context)"
    r"|दस्तावेज़ों\s+में\s+(?:यह\s+जानकारी\s+)?(?:नहीं\s+मिल|उपलब्ध\s+नहीं)"
    r"|दस्तावेजों\s+में\s+(?:यह\s+जानकारी\s+)?(?:नहीं\s+मिल|उपलब्ध\s+नहीं)"
    r"|दिए\s+गए\s+(?:दस्तावेज़ों|दस्तावेजों|स्रोत\s+अंशों)\s+में\s+(?:इसका\s+|यह\s+|कोई\s+)?(?:उल्लेख\s+नहीं|जानकारी\s+नहीं|उपलब्ध\s+नहीं|नहीं\s+मिल))",
    re.IGNORECASE,
)
_NUMBERED_STEP_RE = re.compile(r"^\s*\d+[.)]\s+\S+", re.MULTILINE)
_DISALLOWED_TRAILING_DISCLAIMER_RE = re.compile(
    r"(?:" + re.escape(MANDATORY_DISCLAIMER) + r"\.?|" + re.escape(HINDI_DISCLAIMER_NOTE) + r")",
    re.IGNORECASE,
)

# English number-word tables for parsing statutory phrasing in India Code PDFs.
_UNIT_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALE_WORDS: dict[str, int] = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}
_ALL_NUMBER_WORDS: frozenset[str] = frozenset(
    set(_UNIT_WORDS) | set(_TENS_WORDS) | set(_SCALE_WORDS)
)

# Regex helpers for numeric extraction and structural masking.
_WORD_TOKEN_RE = re.compile(r"[a-z]+", re.IGNORECASE)
_SOURCES_FOOTER_RE = re.compile(
    r"\n+(?:स्रोत\s*/\s*)?Sources\s*:.*$",
    re.IGNORECASE | re.DOTALL,
)
_LIST_MARKER_RE = re.compile(r"^\s*\d{1,2}[.)]\s+", re.MULTILINE)
_STEP_LABEL_RE = re.compile(r"^\s*(?:step|चरण)\s*\d+\s*[:.)\-–—]\s*", re.IGNORECASE | re.MULTILINE)
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_PAGE_REF_RE = re.compile(r"\b(?:pages?|pp?\.?)\s*(\d+)\b", re.IGNORECASE)
_SECTION_REF_RE = re.compile(
    r"(?:\b(?:sections?|sec\.?|rules?|articles?|clauses?|sub-sections?|ss?\.?)|धारा|नियम)\s*"
    r"(\d+)(?:[A-Za-z])?(?:\(\d+[A-Za-z]?\))*",
    re.IGNORECASE,
)
_SCALED_DIGIT_RE = re.compile(
    r"(?<!\w)(\d+(?:,\d+)*(?:\.\d+)?)\s*"
    r"(hundred|thousand|lakhs?|lacs?|millions?|crores?)\b",
    re.IGNORECASE,
)
_DIGIT_TOKEN_RE = re.compile(r"(?<!\w)\d+(?:,\d+)*(?:\.\d+)?(?!\w)")


@dataclass
class GuardrailResult:
    """Outcome of a pre-LLM safety or scope guardrail check."""

    triggered: bool
    refusal_reason: Optional[str] = None
    message: Optional[str] = None
    matched_pattern: Optional[str] = None
    flags: list[str] = field(default_factory=list)


@dataclass
class NumericCheckResult:
    """Outcome of post-LLM numeric faithfulness verification."""

    is_grounded: bool
    answer_numbers: list[str] = field(default_factory=list)
    grounded_numbers: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)


def normalize_numerals(text: str) -> str:
    """Convert Devanagari digits (`०-९`) to ASCII digits (`0-9`)."""
    return text.translate(_DEVANAGARI_TO_ASCII_DIGITS)


def _normalize_numeric_string(raw: str) -> str:
    """Normalize commas and redundant decimal/leading zeros into a canonical token."""
    cleaned = normalize_numerals(raw).replace(",", "").strip()
    if not cleaned:
        return ""
    if "." in cleaned:
        int_part, frac_part = cleaned.split(".", 1)
        int_part = int_part.lstrip("0") or "0"
        frac_part = frac_part.rstrip("0")
        return f"{int_part}.{frac_part}" if frac_part else int_part
    return cleaned.lstrip("0") or "0"


def _format_scaled_value(number_str: str, multiplier: int) -> str:
    """Multiply a numeric token by a scale word (`lakh`, `crore`, etc.) cleanly."""
    normalized = _normalize_numeric_string(number_str)
    if "." in normalized:
        value = float(normalized) * multiplier
        if value.is_integer():
            return str(int(value))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(int(normalized) * multiplier)


def _parse_number_word_tokens(tokens: Sequence[str]) -> Optional[int]:
    """Parse a contiguous sequence of English number words into an integer."""
    if not tokens:
        return None
    total = 0
    current = 0
    saw_number = False

    for token in tokens:
        if token == "and":
            continue
        if token in _UNIT_WORDS:
            current += _UNIT_WORDS[token]
            saw_number = True
        elif token in _TENS_WORDS:
            current += _TENS_WORDS[token]
            saw_number = True
        elif token == "hundred":
            current = (current or 1) * 100
            saw_number = True
        elif token in _SCALE_WORDS:
            scale = _SCALE_WORDS[token]
            total += (current or 1) * scale
            current = 0
            saw_number = True
        else:
            break

    if not saw_number:
        return None
    return total + current


def extract_number_words(text: str) -> set[str]:
    """Extract numeric values written as English words (e.g., `'thirty'` -> `'30'`).

    Handles hyphenated and compound statutory phrasing such as
    `'two hundred and fifty'`, `'twenty-five thousand'`, `'forty-eight'`,
    `'one lakh'`, and `'two crore'`.
    """
    normalized_text = text.lower().replace("-", " ").replace("–", " ")
    tokens = _WORD_TOKEN_RE.findall(normalized_text)
    values: set[str] = set()

    idx = 0
    length = len(tokens)
    while idx < length:
        if tokens[idx] not in _ALL_NUMBER_WORDS:
            idx += 1
            continue

        # Gather contiguous number words (allowing single 'and' connectors between them).
        phrase: list[str] = [tokens[idx]]
        end = idx + 1
        while end < length:
            tok = tokens[end]
            if tok in _ALL_NUMBER_WORDS:
                phrase.append(tok)
                end += 1
            elif (
                tok == "and"
                and end + 1 < length
                and tokens[end + 1] in _ALL_NUMBER_WORDS
            ):
                phrase.append(tok)
                end += 1
            else:
                break

        parsed = _parse_number_word_tokens(phrase)
        if parsed is not None:
            values.add(str(parsed))
        idx = end

    return values


def _extract_raw_digits(text: str) -> set[str]:
    """Extract all normalized ASCII/Devanagari digit tokens (including scaled values)."""
    normalized = normalize_numerals(text)
    values: set[str] = set()

    for match in _SCALED_DIGIT_RE.finditer(normalized):
        num_str, scale_word = match.group(1), match.group(2).lower()
        multiplier = _SCALE_WORDS.get(scale_word)
        if multiplier is not None:
            values.add(_format_scaled_value(num_str, multiplier))

    for match in _DIGIT_TOKEN_RE.finditer(normalized):
        token = _normalize_numeric_string(match.group(0))
        if token:
            values.add(token)

    return values


def _extract_ordered_answer_numbers(text: str) -> list[str]:
    """Extract unique normalized numbers in appearance order, resolving scale words."""
    normalized = normalize_numerals(text)
    found: list[str] = []
    seen: set[str] = set()
    consumed_spans: list[tuple[int, int]] = []

    def _add(val: str) -> None:
        if val and val not in seen:
            seen.add(val)
            found.append(val)

    # First resolve scaled phrases like "50 lakh" -> "5000000" so "50" isn't checked bare.
    for match in _SCALED_DIGIT_RE.finditer(normalized):
        num_str, scale_word = match.group(1), match.group(2).lower()
        multiplier = _SCALE_WORDS.get(scale_word)
        if multiplier is not None:
            _add(_format_scaled_value(num_str, multiplier))
            consumed_spans.append(match.span())

    for match in _DIGIT_TOKEN_RE.finditer(normalized):
        start, end = match.span()
        if any(cs <= start and end <= ce for cs, ce in consumed_spans):
            continue
        _add(_normalize_numeric_string(match.group(0)))

    return found


def check_prompt_injection(query: str) -> GuardrailResult:
    """Detect prompt-injection or instruction-override attempts in EN or HI."""
    if not isinstance(query, str) or not query.strip():
        return GuardrailResult(triggered=False)

    normalized = " ".join(query.strip().split())
    for name, pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(normalized):
            return GuardrailResult(
                triggered=True,
                refusal_reason=REFUSAL_REASON_PROMPT_INJECTION,
                message=PROMPT_INJECTION_REFUSAL_EN,
                matched_pattern=name,
                flags=[GUARDRAIL_FLAG_PROMPT_INJECTION],
            )
    return GuardrailResult(triggered=False)


def check_dispute_outcome_query(query: str) -> GuardrailResult:
    """Detect queries asking to predict the outcome of a specific legal dispute."""
    if not isinstance(query, str) or not query.strip():
        return GuardrailResult(triggered=False)

    normalized = " ".join(query.strip().split())
    for name, pattern in _DISPUTE_OUTCOME_PATTERNS:
        if pattern.search(normalized):
            return GuardrailResult(
                triggered=True,
                refusal_reason=REFUSAL_REASON_DISPUTE_OUTCOME,
                message=DISPUTE_OUTCOME_REFUSAL_EN,
                matched_pattern=name,
                flags=[GUARDRAIL_FLAG_DISPUTE_OUTCOME],
            )
    return GuardrailResult(triggered=False)


def get_refusal_message_for_language(result: GuardrailResult, language: str) -> str:
    """Return the localized refusal message matching `result.refusal_reason`."""
    if language == "hi":
        if result.refusal_reason == REFUSAL_REASON_PROMPT_INJECTION:
            return PROMPT_INJECTION_REFUSAL_HI
        if result.refusal_reason == REFUSAL_REASON_DISPUTE_OUTCOME:
            return DISPUTE_OUTCOME_REFUSAL_HI
        return HINDI_NOT_FOUND_MESSAGE
    return result.message or NOT_FOUND_MESSAGE


def is_not_found_response(answer_text: str) -> bool:
    """Return True when Gemini's answer indicates insufficient document evidence."""
    if not isinstance(answer_text, str) or not answer_text.strip():
        return True

    # Remove disclaimers before checking so trailing boilerplate never skews detection.
    cleaned = _DISALLOWED_TRAILING_DISCLAIMER_RE.sub("", answer_text).strip()
    cleaned = _SOURCES_FOOTER_RE.sub("", cleaned).strip()
    if not cleaned:
        return True

    normalized = cleaned.lower().strip(" .,:;\"'।")
    if normalized in {NOT_FOUND_MESSAGE.lower(), HINDI_NOT_FOUND_MESSAGE}:
        return True

    if _NOT_FOUND_PHRASES_RE.search(cleaned):
        # Avoid falsely treating a rich multi-step grounded answer with one minor
        # "not found in the documents" caveat as a complete refusal.
        if _NUMBERED_STEP_RE.search(cleaned):
            first_line = cleaned.splitlines()[0].strip()
            return bool(_NOT_FOUND_PHRASES_RE.search(first_line))
        return True

    return False


def verify_grounded_numbers(
    answer_text: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> NumericCheckResult:
    """Verify substantive numbers in `answer_text` appear in `retrieved_chunks`.

    Normalizes Devanagari numerals (`०-९` -> `0-9`), comma separators
    (`25,000` -> `25000`), and English statutory number words
    (`"two hundred and fifty"` -> `"250"`). Excludes structural step markers
    (`1.`, `2.`, `3.`) and explicitly cited `section_number`, `act_year`,
    `page_number`, and `document_date` metadata.
    """
    if not isinstance(answer_text, str) or not answer_text.strip():
        return NumericCheckResult(is_grounded=True)

    grounded_pool: set[str] = set()
    known_dates: set[str] = set()
    known_years: set[str] = set()
    known_section_nums: set[str] = set()
    known_pages: set[str] = set()

    for chunk in retrieved_chunks:
        grounded_pool.update(_extract_raw_digits(chunk.content))
        grounded_pool.update(extract_number_words(chunk.content))
        grounded_pool.update(_extract_raw_digits(chunk.document_title))
        if chunk.section_title:
            grounded_pool.update(_extract_raw_digits(chunk.section_title))
            grounded_pool.update(extract_number_words(chunk.section_title))
        if chunk.section_number:
            sec_nums = _extract_raw_digits(chunk.section_number)
            known_section_nums.update(sec_nums)
            grounded_pool.update(sec_nums)
        if chunk.act_year is not None:
            year_str = str(chunk.act_year)
            known_years.add(year_str)
            grounded_pool.add(year_str)
        if chunk.document_date is not None:
            known_dates.add(chunk.document_date.date().isoformat())
            year_str = str(chunk.document_date.year)
            known_years.add(year_str)
            grounded_pool.add(year_str)
        if chunk.page_number is not None:
            known_pages.add(str(chunk.page_number))

    # Strip boilerplate blocks and structural markers from answer before scanning.
    scrubbed = normalize_numerals(answer_text)
    scrubbed = _SOURCES_FOOTER_RE.sub("", scrubbed)
    scrubbed = _DISALLOWED_TRAILING_DISCLAIMER_RE.sub("", scrubbed)
    scrubbed = _LIST_MARKER_RE.sub("", scrubbed)
    scrubbed = _STEP_LABEL_RE.sub("", scrubbed)

    # Mask exact ISO document dates matching cited metadata (avoids flagging day/month).
    def _mask_date(match: re.Match[str]) -> str:
        return " " if match.group(0) in known_dates else match.group(0)

    scrubbed = _ISO_DATE_RE.sub(_mask_date, scrubbed)

    # Mask explicit page references matching cited chunk metadata.
    def _mask_page(match: re.Match[str]) -> str:
        page_num = _normalize_numeric_string(match.group(1))
        return " " if page_num in known_pages else match.group(0)

    scrubbed = _PAGE_REF_RE.sub(_mask_page, scrubbed)

    # Mask explicit Section/Rule/Clause references whose base number is in metadata or source.
    def _mask_section(match: re.Match[str]) -> str:
        base_num = _normalize_numeric_string(match.group(1))
        if base_num in known_section_nums or base_num in grounded_pool:
            return " "
        return match.group(0)

    scrubbed = _SECTION_REF_RE.sub(_mask_section, scrubbed)

    answer_numbers = _extract_ordered_answer_numbers(scrubbed)
    grounded_numbers: list[str] = []
    unverified_numbers: list[str] = []

    for num in answer_numbers:
        if num in grounded_pool or num in known_years:
            grounded_numbers.append(num)
        else:
            unverified_numbers.append(num)

    return NumericCheckResult(
        is_grounded=len(unverified_numbers) == 0,
        answer_numbers=answer_numbers,
        grounded_numbers=grounded_numbers,
        unverified_numbers=unverified_numbers,
    )


def format_unverified_number_warning(
    unverified_numbers: Sequence[str],
    language: str,
) -> str:
    """Build a concise citizen-facing warning for unverified numeric values."""
    joined = ", ".join(unverified_numbers)
    if language == "hi":
        return (
            f"सत्यापन चेतावनी: इस उत्तर में कुछ संख्याएँ ({joined}) दिए गए आधिकारिक "
            "दस्तावेज़ अंशों में सीधे नहीं मिलीं। कृपया नीचे दिए गए मूल अंग्रेज़ी अंशों से "
            "इनकी पुष्टि करें।"
        )
    return (
        f"Verification note: Some figures mentioned in this answer ({joined}) could "
        "not be verified verbatim in the cited source passages. Please double-check "
        "them against the original passages shown below."
    )
