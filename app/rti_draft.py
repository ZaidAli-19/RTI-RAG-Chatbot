"""Pure-Python deterministic RTI application draft generator (Story 6.2).

Generates structured, ready-to-review English (`en`) and Hindi (`hi`) RTI
application templates citing `Section 6(1) of the Right to Information Act, 2005`
with **zero LLM calls** and **zero disk/database persistence**.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.llm.models import HINDI_DISCLAIMER_NOTE, MANDATORY_DISCLAIMER

DRAFT_WATERMARK: str = (
    "[DRAFT TEMPLATE — Check all authority details, applicable Central/State "
    "RTI Rules fees, enclosures, and facts before submission]"
)
DRAFT_WATERMARK_HI: str = (
    "[प्रारूप टेम्पलेट — जमा करने से पहले प्राधिकरण का विवरण, लागू केंद्र/राज्य "
    "RTI नियम शुल्क, संलग्नक और तथ्य अवश्य जाँच लें]"
)

FEE_STATUS_FEE_PAYING: str = "fee_paying"
FEE_STATUS_BPL: str = "bpl"

FEE_STATUS_LABEL_FEE_PAYING: str = (
    "Fee-paying applicant (verify applicable Central/State RTI Rules fee)"
)
FEE_STATUS_LABEL_BPL: str = (
    "Below Poverty Line (BPL) — exemption claimed (attach supporting certificate)"
)
FEE_STATUS_CHOICES: list[str] = [
    FEE_STATUS_LABEL_FEE_PAYING,
    FEE_STATUS_LABEL_BPL,
]

_FEE_STATUS_MAP: dict[str, str] = {
    FEE_STATUS_FEE_PAYING: FEE_STATUS_FEE_PAYING,
    FEE_STATUS_LABEL_FEE_PAYING.lower(): FEE_STATUS_FEE_PAYING,
    FEE_STATUS_BPL: FEE_STATUS_BPL,
    FEE_STATUS_LABEL_BPL.lower(): FEE_STATUS_BPL,
}

_LANGUAGE_MAP: dict[str, str] = {
    "en": "en",
    "english": "en",
    "hi": "hi",
    "hindi": "hi",
}

_CLOSING_DISCLAIMER: str = f"{MANDATORY_DISCLAIMER}."
_PAYMENT_PLACEHOLDER_EN: str = "[INSERT PAYMENT DETAILS]"
_PAYMENT_PLACEHOLDER_HI: str = "[भुगतान विवरण दर्ज करें / INSERT PAYMENT DETAILS]"
_DATE_PLACEHOLDER: str = "[DATE: DD/MM/YYYY]"


def resolve_draft_language(value: Any) -> str:
    """Normalize `'en'`/`'English'` or `'hi'`/`'Hindi'` to `'en'` or `'hi'`."""
    if not isinstance(value, str):
        raise ValueError(
            "Invalid template language. Please choose 'English' or 'Hindi'."
        )
    normalized = value.strip().lower()
    if normalized not in _LANGUAGE_MAP:
        raise ValueError(
            f"Unsupported template language '{value}'. "
            "Please choose 'English' or 'Hindi'."
        )
    return _LANGUAGE_MAP[normalized]


def resolve_fee_status(value: Any) -> str:
    """Normalize UI radio label or internal fee-status token."""
    if not isinstance(value, str):
        raise ValueError(
            "Invalid fee / BPL status. Please choose fee-paying or BPL."
        )
    normalized = value.strip().lower()
    if normalized not in _FEE_STATUS_MAP:
        raise ValueError(
            f"Unsupported fee / BPL status '{value}'. "
            "Please choose fee-paying or BPL."
        )
    return _FEE_STATUS_MAP[normalized]


def _require_field(value: Any, label: str) -> str:
    """Strip and validate a required text field, raising a clear ValueError."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Required field '{label}' cannot be blank.")
    return value.strip()


def _optional_field(value: Any) -> str:
    """Return a stripped optional text field, defaulting to an empty string."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"Expected text input, got {type(value).__name__}.")
    return value.strip()


@dataclass
class RTIDraftInput:
    """Structured form fields used to render an RTI application draft."""

    applicant_name: str
    applicant_address: str
    public_authority: str
    pio_address: str
    information_sought: str
    language: str = "en"
    applicant_contact: str = ""
    subject: str = ""
    period_covered: str = ""
    fee_status: str = FEE_STATUS_FEE_PAYING
    payment_details: str = ""
    preferred_format: str = ""
    application_date: str = ""

    def __post_init__(self) -> None:
        self.applicant_name = _require_field(self.applicant_name, "Applicant Name")
        self.applicant_address = _require_field(
            self.applicant_address, "Applicant Postal Address"
        )
        self.public_authority = _require_field(
            self.public_authority, "Public Authority Name"
        )
        self.pio_address = _require_field(
            self.pio_address, "PIO Designation / Office Address"
        )
        self.information_sought = _require_field(
            self.information_sought, "Specific Information Sought"
        )
        self.language = resolve_draft_language(self.language)
        self.applicant_contact = _optional_field(self.applicant_contact)
        self.subject = _optional_field(self.subject)
        self.period_covered = _optional_field(self.period_covered)
        self.fee_status = resolve_fee_status(self.fee_status)
        self.payment_details = _optional_field(self.payment_details)
        self.preferred_format = _optional_field(self.preferred_format)
        self.application_date = _optional_field(self.application_date)


def _render_english_draft(details: RTIDraftInput) -> str:
    """Render a deterministic English RTI application draft."""
    date_line = details.application_date or _DATE_PLACEHOLDER
    subject_line = (
        details.subject
        or "Application for seeking information under Section 6(1) of the Right to Information Act, 2005"
    )

    lines: list[str] = [
        DRAFT_WATERMARK,
        "",
        f"Date: {date_line}",
        "",
        "To,",
        "The Central/State Public Information Officer (CPIO/SPIO),",
        details.public_authority,
        details.pio_address,
        "",
        f"Subject: {subject_line}",
        "",
        "Sir/Madam,",
        "",
        (
            "Under Section 6(1) of the Right to Information Act, 2005, I kindly "
            "request you to provide the following information / copies of records "
            "held by or under the control of your public authority."
        ),
        "",
        "1. Particulars of the Applicant:",
        f"   - Name: {details.applicant_name}",
        f"   - Postal Address: {details.applicant_address}",
    ]
    if details.applicant_contact:
        lines.append(f"   - Contact (Email/Phone): {details.applicant_contact}")

    lines.extend(["", "2. Specific Information / Records Sought:"])
    if details.period_covered:
        lines.append(f"   - Period Covered: {details.period_covered}")
    lines.append(details.information_sought)

    if details.preferred_format:
        lines.extend(
            [
                "",
                "3. Preferred Format of Information:",
                f"   {details.preferred_format}",
            ]
        )

    section_num = 4 if details.preferred_format else 3
    lines.extend(["", f"{section_num}. Application Fee / Exemption Status:"])
    if details.fee_status == FEE_STATUS_BPL:
        lines.extend(
            [
                (
                    "   I claim exemption from payment of the application fee as a "
                    "person belonging to the Below Poverty Line (BPL) category, "
                    "subject to verification under the applicable Act and RTI Rules. "
                    "A copy of my valid BPL certificate/card is enclosed as supporting proof."
                ),
                "   [CHECK ENCLOSURE: Attach copy of valid BPL certificate/card]",
            ]
        )
    else:
        payment_text = details.payment_details or _PAYMENT_PLACEHOLDER_EN
        lines.extend(
            [
                (
                    "   Application fee payment reference (verify the current prescribed "
                    "fee amount and accepted mode of payment under the Central RTI Rules, "
                    "2012 or applicable State RTI Rules before submission):"
                ),
                f"   Payment Details / Mode: {payment_text}",
            ]
        )

    lines.extend(
        [
            "",
            (
                "Note: Under Section 6(2) of the Right to Information Act, 2005, an "
                "applicant is not required to provide any reason for requesting the "
                "information or personal details beyond those necessary for contact."
            ),
            "",
            "Please inform me if any further fee is required for providing the "
            "requested records, in accordance with the applicable Act and Rules.",
            "",
            "Yours faithfully,",
            "",
            f"{details.applicant_name}",
            f"Address: {details.applicant_address}",
        ]
    )
    if details.applicant_contact:
        lines.append(f"Contact: {details.applicant_contact}")

    lines.extend(
        [
            "",
            "---",
            "Pre-Submission Checklist:",
            "1. Confirm the exact PIO address and whether the public authority is Central or State.",
            (
                "2. Confirm the current applicable application fee & accepted payment mode "
                "(e.g., under RTI Rules, 2012 or relevant State RTI Rules), or attach valid "
                "BPL proof if claiming exemption."
            ),
            (
                "3. Keep a signed copy of this application and proof of submission/dispatch "
                "date to track statutory reply timelines."
            ),
            "",
            DRAFT_WATERMARK,
            "",
            _CLOSING_DISCLAIMER,
        ]
    )
    return "\n".join(lines)


def _render_hindi_draft(details: RTIDraftInput) -> str:
    """Render a deterministic Hindi RTI application draft."""
    date_line = details.application_date or _DATE_PLACEHOLDER
    subject_line = (
        details.subject
        or "Right to Information Act, 2005 की Section 6(1) के अंतर्गत सूचना प्राप्त करने हेतु आवेदन"
    )

    lines: list[str] = [
        DRAFT_WATERMARK,
        DRAFT_WATERMARK_HI,
        "",
        f"दिनांक / Date: {date_line}",
        "",
        "सेवा में,",
        "केंद्रीय/राज्य जन सूचना अधिकारी (CPIO/SPIO),",
        details.public_authority,
        details.pio_address,
        "",
        f"विषय: {subject_line}",
        "",
        "महोदय/महोदया,",
        "",
        (
            "Right to Information Act, 2005 की Section 6(1) के अंतर्गत मैं आपसे "
            "अनुरोध करता/करती हूँ कि आपके लोक प्राधिकरण के पास उपलब्ध निम्नलिखित सूचना / "
            "अभिलेखों की प्रतियाँ प्रदान करने की कृपा करें।"
        ),
        "",
        "1. आवेदक का विवरण:",
        f"   - नाम: {details.applicant_name}",
        f"   - डाक पता: {details.applicant_address}",
    ]
    if details.applicant_contact:
        lines.append(f"   - संपर्क (ईमेल/फ़ोन): {details.applicant_contact}")

    lines.extend(["", "2. माँगी गई विशिष्ट सूचना / अभिलेख:"])
    if details.period_covered:
        lines.append(f"   - संबंधित अवधि: {details.period_covered}")
    lines.append(details.information_sought)

    if details.preferred_format:
        lines.extend(
            [
                "",
                "3. सूचना का वांछित प्रारूप:",
                f"   {details.preferred_format}",
            ]
        )

    section_num = 4 if details.preferred_format else 3
    lines.extend(["", f"{section_num}. आवेदन शुल्क / छूट की स्थिति:"])
    if details.fee_status == FEE_STATUS_BPL:
        lines.extend(
            [
                (
                    "   मैं गरीबी रेखा से नीचे (BPL) श्रेणी से संबंधित होने के कारण लागू अधिनियम "
                    "एवं नियमों के सत्यापन के अधीन आवेदन शुल्क से छूट का दावा करता/करती हूँ। "
                    "सहायक प्रमाण के रूप में मेरे वैध BPL प्रमाण-पत्र/कार्ड की प्रति संलग्न है।"
                ),
                "   [संलग्नक जाँचें: वैध BPL प्रमाण-पत्र/कार्ड की प्रति संलग्न करें]",
            ]
        )
    else:
        payment_text = details.payment_details or _PAYMENT_PLACEHOLDER_HI
        lines.extend(
            [
                (
                    "   आवेदन शुल्क भुगतान विवरण (जमा करने से पहले RTI Rules, 2012 या लागू "
                    "राज्य RTI नियमों के तहत वर्तमान निर्धारित शुल्क एवं स्वीकृत भुगतान माध्यम "
                    "की पुष्टि अवश्य करें):"
                ),
                f"   भुगतान विवरण / माध्यम: {payment_text}",
            ]
        )

    lines.extend(
        [
            "",
            (
                "नोट: Right to Information Act, 2005 की Section 6(2) के अनुसार आवेदक को "
                "सूचना माँगने का कारण या संपर्क हेतु आवश्यक विवरण से अधिक व्यक्तिगत जानकारी "
                "देने की आवश्यकता नहीं है।"
            ),
            "",
            "यदि माँगे गए अभिलेखों के लिए कोई अतिरिक्त शुल्क देय हो, तो कृपया लागू अधिनियम "
            "एवं नियमों के अनुसार मुझे सूचित करें।",
            "",
            "भवदीय,",
            "",
            f"{details.applicant_name}",
            f"पता: {details.applicant_address}",
        ]
    )
    if details.applicant_contact:
        lines.append(f"संपर्क: {details.applicant_contact}")

    lines.extend(
        [
            "",
            "---",
            "जमा करने से पूर्व जाँच-सूची (Pre-Submission Checklist):",
            "1. जन सूचना अधिकारी (PIO) का सटीक पता और यह पुष्टि करें कि लोक प्राधिकरण केंद्रीय है या राज्य।",
            (
                "2. लागू केंद्र RTI Rules, 2012 या संबंधित राज्य RTI नियमों के तहत वर्तमान "
                "आवेदन शुल्क और भुगतान माध्यम की पुष्टि करें (या BPL छूट के लिए वैध प्रमाण संलग्न करें)।"
            ),
            (
                "3. इस आवेदन की हस्ताक्षरित प्रति और जमा करने/प्रेषण की तिथि का प्रमाण सुरक्षित "
                "रखें ताकि कानूनी उत्तर समय-सीमा को ट्रैक किया जा सके।"
            ),
            "",
            DRAFT_WATERMARK_HI,
            DRAFT_WATERMARK,
            "",
            HINDI_DISCLAIMER_NOTE,
            _CLOSING_DISCLAIMER,
        ]
    )
    return "\n".join(lines)


def generate_rti_draft(details: RTIDraftInput) -> str:
    """Render a complete English or Hindi RTI application draft in memory."""
    if not isinstance(details, RTIDraftInput):
        raise TypeError("Expected an RTIDraftInput instance.")
    if details.language == "hi":
        return _render_hindi_draft(details)
    return _render_english_draft(details)
