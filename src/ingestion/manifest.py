"""Provenance manifest loader and validator for raw source documents."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional
from urllib.parse import urlparse

from src.config import DATA_RAW_DIR
from src.models._validation import (
    parse_datetime,
    require_non_empty_str,
    validate_optional_int,
    validate_optional_str,
)
from src.models.legal_document import LegalDocument

DEFAULT_MANIFEST_FILENAME: str = "sources_manifest.json"
VALID_CATEGORIES: frozenset[str] = frozenset({"rti", "consumer"})
VALID_DOCUMENT_TYPES: frozenset[str] = frozenset({"act", "guidance"})
VALID_SOURCE_FORMATS: frozenset[str] = frozenset({"pdf", "html"})

_REQUIRED_ENTRY_KEYS: tuple[str, ...] = (
    "document_id",
    "category",
    "title",
    "document_type",
    "source_url",
    "source_name",
    "download_date",
    "language",
    "source_format",
)


def _validate_enum(value: Any, field_name: str, allowed: frozenset[str]) -> str:
    """Validate a required string field against a fixed set of lowercase values."""
    normalized = require_non_empty_str(value, field_name).lower()
    if normalized not in allowed:
        allowed_str = ", ".join(sorted(allowed))
        raise ValueError(
            f"'{field_name}' must be one of [{allowed_str}], got '{normalized}'."
        )
    return normalized


def _validate_http_url(value: Any, field_name: str) -> str:
    """Validate that a URL is non-empty and uses http or https."""
    url = require_non_empty_str(value, field_name)
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"'{field_name}' must be a valid http:// or https:// URL, got '{url}'."
        )
    return url


def _validate_relative_local_path(value: str) -> str:
    """Validate that a manifest local_path is relative and cannot traverse upward."""
    if "\x00" in value:
        raise ValueError("'local_path' must not contain null bytes.")

    win_path = PureWindowsPath(value)
    posix_path = PurePosixPath(value.replace("\\", "/"))

    if win_path.is_absolute() or win_path.drive or posix_path.is_absolute():
        raise ValueError(
            f"'local_path' must be a relative path under data/raw/, got '{value}'."
        )

    if any(part == ".." for part in posix_path.parts):
        raise ValueError(
            f"'local_path' must not contain path traversal ('..'), got '{value}'."
        )

    if not posix_path.parts or str(posix_path) == ".":
        raise ValueError("'local_path' must reference a file path.")

    return str(posix_path)


@dataclass
class SourceEntry:
    """Validated provenance record from `data/raw/sources_manifest.json`."""

    document_id: str
    category: str
    title: str
    document_type: str
    source_url: str
    source_name: str
    download_date: datetime
    language: str
    source_format: str
    act_year: Optional[int] = None
    document_date: Optional[datetime] = None
    reuse_permission: Optional[str] = None
    local_path: Optional[str] = None

    def __post_init__(self) -> None:
        self.document_id = require_non_empty_str(self.document_id, "document_id")
        self.category = _validate_enum(self.category, "category", VALID_CATEGORIES)
        self.title = require_non_empty_str(self.title, "title")
        self.document_type = _validate_enum(
            self.document_type, "document_type", VALID_DOCUMENT_TYPES
        )
        self.source_url = _validate_http_url(self.source_url, "source_url")
        self.source_name = require_non_empty_str(self.source_name, "source_name")
        self.language = require_non_empty_str(self.language, "language")
        self.source_format = _validate_enum(
            self.source_format, "source_format", VALID_SOURCE_FORMATS
        )
        self.act_year = validate_optional_int(
            self.act_year, "act_year", min_value=1800, max_value=2100
        )
        self.download_date = parse_datetime(
            self.download_date, "download_date", required=True
        )  # type: ignore[assignment]
        self.document_date = parse_datetime(
            self.document_date, "document_date", required=False
        )
        self.reuse_permission = validate_optional_str(
            self.reuse_permission, "reuse_permission"
        )
        self.local_path = validate_optional_str(self.local_path, "local_path")

        if self.local_path is None:
            if self.source_format == "pdf":
                raise ValueError(
                    f"'local_path' is required for pdf source '{self.document_id}'."
                )
        else:
            self.local_path = _validate_relative_local_path(self.local_path)

    def resolve_local_path(self, raw_dir: Path | None = None) -> Optional[Path]:
        """Resolve `local_path` inside `raw_dir`, rejecting escapes."""
        if self.local_path is None:
            return None

        base_dir = (raw_dir if raw_dir is not None else DATA_RAW_DIR).resolve()
        resolved = (base_dir / self.local_path).resolve()

        try:
            resolved.relative_to(base_dir)
        except ValueError as exc:
            raise ValueError(
                f"'local_path' for '{self.document_id}' escapes raw directory "
                f"'{base_dir}': '{self.local_path}'."
            ) from exc

        return resolved

    def to_legal_document(self) -> LegalDocument:
        """Convert this provenance record into a validated `LegalDocument`."""
        return LegalDocument(
            document_id=self.document_id,
            title=self.title,
            document_type=self.document_type,
            act_year=self.act_year,
            source_url=self.source_url,
            source_name=self.source_name,
            download_date=self.download_date,
            document_date=self.document_date,
            reuse_permission=self.reuse_permission,
            language=self.language,
        )


def _extract_raw_entries(payload: Any, manifest_path: Path) -> list[Any]:
    """Support either a top-level JSON list or `{\"sources\": [...]}`."""
    if isinstance(payload, list):
        raw_entries = payload
    elif isinstance(payload, dict) and isinstance(payload.get("sources"), list):
        raw_entries = payload["sources"]
    else:
        raise ValueError(
            f"Manifest '{manifest_path}' must be a JSON array or an object with a "
            "'sources' array."
        )

    if not raw_entries:
        raise ValueError(f"Manifest '{manifest_path}' contains no source entries.")
    return raw_entries


def _parse_entry(item: Any, index: int) -> SourceEntry:
    """Validate and parse a single raw manifest dict into a `SourceEntry`."""
    if not isinstance(item, dict):
        raise ValueError(
            f"Manifest entry at index {index} must be a JSON object."
        )

    missing_keys = [key for key in _REQUIRED_ENTRY_KEYS if key not in item]
    if missing_keys:
        missing_str = ", ".join(missing_keys)
        doc_label = item.get("document_id", f"index {index}")
        raise ValueError(
            f"Manifest entry '{doc_label}' is missing required fields: {missing_str}."
        )

    try:
        entry = SourceEntry(
            document_id=item["document_id"],
            category=item["category"],
            title=item["title"],
            document_type=item["document_type"],
            act_year=item.get("act_year"),
            source_url=item["source_url"],
            source_name=item["source_name"],
            download_date=item["download_date"],
            document_date=item.get("document_date"),
            reuse_permission=item.get("reuse_permission"),
            language=item["language"],
            source_format=item["source_format"],
            local_path=item.get("local_path"),
        )
        # Ensure LegalDocument invariants hold as part of manifest validation.
        entry.to_legal_document()
    except ValueError as exc:
        doc_label = item.get("document_id", f"index {index}")
        raise ValueError(
            f"Invalid manifest entry '{doc_label}': {exc}"
        ) from exc

    return entry


def load_sources_manifest(
    manifest_path: Path | None = None,
    *,
    verify_files: bool = True,
    raw_dir: Path | None = None,
) -> list[SourceEntry]:
    """Load, validate, and optionally verify raw files for `sources_manifest.json`.

    Args:
        manifest_path: Path to the manifest JSON file. Defaults to
            `DATA_RAW_DIR / "sources_manifest.json"`.
        verify_files: When True, verifies every non-null `local_path` resolves
            inside `raw_dir` and exists on disk as a regular file.
        raw_dir: Base directory for resolving relative `local_path` entries.
            Defaults to `DATA_RAW_DIR`.

    Returns:
        List of validated `SourceEntry` records in manifest order.

    Raises:
        FileNotFoundError: If the manifest file or any referenced raw file is missing.
        ValueError: If JSON parsing, schema validation, uniqueness, or path safety fails.
    """
    base_raw_dir = raw_dir if raw_dir is not None else DATA_RAW_DIR
    path = (
        Path(manifest_path)
        if manifest_path is not None
        else base_raw_dir / DEFAULT_MANIFEST_FILENAME
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Sources manifest not found at '{path}'."
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Failed to parse JSON in manifest '{path}': {exc.msg} "
            f"(line {exc.lineno}, column {exc.colno})."
        ) from exc

    raw_entries = _extract_raw_entries(payload, path)

    entries: list[SourceEntry] = []
    seen_ids: set[str] = set()
    missing_files: list[str] = []

    for idx, item in enumerate(raw_entries):
        entry = _parse_entry(item, idx)
        if entry.document_id in seen_ids:
            raise ValueError(
                f"Duplicate document_id '{entry.document_id}' in manifest '{path}'."
            )
        seen_ids.add(entry.document_id)

        resolved_path = entry.resolve_local_path(raw_dir=base_raw_dir)
        if verify_files and resolved_path is not None and not resolved_path.is_file():
            missing_files.append(f"{entry.document_id}: {resolved_path}")

        entries.append(entry)

    if missing_files:
        formatted = "\n".join(f"  - {item}" for item in missing_files)
        raise FileNotFoundError(
            f"Missing raw source file(s) referenced by '{path}':\n{formatted}"
        )

    return entries
