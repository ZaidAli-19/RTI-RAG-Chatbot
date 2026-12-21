"""HTML extraction utilities for approved public government guidance pages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

DEFAULT_USER_AGENT: str = "CitizenRightsGuideBot/1.0 (+public-guidance-rag)"
_BOILERPLATE_TAGS: frozenset[str] = frozenset(
    {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg"}
)
_HEADING_TAGS: dict[str, int] = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
_BLOCK_TAGS: frozenset[str] = frozenset({"p", "li", "table", "blockquote"})


@dataclass(frozen=True)
class WebSectionBlock:
    """Logical heading-delimited text block extracted from an HTML document."""

    heading: Optional[str]
    text: str
    level: Optional[int] = None


def _normalize_text(text: str) -> str:
    """Collapse internal whitespace cleanly while preserving content."""
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _format_table(table: Tag) -> str:
    """Convert an HTML table into compact pipe-separated text rows."""
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [_normalize_text(cell.get_text(" ", strip=True)) for cell in tr.find_all(["th", "td"])]
        cells = [cell for cell in cells if cell]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _walk_content_nodes(root: Tag) -> list[tuple[str, str, Optional[int]]]:
    """Walk headings and block tags in document order without duplicating nested content."""
    items: list[tuple[str, str, Optional[int]]] = []

    def _visit(node: Tag | NavigableString) -> None:
        if not isinstance(node, Tag):
            return
        name = node.name.lower()
        if name in _HEADING_TAGS:
            text = _normalize_text(node.get_text(" ", strip=True))
            if text:
                items.append(("heading", text, _HEADING_TAGS[name]))
            return
        if name == "table":
            table_text = _format_table(node)
            if table_text:
                items.append(("text", table_text, None))
            return
        if name == "li":
            text = _normalize_text(node.get_text(" ", strip=True))
            if text:
                items.append(("text", f"- {text}", None))
            return
        if name in {"p", "blockquote"}:
            text = _normalize_text(node.get_text(" ", strip=True))
            if text:
                items.append(("text", text, None))
            return
        for child in node.children:
            _visit(child)

    _visit(root)
    return items


def extract_html_blocks(html: str) -> list[WebSectionBlock]:
    """Extract clean heading-delimited blocks from raw HTML.

    Strips navigation, scripts, styles, headers, footers, and other boilerplate,
    preserving headings (`h1`–`h4`), paragraphs, lists, and tables.
    """
    if not isinstance(html, str) or not html.strip():
        raise ValueError("HTML content is empty.")

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_BOILERPLATE_TAGS):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.find("body") or soup
    nodes = _walk_content_nodes(root)

    blocks: list[WebSectionBlock] = []
    current_heading: Optional[str] = None
    current_level: Optional[int] = None
    current_parts: list[str] = []

    def _flush() -> None:
        if current_parts:
            text = "\n\n".join(current_parts).strip()
            if text:
                blocks.append(
                    WebSectionBlock(
                        heading=current_heading,
                        text=text,
                        level=current_level,
                    )
                )
            current_parts.clear()

    for kind, value, level in nodes:
        if kind == "heading":
            _flush()
            current_heading = value
            current_level = level
        else:
            current_parts.append(value)

    _flush()

    # Fallback if HTML contained raw text with no semantic p/li/table/heading wrappers.
    if not blocks:
        fallback_text = _normalize_text(root.get_text(" ", strip=True))
        if fallback_text:
            blocks.append(WebSectionBlock(heading=None, text=fallback_text, level=None))

    if not blocks:
        raise ValueError("No readable text content found after stripping HTML boilerplate.")

    return blocks


def fetch_webpage_html(
    url: str,
    *,
    timeout: float = 15.0,
    session: Any = None,
) -> str:
    """Fetch a public HTML page politely with explicit User-Agent and timeout."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("A non-empty URL is required to fetch webpage HTML.")

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
    }
    requester = session.get if session is not None else requests.get
    response = requester(url.strip(), headers=headers, timeout=timeout)
    response.raise_for_status()

    html = response.text or ""
    if not html.strip():
        raise ValueError(f"Fetched empty response body from '{url}'.")
    return html


def extract_webpage_blocks(
    *,
    local_path: Path | str | None = None,
    source_url: str | None = None,
    timeout: float = 15.0,
    session: Any = None,
) -> list[WebSectionBlock]:
    """Extract `WebSectionBlock`s from a local HTML snapshot or public URL.

    Prefers `local_path` when supplied for deterministic offline reproducibility.
    """
    if local_path is not None:
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"HTML snapshot not found: '{path}'.")
        html = path.read_text(encoding="utf-8", errors="replace")
        return extract_html_blocks(html)

    if source_url is not None:
        html = fetch_webpage_html(source_url, timeout=timeout, session=session)
        return extract_html_blocks(html)

    raise ValueError("Either 'local_path' or 'source_url' must be provided.")
