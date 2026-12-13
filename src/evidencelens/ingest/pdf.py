"""PDF parsing via pdfplumber.

Text lines are extracted with font size and vertical position. Font size
relative to the body text identifies headings, vertical gaps group lines
into paragraphs, and repeated page headers/footers are dropped. Page
numbers are preserved on every block so citations can point at the page.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber

from evidencelens.errors import IngestionError
from evidencelens.ingest.blocks import BlockKind, ParsedDocument, RawBlock, assemble

_HEADING_RATIO = 1.15
_BOLD_HEADING_RATIO = 1.02
_MAX_HEADING_LENGTH = 120


@dataclass(frozen=True)
class PdfLine:
    """One extracted text line with layout information."""

    text: str
    size: float
    top: float
    bottom: float
    page: int
    bold: bool = False
    page_height: float = 0.0


def _is_heading(line: PdfLine, body_size: float) -> bool:
    text = line.text.strip()
    if not text or len(text) > _MAX_HEADING_LENGTH:
        return False
    if line.size >= body_size * _HEADING_RATIO:
        return True
    return line.bold and line.size >= body_size * _BOLD_HEADING_RATIO and not text.endswith(".")


def _body_size(lines: Sequence[PdfLine]) -> float:
    sizes = [line.size for line in lines if line.text.strip()]
    return statistics.median(sizes) if sizes else 10.0


def _median_line_height(lines: Sequence[PdfLine]) -> float:
    heights = [max(line.bottom - line.top, 1.0) for line in lines]
    return statistics.median(heights) if heights else 12.0


def _drop_running_headers(lines: Sequence[PdfLine], page_count: int) -> list[PdfLine]:
    """Remove lines repeated near page edges across most pages.

    A line only counts as a running header/footer if it sits in the top or
    bottom 15% of its page *and* its digit-normalized text appears on at
    least 30% of pages (minimum 3). Body lines that merely share wording are
    kept because they are not at the page edges.
    """
    if page_count < 3:
        return list(lines)

    indexed = list(enumerate(lines))
    by_page: dict[int, list[tuple[int, PdfLine]]] = {}
    for index, line in indexed:
        by_page.setdefault(line.page, []).append((index, line))

    edge_indexes: set[int] = set()
    for page_lines in by_page.values():
        height = max(
            (line.page_height for _, line in page_lines if line.page_height > 0),
            default=max(line.bottom for _, line in page_lines)
            - min(line.top for _, line in page_lines),
        )
        margin = max(height, 1.0) * 0.08
        for index, line in page_lines:
            if line.top <= margin or line.bottom >= height - margin:
                edge_indexes.add(index)

    pages_by_key: dict[str, set[int]] = {}
    for index, line in indexed:
        if index not in edge_indexes:
            continue
        key = _header_key(line.text)
        if key:
            pages_by_key.setdefault(key, set()).add(line.page)

    threshold = max(3, int(page_count * 0.3))
    repeated = {key for key, pages in pages_by_key.items() if len(pages) >= threshold}
    return [
        line
        for index, line in indexed
        if index not in edge_indexes or _header_key(line.text) not in repeated
    ]


def _header_key(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def _join_lines(lines: Sequence[str]) -> str:
    joined = ""
    for line in lines:
        text = line.strip()
        if not text:
            continue
        if not joined:
            joined = text
        elif joined.endswith("-") and text[:1].islower():
            joined = joined[:-1] + text
        else:
            joined = f"{joined} {text}"
    return joined


def lines_to_blocks(lines: Sequence[PdfLine], page_count: int) -> list[RawBlock]:
    """Convert extracted PDF lines into raw blocks (pure and testable)."""
    kept = _drop_running_headers(lines, page_count)
    if not kept:
        return []

    body = _body_size(kept)
    heading_sizes = sorted(
        {round(line.size, 1) for line in kept if _is_heading(line, body)}, reverse=True
    )
    line_height = _median_line_height(kept)

    blocks: list[RawBlock] = []
    paragraph: list[PdfLine] = []

    def flush() -> None:
        if not paragraph:
            return
        text = _join_lines([line.text for line in paragraph])
        if text:
            blocks.append(
                RawBlock(
                    BlockKind.PARAGRAPH,
                    text,
                    page_start=min(line.page for line in paragraph),
                    page_end=max(line.page for line in paragraph),
                )
            )
        paragraph.clear()

    previous: PdfLine | None = None
    for line in kept:
        if _is_heading(line, body):
            flush()
            level = heading_sizes.index(round(line.size, 1)) + 1
            blocks.append(
                RawBlock(
                    BlockKind.HEADING,
                    line.text.strip(),
                    level=min(level, 6),
                    page_start=line.page,
                    page_end=line.page,
                )
            )
            previous = None
            continue
        if previous is not None and (
            line.page != previous.page or line.top - previous.bottom > 0.6 * line_height
        ):
            flush()
        paragraph.append(line)
        previous = line

    flush()
    return blocks


def parse_pdf(path: Path) -> ParsedDocument:
    """Extract and structure a PDF file."""
    try:
        with pdfplumber.open(path) as pdf:
            page_count = len(pdf.pages)
            metadata: dict[str, Any] = dict(pdf.metadata or {})
            lines: list[PdfLine] = []
            for number, page in enumerate(pdf.pages, start=1):
                for extracted in page.extract_text_lines():
                    chars = extracted.get("chars") or []
                    sizes = [float(char.get("size", 0.0)) for char in chars]
                    fonts = [str(char.get("fontname", "")) for char in chars]
                    lines.append(
                        PdfLine(
                            text=str(extracted.get("text", "")),
                            size=max(sizes, default=0.0),
                            top=float(extracted.get("top", 0.0)),
                            bottom=float(extracted.get("bottom", 0.0)),
                            page=number,
                            bold=any("bold" in font.lower() for font in fonts),
                            page_height=float(page.height),
                        )
                    )
    except Exception as exc:  # pdfplumber surfaces many low-level error types
        raise IngestionError(f"cannot parse PDF '{path.name}': {exc}") from exc

    title = metadata.get("Title")
    title_text = str(title).strip() if title else None
    return assemble(
        lines_to_blocks(lines, page_count),
        title=title_text or None,
        metadata={"parser": "pdf", "pages": str(page_count)},
    )
