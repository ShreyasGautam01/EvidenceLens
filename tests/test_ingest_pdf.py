"""Tests for PDF line structuring (pure, no binary fixtures needed)."""

from __future__ import annotations

from evidencelens.ingest.blocks import BlockKind
from evidencelens.ingest.pdf import PdfLine, lines_to_blocks, order_page_lines


def _line(
    text: str,
    *,
    size: float = 10.0,
    top: float = 0.0,
    page: int = 1,
    bold: bool = False,
    page_height: float = 100.0,
    x0: float = 72.0,
    x1: float = 200.0,
) -> PdfLine:
    return PdfLine(
        text=text,
        size=size,
        top=top,
        bottom=top + 12,
        page=page,
        bold=bold,
        page_height=page_height,
        x0=x0,
        x1=x1,
    )


def test_heading_detected_by_font_size() -> None:
    lines = [
        _line("A Paper Title", size=18, top=0),
        _line("Body text line.", size=10, top=30),
    ]
    blocks = lines_to_blocks(lines, page_count=1)
    assert blocks[0].kind is BlockKind.HEADING
    assert blocks[0].level == 1
    assert blocks[0].text == "A Paper Title"


def test_paragraph_groups_close_lines() -> None:
    lines = [
        _line("First line", top=0),
        _line("second line", top=12),
        _line("far away", top=100),
    ]
    blocks = lines_to_blocks(lines, page_count=1)
    assert len(blocks) == 2
    assert blocks[0].text == "First line second line"


def test_hyphenated_line_breaks_are_joined() -> None:
    lines = [_line("retrie-", top=0), _line("val works", top=12)]
    blocks = lines_to_blocks(lines, page_count=1)
    assert blocks[0].text == "retrieval works"


def test_running_headers_are_dropped() -> None:
    lines: list[PdfLine] = []
    for page in range(1, 5):
        lines.append(_line("Journal of Testing 2026", size=8, top=0, page=page))
        lines.append(_line(f"Body page {page}", top=40, page=page))
    blocks = lines_to_blocks(lines, page_count=4)
    text = " ".join(block.text for block in blocks)
    assert "Journal of Testing" not in text
    assert "Body page 1" in text


def test_page_change_starts_new_block_and_keeps_pages() -> None:
    lines = [_line("page one", top=0, page=1), _line("page two", top=0, page=2)]
    blocks = lines_to_blocks(lines, page_count=2)
    assert len(blocks) == 2
    assert blocks[0].page_start == 1
    assert blocks[1].page_start == 2


def test_two_column_page_reads_column_wise() -> None:
    lines = [
        _line("left one", top=100, x0=72, x1=200),
        _line("right one", top=100, x0=320, x1=500),
        _line("left two", top=120, x0=72, x1=200),
        _line("right two", top=120, x0=320, x1=500),
        _line("left three", top=140, x0=72, x1=200),
        _line("right three", top=140, x0=320, x1=500),
    ]
    ordered = order_page_lines(lines)
    assert [line.text for line in ordered] == [
        "left one",
        "left two",
        "left three",
        "right one",
        "right two",
        "right three",
    ]


def test_full_width_title_flushes_columns() -> None:
    lines = [
        _line("left one", top=100, x0=72, x1=200),
        _line("right one", top=100, x0=320, x1=500),
        _line("Title spanning both", top=50, x0=72, x1=500, size=18),
        _line("left two", top=120, x0=72, x1=200),
        _line("right two", top=120, x0=320, x1=500),
    ]
    ordered = order_page_lines(lines)
    assert ordered[0].text == "Title spanning both"
    assert [line.text for line in ordered[1:]] == [
        "left one",
        "left two",
        "right one",
        "right two",
    ]


def test_single_column_keeps_vertical_order() -> None:
    lines = [
        _line("one", top=0),
        _line("two", top=20),
        _line("three", top=40),
        _line("four", top=60),
    ]
    assert [line.text for line in order_page_lines(lines)] == [
        "one",
        "two",
        "three",
        "four",
    ]
