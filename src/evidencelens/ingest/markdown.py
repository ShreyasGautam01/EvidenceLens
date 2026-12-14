"""Markdown parsing into normalized blocks.

A deliberately small block-level parser: headings, fenced code, pipe tables
and paragraphs. Inline markup is preserved as-is; retrieval works on text,
not rendered HTML.
"""

from __future__ import annotations

import re

from evidencelens.ingest.blocks import BlockKind, ParsedDocument, RawBlock, assemble

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_TABLE_SEPARATOR = re.compile(r"^\|?[\s:|-]+\|?$")
_FENCE = ("```", "~~~")
_SETEXT_BLOCKED = ("#", "|", ">", "-", "*", "+", "```", "~~~")


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    return bool(_TABLE_SEPARATOR.match(stripped)) and "-" in stripped


def _setext_level(lines: list[str], index: int) -> int | None:
    """Level of a setext heading (text underlined by === or ---), if any."""
    if index + 1 >= len(lines):
        return None
    current = lines[index].strip()
    if not current or current.startswith(_SETEXT_BLOCKED):
        return None
    underline = lines[index + 1].strip()
    if re.fullmatch(r"=+", underline):
        return 1
    if re.fullmatch(r"-+", underline):
        return 2
    return None


def parse_markdown(text: str) -> ParsedDocument:
    """Parse Markdown text into a :class:`ParsedDocument`."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    raw: list[RawBlock] = []
    title: str | None = None
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        if stripped.startswith(_FENCE):
            fence = stripped[:3]
            i += 1
            code: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith(fence):
                code.append(lines[i])
                i += 1
            i += 1  # closing fence (or end of input)
            raw.append(RawBlock(BlockKind.CODE, "\n".join(code)))
            continue

        heading = _HEADING.match(stripped)
        if heading:
            heading_text = heading.group(2).strip()
            if title is None:
                title = heading_text
            raw.append(RawBlock(BlockKind.HEADING, heading_text, level=len(heading.group(1))))
            i += 1
            continue

        setext_level = _setext_level(lines, i)
        if setext_level is not None:
            if title is None:
                title = stripped
            raw.append(RawBlock(BlockKind.HEADING, stripped, level=setext_level))
            i += 2
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and _is_table_separator(lines[i + 1]):
            table: list[str] = [line]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                table.append(lines[i])
                i += 1
            raw.append(RawBlock(BlockKind.TABLE, "\n".join(table)))
            continue

        paragraph: list[str] = [line]
        i += 1
        while i < len(lines):
            following = lines[i]
            candidate = following.strip()
            if (
                not candidate
                or candidate.startswith("#")
                or candidate.startswith(_FENCE)
                or (candidate.startswith("|") and _is_table_separator(following))
            ):
                break
            paragraph.append(following)
            i += 1
        raw.append(RawBlock(BlockKind.PARAGRAPH, "\n".join(paragraph)))

    return assemble(raw, title=title, metadata={"parser": "markdown"})
