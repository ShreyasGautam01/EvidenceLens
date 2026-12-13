"""Intermediate document representation shared by all parsers.

Parsers emit :class:`RawBlock` values; :func:`assemble` normalizes them and
computes exact character spans into the assembled document text. The
invariant ``parsed.text[block.char_start:block.char_end] == block.text``
holds for every block and is enforced by tests.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from evidencelens.ingest.normalize import normalize_block

BLOCK_SEPARATOR = "\n\n"


class BlockKind(StrEnum):
    """What a block contains."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    CODE = "code"
    CAPTION = "caption"


@dataclass(frozen=True)
class RawBlock:
    """A block as emitted by a parser, before span assignment."""

    kind: BlockKind
    text: str
    level: int | None = None
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class Block:
    """A normalized block anchored to a character span of the document text."""

    kind: BlockKind
    text: str
    char_start: int
    char_end: int
    level: int | None = None
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """The normalized output of a parser."""

    text: str
    blocks: tuple[Block, ...]
    title: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


def assemble(
    raw_blocks: Iterable[RawBlock],
    *,
    title: str | None = None,
    metadata: dict[str, str] | None = None,
) -> ParsedDocument:
    """Normalize blocks, concatenate them and assign exact character spans."""
    parts: list[str] = []
    blocks: list[Block] = []
    cursor = 0

    for raw in raw_blocks:
        text = normalize_block(raw.text, preserve_layout=raw.kind is BlockKind.CODE)
        if not text:
            continue
        if parts:
            cursor += len(BLOCK_SEPARATOR)
        start = cursor
        parts.append(text)
        cursor += len(text)
        blocks.append(
            Block(
                kind=raw.kind,
                text=text,
                char_start=start,
                char_end=cursor,
                level=raw.level,
                page_start=raw.page_start,
                page_end=raw.page_end,
            )
        )

    return ParsedDocument(
        text=BLOCK_SEPARATOR.join(parts),
        blocks=tuple(blocks),
        title=title,
        metadata=dict(metadata or {}),
    )
