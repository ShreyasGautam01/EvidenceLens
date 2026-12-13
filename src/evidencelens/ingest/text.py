"""Plain-text parsing: blank-line separated paragraphs."""

from __future__ import annotations

import re

from evidencelens.ingest.blocks import BlockKind, ParsedDocument, RawBlock, assemble

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def parse_text(text: str) -> ParsedDocument:
    """Parse plain text into a :class:`ParsedDocument`."""
    raw = [
        RawBlock(BlockKind.PARAGRAPH, paragraph)
        for paragraph in _PARAGRAPH_BREAK.split(text)
        if paragraph.strip()
    ]
    return assemble(raw, metadata={"parser": "text"})
