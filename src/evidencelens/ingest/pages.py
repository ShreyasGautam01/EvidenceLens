"""Map character offsets to source page numbers.

Parsers record page ranges per block. A page map turns those into an
offset-ordered lookup so a chunk that lands on page 9 of a 3-12 section is
cited as page 9, not as the whole section range.
"""

from __future__ import annotations

import bisect
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from evidencelens.ingest.blocks import Block


@dataclass(frozen=True)
class PageMap:
    """Sorted ``(char_offset, page)`` entries."""

    entries: tuple[tuple[int, int], ...] = ()

    @classmethod
    def from_blocks(cls, blocks: Sequence[Block]) -> PageMap:
        entries = {
            (block.char_start, block.page_start) for block in blocks if block.page_start is not None
        }
        return cls(tuple(sorted(entries)))

    @classmethod
    def from_json(cls, raw: str | None) -> PageMap:
        if not raw:
            return cls()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return cls()
        if not isinstance(payload, list):
            return cls()
        entries: list[tuple[int, int]] = []
        for item in payload:
            if (
                isinstance(item, list)
                and len(item) == 2
                and isinstance(item[0], int)
                and isinstance(item[1], int)
            ):
                entries.append((item[0], item[1]))
        return cls(tuple(sorted(entries)))

    def to_json(self) -> str:
        return json.dumps([list(entry) for entry in self.entries])

    def page_at(self, offset: int) -> int | None:
        """Page containing a character offset, if known."""
        if not self.entries:
            return None
        index = bisect.bisect_right(self.entries, (offset, sys.maxsize)) - 1
        if index < 0:
            return self.entries[0][1]
        return self.entries[index][1]

    def page_range(self, start: int, end: int) -> tuple[int | None, int | None]:
        """First and last page touched by ``[start, end)``."""
        if not self.entries:
            return (None, None)
        last_offset = max(start, end - 1)
        return (self.page_at(start), self.page_at(last_offset))
