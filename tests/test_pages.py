"""Tests for page-offset mapping."""

from __future__ import annotations

from evidencelens.ingest.blocks import BlockKind, RawBlock, assemble
from evidencelens.ingest.pages import PageMap


def _blocks():
    return assemble(
        [
            RawBlock(BlockKind.PARAGRAPH, "one", page_start=3, page_end=3),
            RawBlock(BlockKind.PARAGRAPH, "two", page_start=9, page_end=9),
            RawBlock(BlockKind.PARAGRAPH, "three", page_start=12, page_end=12),
        ]
    ).blocks


def test_page_at_offsets() -> None:
    page_map = PageMap.from_blocks(_blocks())
    assert page_map.page_at(0) == 3
    second_start = page_map.entries[1][0]
    assert page_map.page_at(second_start) == 9
    assert page_map.page_at(10_000) == 12


def test_page_range_uses_actual_offsets() -> None:
    page_map = PageMap.from_blocks(_blocks())
    assert page_map.page_range(0, 5) == (3, 3)
    assert page_map.page_range(0, len("one\n\ntwo\n\nthree")) == (3, 12)


def test_empty_page_map() -> None:
    assert PageMap().page_at(0) is None
    assert PageMap().page_range(0, 10) == (None, None)


def test_json_round_trip() -> None:
    page_map = PageMap.from_blocks(_blocks())
    assert PageMap.from_json(page_map.to_json()) == page_map
    assert PageMap.from_json(None) == PageMap()
    assert PageMap.from_json("not json") == PageMap()
