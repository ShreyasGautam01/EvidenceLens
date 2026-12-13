"""Tests for the block assembler and its span invariant."""

from __future__ import annotations

from evidencelens.ingest.blocks import BlockKind, RawBlock, assemble
from evidencelens.ingest.markdown import parse_markdown


def test_spans_reconstruct_every_block() -> None:
    document = parse_markdown(
        "# Title\n\nFirst para.\n\n```py\nx = 1\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    )
    assert document.blocks
    for block in document.blocks:
        assert document.text[block.char_start : block.char_end] == block.text


def test_blocks_are_separated_by_blank_lines() -> None:
    document = assemble(
        [RawBlock(BlockKind.PARAGRAPH, "one"), RawBlock(BlockKind.PARAGRAPH, "two")]
    )
    assert document.text == "one\n\ntwo"
    assert document.blocks[1].char_start == 5


def test_empty_blocks_are_dropped() -> None:
    document = assemble([RawBlock(BlockKind.PARAGRAPH, "   "), RawBlock(BlockKind.PARAGRAPH, "x")])
    assert len(document.blocks) == 1


def test_code_layout_is_preserved() -> None:
    document = assemble([RawBlock(BlockKind.CODE, "def f():\n    return 1")])
    assert document.blocks[0].text == "def f():\n    return 1"


def test_soft_hyphens_are_removed() -> None:
    document = assemble([RawBlock(BlockKind.PARAGRAPH, "hy\u00adphen")])
    assert document.text == "hyphen"
