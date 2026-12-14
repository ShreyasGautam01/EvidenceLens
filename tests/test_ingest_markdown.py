"""Tests for the Markdown parser."""

from __future__ import annotations

from evidencelens.ingest.blocks import BlockKind
from evidencelens.ingest.markdown import parse_markdown

SAMPLE = """# Paper

Intro text.

## Method

Some method.

```python
x = 1
```

| a | b |
|---|---|
| 1 | 2 |

### Details

More.
"""


def test_structure_and_levels() -> None:
    document = parse_markdown(SAMPLE)
    kinds = [block.kind for block in document.blocks]
    assert kinds == [
        BlockKind.HEADING,
        BlockKind.PARAGRAPH,
        BlockKind.HEADING,
        BlockKind.PARAGRAPH,
        BlockKind.CODE,
        BlockKind.TABLE,
        BlockKind.HEADING,
        BlockKind.PARAGRAPH,
    ]
    levels = [block.level for block in document.blocks if block.kind is BlockKind.HEADING]
    assert levels == [1, 2, 3]
    assert document.title == "Paper"


def test_paragraph_merges_contiguous_lines() -> None:
    document = parse_markdown("line one\nline two\n\nnext")
    assert len(document.blocks) == 2
    assert document.blocks[0].text == "line one\nline two"


def test_table_stays_atomic() -> None:
    document = parse_markdown("| a | b |\n|---|---|\n| 1 | 2 |\n")
    assert len(document.blocks) == 1
    assert document.blocks[0].kind is BlockKind.TABLE
    assert "| 1 | 2 |" in document.blocks[0].text


def test_unclosed_code_fence_is_tolerated() -> None:
    document = parse_markdown("```\ncode without end")
    assert document.blocks[-1].kind is BlockKind.CODE
    assert document.blocks[-1].text == "code without end"


def test_utf8_bom_does_not_break_headings(tmp_path) -> None:
    from evidencelens.ingest.service import parse_file

    source = tmp_path / "bom.md"
    source.write_text("\ufeff# Title\n\nBody.\n", encoding="utf-8")
    document = parse_file(source)
    assert document.blocks[0].kind is BlockKind.HEADING
    assert document.blocks[0].text == "Title"


def test_setext_headings() -> None:
    document = parse_markdown("Title\n=====\n\nSub\n---\n\nBody\n")
    headings = [
        (block.text, block.level) for block in document.blocks if block.kind is BlockKind.HEADING
    ]
    assert headings == [("Title", 1), ("Sub", 2)]
