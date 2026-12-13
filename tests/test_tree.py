"""Tests for section tree construction."""

from __future__ import annotations

from evidencelens.ingest.markdown import parse_markdown
from evidencelens.ingest.tree import build_sections


def test_nesting_parents_and_paths() -> None:
    document = parse_markdown("# Top\n\nintro\n\n## Child\n\nchild text\n\n# Second\n\nmore\n")
    sections = build_sections(document, document_id="doc_1", document_title="Paper")
    root, top, child, second = sections
    assert root.level == 0
    assert root.path == "Paper"
    assert top.parent_id == root.id
    assert child.parent_id == top.id
    assert second.parent_id == root.id
    assert child.path == "Top > Child"
    assert top.level == 1
    assert child.level == 2


def test_root_span_covers_whole_document() -> None:
    document = parse_markdown("# A\n\ntext\n")
    root = build_sections(document, document_id="d", document_title="T")[0]
    assert root.char_start == 0
    assert root.char_end == len(document.text)


def test_parent_span_includes_descendants() -> None:
    document = parse_markdown("# A\n\nalpha\n\n## B\n\nbeta\n\n# C\n\ngamma\n")
    by_title = {
        section.title: section
        for section in build_sections(document, document_id="d", document_title="T")
    }
    a, b, c = by_title["A"], by_title["B"], by_title["C"]
    assert a.char_start < b.char_start
    assert a.char_end >= b.char_end
    assert c.char_start > b.char_end
