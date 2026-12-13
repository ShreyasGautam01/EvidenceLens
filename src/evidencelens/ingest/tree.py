"""Build a document's section tree from parsed blocks.

Heading blocks open sections; following blocks belong to the deepest open
section. Section spans cover all descendant content, so a section can
always be expanded to its full context.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evidencelens.ingest.blocks import BlockKind, ParsedDocument
from evidencelens.models.document import Section
from evidencelens.utils.hashing import stable_id

_PATH_SEPARATOR = " › "


@dataclass
class _Node:
    id: str
    parent_id: str | None
    ordinal: int
    level: int
    title: str | None
    path: str
    start: int
    end: int
    page_start: int | None
    page_end: int | None
    children: list[_Node] = field(default_factory=list)


def _min_page(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _max_page(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def build_sections(
    parsed: ParsedDocument, *, document_id: str, document_title: str
) -> tuple[Section, ...]:
    """Return the flattened, pre-order section tree of a parsed document."""
    root = _Node(
        id=stable_id("sec", document_id, document_title, "root"),
        parent_id=None,
        ordinal=0,
        level=0,
        title=document_title,
        path=document_title,
        start=0,
        end=len(parsed.text),
        page_start=None,
        page_end=None,
    )
    stack = [root]

    for block in parsed.blocks:
        if block.kind is BlockKind.HEADING:
            level = block.level or 1
            while len(stack) > 1 and stack[-1].level >= level:
                stack.pop()
            parent = stack[-1]
            ordinal = len(parent.children)
            path = f"{parent.path}{_PATH_SEPARATOR}{block.text}" if parent.level > 0 else block.text
            node = _Node(
                id=stable_id("sec", document_id, path, str(ordinal)),
                parent_id=parent.id,
                ordinal=ordinal,
                level=level,
                title=block.text,
                path=path,
                start=block.char_start,
                end=block.char_end,
                page_start=block.page_start,
                page_end=block.page_end,
            )
            parent.children.append(node)
            stack.append(node)
        else:
            current = stack[-1]
            current.end = max(current.end, block.char_end)
            current.page_start = _min_page(current.page_start, block.page_start)
            current.page_end = _max_page(current.page_end, block.page_end)

    _finalize(root)
    sections: list[Section] = []
    _flatten(root, document_id, sections)
    return tuple(sections)


def _finalize(node: _Node) -> None:
    for child in node.children:
        _finalize(child)
        node.end = max(node.end, child.end)
        node.page_start = _min_page(node.page_start, child.page_start)
        node.page_end = _max_page(node.page_end, child.page_end)


def _flatten(node: _Node, document_id: str, out: list[Section]) -> None:
    out.append(
        Section(
            id=node.id,
            document_id=document_id,
            parent_id=node.parent_id,
            ordinal=node.ordinal,
            level=node.level,
            title=node.title,
            path=node.path,
            char_start=node.start,
            char_end=node.end,
            page_start=node.page_start,
            page_end=node.page_end,
        )
    )
    for child in node.children:
        _flatten(child, document_id, out)
