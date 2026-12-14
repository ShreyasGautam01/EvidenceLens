"""Tests for structure-aware chunking."""

from __future__ import annotations

from evidencelens.index.chunker import chunk_document
from evidencelens.ingest.markdown import parse_markdown
from evidencelens.ingest.tree import build_sections

DOCUMENT = (
    """# Grounded Retrieval

Retrieval augmented generation combines search with language models.
Hybrid retrieval fuses lexical and dense signals.

## Evidence Selection

Reranking improves precision. Context assembly budgets evidence.

### Details

Short detail paragraph.

## Long Section

"""
    + "word " * 400
)


def _chunks(target_tokens: int = 64):
    parsed = parse_markdown(DOCUMENT)
    sections = build_sections(parsed, document_id="doc_1", document_title="Paper")
    chunks = chunk_document(
        document_id="doc_1",
        content=parsed.text,
        sections=sections,
        target_tokens=target_tokens,
    )
    return parsed.text, sections, chunks


def test_spans_reconstruct_every_chunk() -> None:
    content, _, chunks = _chunks()
    assert chunks
    for chunk in chunks:
        assert content[chunk.char_start : chunk.char_end] == chunk.text


def test_chunks_cover_all_non_whitespace() -> None:
    content, _, chunks = _chunks()
    cursor = 0
    for chunk in chunks:
        assert content[cursor : chunk.char_start].strip() == ""
        cursor = chunk.char_end
    assert content[cursor:].strip() == ""


def test_chunks_stay_within_their_section() -> None:
    _, sections, chunks = _chunks()
    by_id = {section.id: section for section in sections}
    for chunk in chunks:
        assert chunk.section_id is not None
        section = by_id[chunk.section_id]
        assert section.char_start <= chunk.char_start
        assert chunk.char_end <= section.char_end


def test_respects_token_budget() -> None:
    _, _, chunks = _chunks(target_tokens=64)
    assert all(chunk.token_count <= 64 for chunk in chunks)
    assert len(chunks) > 1


def test_long_paragraph_is_split() -> None:
    parsed = parse_markdown("# H\n\n" + "word " * 1000)
    sections = build_sections(parsed, document_id="d", document_title="T")
    chunks = chunk_document(
        document_id="d", content=parsed.text, sections=sections, target_tokens=32
    )
    assert len(chunks) > 10
    assert all(chunk.token_count <= 32 for chunk in chunks)


def test_unbroken_token_is_split_to_budget() -> None:
    parsed = parse_markdown("# H\n\n" + "x" * 5000)
    sections = build_sections(parsed, document_id="d", document_title="T")
    chunks = chunk_document(
        document_id="d", content=parsed.text, sections=sections, target_tokens=32
    )
    assert chunks
    assert all(chunk.token_count <= 32 for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks).replace("H", "") == "x" * 5000


def test_breadcrumbs_follow_the_section_path() -> None:
    _, _, chunks = _chunks()
    details = [chunk for chunk in chunks if "Details" in chunk.breadcrumb]
    assert details
    assert all(
        chunk.breadcrumb == "Grounded Retrieval > Evidence Selection > Details" for chunk in details
    )


def test_empty_document_produces_no_chunks() -> None:
    assert chunk_document(document_id="d", content="", sections=()) == ()


def _persisted_blocks(parsed):
    from evidencelens.models.document import PersistedBlock

    return tuple(
        PersistedBlock(
            id=f"block_{index}",
            document_id="doc_1",
            ordinal=index,
            kind=block.kind.value,
            text=block.text,
            char_start=block.char_start,
            char_end=block.char_end,
            page_start=block.page_start,
            page_end=block.page_end,
        )
        for index, block in enumerate(parsed.blocks)
    )


def test_tables_and_code_keep_their_kind() -> None:
    from evidencelens.models.document import UnitKind

    parsed = parse_markdown(
        "# Doc\n\n```py\nx = 1\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nAfter.\n"
    )
    sections = build_sections(parsed, document_id="doc_1", document_title="Doc")
    chunks = chunk_document(
        document_id="doc_1",
        content=parsed.text,
        sections=sections,
        target_tokens=64,
        blocks=_persisted_blocks(parsed),
    )
    kinds = {chunk.kind for chunk in chunks}
    assert UnitKind.CODE in kinds
    assert UnitKind.TABLE in kinds
    for chunk in chunks:
        assert parsed.text[chunk.char_start : chunk.char_end] == chunk.text


def test_page_map_gives_precise_pages() -> None:
    from evidencelens.ingest.blocks import BlockKind, RawBlock, assemble
    from evidencelens.ingest.pages import PageMap
    from evidencelens.models.document import Section

    parsed = assemble(
        [
            RawBlock(BlockKind.PARAGRAPH, "Page three text.", page_start=3, page_end=3),
            RawBlock(BlockKind.PARAGRAPH, "Page nine text.", page_start=9, page_end=9),
            RawBlock(BlockKind.PARAGRAPH, "Page twelve text.", page_start=12, page_end=12),
        ]
    )
    section = Section(
        id="section_1",
        document_id="doc_1",
        ordinal=0,
        level=0,
        path="Doc",
        char_start=0,
        char_end=len(parsed.text),
        page_start=3,
        page_end=12,
    )
    chunks = chunk_document(
        document_id="doc_1",
        content=parsed.text,
        sections=(section,),
        target_tokens=5,
        page_map=PageMap.from_blocks(parsed.blocks),
    )
    assert [chunk.page_start for chunk in chunks] == [3, 9, 12]
