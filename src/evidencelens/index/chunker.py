"""Structure-aware chunking.

Documents are split into retrievable units that never cross a section
boundary. Each section contributes only its direct text (not owned by a
child section), so every character belongs to exactly one unit.

When persisted blocks are available, tables and code stay atomic units with
their own kind while prose is packed up to a token budget at paragraph,
sentence or word boundaries. Page spans come from the document's page map
when available, so citations point at the actual page, not the section.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from evidencelens.ingest.blocks import BlockKind
from evidencelens.ingest.pages import PageMap
from evidencelens.models.document import PersistedBlock, Section, UnitKind
from evidencelens.utils.hashing import content_hash, stable_id

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit produced by the chunker."""

    id: str
    document_id: str
    section_id: str | None
    kind: UnitKind
    text: str
    breadcrumb: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    token_count: int
    ordinal: int


def estimate_tokens(text: str) -> int:
    """Cheap, model-agnostic token estimate (~4 characters per token)."""
    return max(1, (len(text) + 3) // 4)


def chunk_document(
    *,
    document_id: str,
    content: str,
    sections: tuple[Section, ...],
    target_tokens: int = 320,
    blocks: Sequence[PersistedBlock] = (),
    page_map: PageMap | None = None,
) -> tuple[Chunk, ...]:
    """Chunk a document along its section tree."""
    if not content or not sections:
        return ()

    children: dict[str, list[Section]] = {}
    for section in sections:
        if section.parent_id is not None:
            children.setdefault(section.parent_id, []).append(section)
    for siblings in children.values():
        siblings.sort(key=lambda section: section.char_start)

    block_starts = [block.char_start for block in blocks]
    chunks: list[Chunk] = []
    for section in sorted(sections, key=lambda section: section.char_start):
        for segment_start, segment_end in _direct_segments(
            section, children.get(section.id, []), len(content)
        ):
            segment_blocks = _blocks_in_segment(blocks, block_starts, segment_start, segment_end)
            if segment_blocks:
                chunks.extend(
                    _chunk_with_blocks(
                        content,
                        segment_start,
                        segment_end,
                        segment_blocks,
                        section,
                        document_id,
                        target_tokens,
                        page_map,
                    )
                )
            else:
                spans = _pieces(content, segment_start, segment_end, target_tokens)
                chunks.extend(
                    _pack(
                        content,
                        spans,
                        section,
                        document_id,
                        target_tokens,
                        UnitKind.TEXT,
                        page_map,
                    )
                )

    chunks.sort(key=lambda chunk: chunk.char_start)
    return tuple(replace(chunk, ordinal=ordinal) for ordinal, chunk in enumerate(chunks))


def _direct_segments(
    section: Section, children: list[Section], content_length: int
) -> list[tuple[int, int]]:
    """Text ranges owned by a section itself, excluding child sections."""
    start = max(0, min(section.char_start, content_length))
    end = max(start, min(section.char_end, content_length))
    segments: list[tuple[int, int]] = []
    cursor = start
    for child in children:
        child_start = max(cursor, min(child.char_start, end))
        if child_start > cursor:
            segments.append((cursor, child_start))
        cursor = max(cursor, min(child.char_end, end))
    if cursor < end:
        segments.append((cursor, end))
    return [
        (segment_start, segment_end)
        for segment_start, segment_end in segments
        if segment_end > segment_start
    ]


def _blocks_in_segment(
    blocks: Sequence[PersistedBlock], starts: Sequence[int], seg_start: int, seg_end: int
) -> list[PersistedBlock]:
    if not blocks:
        return []
    index = max(0, bisect.bisect_right(starts, seg_start) - 1)
    selected: list[PersistedBlock] = []
    for block in blocks[index:]:
        if block.char_start >= seg_end:
            break
        if block.char_end > seg_start:
            selected.append(block)
    return selected


def _chunk_with_blocks(
    content: str,
    seg_start: int,
    seg_end: int,
    blocks: Sequence[PersistedBlock],
    section: Section,
    document_id: str,
    target_tokens: int,
    page_map: PageMap | None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    text_spans: list[tuple[int, int]] = []

    def flush_text() -> None:
        if text_spans:
            chunks.extend(
                _pack(
                    content,
                    list(text_spans),
                    section,
                    document_id,
                    target_tokens,
                    UnitKind.TEXT,
                    page_map,
                )
            )
            text_spans.clear()

    for block in blocks:
        start = max(block.char_start, seg_start)
        end = min(block.char_end, seg_end)
        if end <= start:
            continue
        if block.kind in (BlockKind.TABLE.value, BlockKind.CODE.value):
            flush_text()
            kind = UnitKind.TABLE if block.kind == BlockKind.TABLE.value else UnitKind.CODE
            chunks.append(_make_chunk(content, start, end, section, document_id, kind, page_map))
        else:
            text_spans.extend(_split_span(content, start, end, target_tokens))
    flush_text()
    return chunks


def _make_chunk(
    content: str,
    start: int,
    end: int,
    section: Section,
    document_id: str,
    kind: UnitKind,
    page_map: PageMap | None,
) -> Chunk:
    text = content[start:end]
    if page_map is not None:
        page_start, page_end = page_map.page_range(start, end)
    else:
        page_start, page_end = section.page_start, section.page_end
    return Chunk(
        id=stable_id("unit", document_id, str(start), str(end), content_hash(text)),
        document_id=document_id,
        section_id=section.id,
        kind=kind,
        text=text,
        breadcrumb=section.path,
        char_start=start,
        char_end=end,
        page_start=page_start,
        page_end=page_end,
        token_count=estimate_tokens(text),
        ordinal=0,
    )


def _split_with_offsets(text: str, pattern: re.Pattern[str]) -> list[tuple[int, str]]:
    parts: list[tuple[int, str]] = []
    last = 0
    for match in pattern.finditer(text):
        parts.append((last, text[last : match.start()]))
        last = match.end()
    parts.append((last, text[last:]))
    return parts


def _pieces(content: str, start: int, end: int, target_tokens: int) -> list[tuple[int, int]]:
    """Split a segment into non-whitespace spans of at most ~target tokens."""
    text = content[start:end]
    pieces: list[tuple[int, int]] = []
    for offset, paragraph in _split_with_offsets(text, _PARAGRAPH_BREAK):
        stripped = paragraph.strip()
        if not stripped:
            continue
        paragraph_start = start + offset + (len(paragraph) - len(paragraph.lstrip()))
        paragraph_end = paragraph_start + len(stripped)
        pieces.extend(_split_span(content, paragraph_start, paragraph_end, target_tokens))
    return pieces


def _split_span(content: str, start: int, end: int, target_tokens: int) -> list[tuple[int, int]]:
    """Recursively split an oversized span at sentence, then word boundaries."""
    text = content[start:end]
    if estimate_tokens(text) <= target_tokens:
        return [(start, end)]

    sentences = _split_with_offsets(text, _SENTENCE_BREAK)
    if len(sentences) > 1:
        pieces: list[tuple[int, int]] = []
        for offset, sentence in sentences:
            stripped = sentence.strip()
            if not stripped:
                continue
            sentence_start = start + offset + (len(sentence) - len(sentence.lstrip()))
            pieces.extend(
                _split_span(content, sentence_start, sentence_start + len(stripped), target_tokens)
            )
        return pieces

    words = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
    pieces = []
    group_start: int | None = None
    group_end = 0
    for word_start, word_end in words:
        if group_start is not None and estimate_tokens(text[group_start:word_end]) > target_tokens:
            pieces.append((start + group_start, start + group_end))
            group_start = None
        if group_start is None:
            group_start = word_start
        group_end = word_end
    if group_start is not None:
        pieces.append((start + group_start, start + group_end))

    # Last resort: an unbroken token longer than the budget is split by
    # characters so no chunk can exceed the target without limit.
    final: list[tuple[int, int]] = []
    for piece_start, piece_end in pieces:
        if estimate_tokens(content[piece_start:piece_end]) <= target_tokens:
            final.append((piece_start, piece_end))
            continue
        max_chars = max(target_tokens * 4, 1)
        cursor = piece_start
        while cursor < piece_end:
            end = min(cursor + max_chars, piece_end)
            final.append((cursor, end))
            cursor = end
    return final


def _pack(
    content: str,
    spans: list[tuple[int, int]],
    section: Section,
    document_id: str,
    target_tokens: int,
    kind: UnitKind,
    page_map: PageMap | None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    current_start: int | None = None
    current_end = 0

    def flush() -> None:
        nonlocal current_start, current_end
        if current_start is None:
            return
        chunks.append(
            _make_chunk(
                content,
                current_start,
                current_end,
                section,
                document_id,
                kind,
                page_map,
            )
        )
        current_start = None
        current_end = 0

    for span_start, span_end in spans:
        if (
            current_start is not None
            and estimate_tokens(content[current_start:span_end]) > target_tokens
        ):
            flush()
        if current_start is None:
            current_start, current_end = span_start, span_end
        else:
            current_end = span_end
    flush()
    return chunks
