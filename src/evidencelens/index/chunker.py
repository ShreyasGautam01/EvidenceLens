"""Structure-aware chunking.

Documents are split into retrievable units that never cross a section
boundary. Each section contributes only its *direct* text (the text not
owned by a child section), so every character of the document belongs to
exactly one unit. Units are packed up to a token budget at paragraph,
sentence or word boundaries, and always keep an exact character span into
the stored document text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from evidencelens.models.document import Section, UnitKind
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

    chunks: list[Chunk] = []
    for section in sorted(sections, key=lambda section: section.char_start):
        for segment_start, segment_end in _direct_segments(
            section, children.get(section.id, []), len(content)
        ):
            spans = _pieces(content, segment_start, segment_end, target_tokens)
            chunks.extend(_pack(content, spans, section, document_id, target_tokens))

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
    return pieces


def _pack(
    content: str,
    spans: list[tuple[int, int]],
    section: Section,
    document_id: str,
    target_tokens: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    current_start: int | None = None
    current_end = 0

    def flush() -> None:
        nonlocal current_start, current_end
        if current_start is None:
            return
        text = content[current_start:current_end]
        chunks.append(
            Chunk(
                id=stable_id(
                    "unit", document_id, str(current_start), str(current_end), content_hash(text)
                ),
                document_id=document_id,
                section_id=section.id,
                kind=UnitKind.TEXT,
                text=text,
                breadcrumb=section.path,
                char_start=current_start,
                char_end=current_end,
                page_start=section.page_start,
                page_end=section.page_end,
                token_count=estimate_tokens(text),
                ordinal=0,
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
