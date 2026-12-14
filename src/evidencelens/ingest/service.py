"""Ingestion service: parse files and persist their document trees."""

from __future__ import annotations

import bisect
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from evidencelens.errors import IngestionError
from evidencelens.ingest.blocks import Block, ParsedDocument
from evidencelens.ingest.markdown import parse_markdown
from evidencelens.ingest.pages import PageMap
from evidencelens.ingest.pdf import parse_pdf
from evidencelens.ingest.text import parse_text
from evidencelens.ingest.tree import build_sections
from evidencelens.models.document import (
    DocumentFormat,
    PersistedBlock,
    Section,
    utc_now,
)
from evidencelens.store.database import Database
from evidencelens.utils.hashing import content_hash, stable_id

_SUFFIX_FORMATS = {
    ".md": DocumentFormat.MARKDOWN,
    ".markdown": DocumentFormat.MARKDOWN,
    ".txt": DocumentFormat.TEXT,
    ".pdf": DocumentFormat.PDF,
}


@dataclass(frozen=True)
class IngestResult:
    """Outcome of ingesting one file."""

    document_id: str
    source: Path
    title: str
    format: DocumentFormat
    sections: int
    blocks: int
    skipped: bool


def detect_format(path: Path) -> DocumentFormat:
    """Map a file suffix to a supported document format."""
    document_format = _SUFFIX_FORMATS.get(path.suffix.lower())
    if document_format is None:
        raise IngestionError(f"unsupported file type: '{path.suffix or '(none)'}'")
    return document_format


def parse_file(path: Path) -> ParsedDocument:
    """Parse a file into a normalized document."""
    document_format = detect_format(path)
    if document_format is DocumentFormat.PDF:
        return parse_pdf(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise IngestionError(f"cannot read '{path}': {exc}") from exc
    if document_format is DocumentFormat.MARKDOWN:
        return parse_markdown(text)
    if document_format is DocumentFormat.TEXT:
        return parse_text(text)
    raise IngestionError(f"unsupported file type: {document_format}")  # pragma: no cover


def _section_for_block(
    block: Block, sections: Sequence[Section], starts: Sequence[int]
) -> str | None:
    index = bisect.bisect_right(starts, block.char_start) - 1
    while index >= 0:
        section = sections[index]
        if section.char_end >= block.char_end:
            return section.id
        index -= 1
    return None


def _persisted_blocks(
    blocks: Sequence[Block], sections: Sequence[Section], document_id: str
) -> list[PersistedBlock]:
    starts = [section.char_start for section in sections]
    persisted: list[PersistedBlock] = []
    for ordinal, block in enumerate(blocks):
        persisted.append(
            PersistedBlock(
                id=stable_id(
                    "blk",
                    document_id,
                    str(ordinal),
                    str(block.char_start),
                    str(block.char_end),
                    content_hash(block.text),
                ),
                document_id=document_id,
                section_id=_section_for_block(block, sections, starts),
                ordinal=ordinal,
                kind=block.kind.value,
                text=block.text,
                char_start=block.char_start,
                char_end=block.char_end,
                page_start=block.page_start,
                page_end=block.page_end,
            )
        )
    return persisted


class Ingestor:
    """Persists parsed documents, their section trees, blocks and page maps."""

    def __init__(self, database: Database, collection: str = "default") -> None:
        self._database = database
        self._collection = collection

    def ingest_path(self, path: Path, *, max_bytes: int | None = None) -> IngestResult:
        """Ingest one file. Re-ingesting unchanged, fully stored content is a no-op."""
        source = path.expanduser().resolve()
        if not source.is_file():
            raise IngestionError(f"file not found: {path}")
        if max_bytes is not None and source.stat().st_size > max_bytes:
            raise IngestionError(
                f"file too large: {source.stat().st_size} bytes (limit {max_bytes})"
            )

        parsed = parse_file(source)
        if not parsed.text.strip():
            raise IngestionError(
                f"document contains no extractable text: {path}"
                " (scanned PDFs require OCR, which is not supported)"
            )
        document_format = detect_format(source)
        digest = content_hash(parsed.text)
        collection_id = stable_id("col", self._collection)
        document_id = stable_id("doc", collection_id, digest)
        source_uri = source.as_uri()
        title = parsed.title or source.stem

        with self._database.session() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO collections (id, name, created_at) VALUES (?, ?, ?)",
                (collection_id, self._collection, utc_now().isoformat()),
            )
            existing = conn.execute(
                "SELECT id, page_map_json FROM documents"
                " WHERE collection_id = ? AND content_hash = ?",
                (collection_id, digest),
            ).fetchone()

            if existing is not None:
                document_id = str(existing["id"])
                complete = existing["page_map_json"] is not None and (
                    conn.execute(
                        "SELECT 1 FROM blocks WHERE document_id = ? LIMIT 1",
                        (document_id,),
                    ).fetchone()
                    is not None
                )
                if complete:
                    count = conn.execute(
                        "SELECT COUNT(*) AS n FROM sections WHERE document_id = ?",
                        (document_id,),
                    ).fetchone()
                    block_count = conn.execute(
                        "SELECT COUNT(*) AS n FROM blocks WHERE document_id = ?",
                        (document_id,),
                    ).fetchone()
                    return IngestResult(
                        document_id=document_id,
                        source=source,
                        title=title,
                        format=document_format,
                        sections=int(count["n"]) if count is not None else 0,
                        blocks=int(block_count["n"]) if block_count is not None else 0,
                        skipped=True,
                    )
                # An older document predates blocks/page maps: replace it.
                conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            else:
                # A changed source replaces its previous version (cascades to
                # sections, blocks and units).
                conn.execute(
                    "DELETE FROM documents WHERE collection_id = ? AND source_uri = ?",
                    (collection_id, source_uri),
                )

            sections = build_sections(parsed, document_id=document_id, document_title=title)
            blocks = _persisted_blocks(parsed.blocks, sections, document_id)
            page_map = PageMap.from_blocks(parsed.blocks)
            metadata = {**parsed.metadata, "title": title}
            conn.execute(
                "INSERT INTO documents"
                " (id, collection_id, source_uri, format, title, content_hash,"
                "  size_bytes, metadata_json, ingested_at, content, page_map_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    document_id,
                    collection_id,
                    source_uri,
                    document_format.value,
                    title,
                    digest,
                    source.stat().st_size,
                    json.dumps(metadata, ensure_ascii=False),
                    utc_now().isoformat(),
                    parsed.text,
                    page_map.to_json(),
                ),
            )
            conn.executemany(
                "INSERT INTO sections"
                " (id, document_id, parent_id, ordinal, level, title, path,"
                "  char_start, char_end, page_start, page_end)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        section.id,
                        section.document_id,
                        section.parent_id,
                        section.ordinal,
                        section.level,
                        section.title,
                        section.path,
                        section.char_start,
                        section.char_end,
                        section.page_start,
                        section.page_end,
                    )
                    for section in sections
                ],
            )
            conn.executemany(
                "INSERT INTO blocks"
                " (id, document_id, section_id, ordinal, kind, text,"
                "  char_start, char_end, page_start, page_end)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        block.id,
                        block.document_id,
                        block.section_id,
                        block.ordinal,
                        block.kind,
                        block.text,
                        block.char_start,
                        block.char_end,
                        block.page_start,
                        block.page_end,
                    )
                    for block in blocks
                ],
            )

        return IngestResult(
            document_id=document_id,
            source=source,
            title=title,
            format=document_format,
            sections=len(sections),
            blocks=len(blocks),
            skipped=False,
        )
