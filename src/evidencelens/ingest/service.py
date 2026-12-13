"""Ingestion service: parse files and persist their document trees."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from evidencelens.errors import IngestionError
from evidencelens.ingest.blocks import ParsedDocument
from evidencelens.ingest.markdown import parse_markdown
from evidencelens.ingest.pdf import parse_pdf
from evidencelens.ingest.text import parse_text
from evidencelens.ingest.tree import build_sections
from evidencelens.models.document import DocumentFormat, utc_now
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
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IngestionError(f"cannot read '{path}': {exc}") from exc
    if document_format is DocumentFormat.MARKDOWN:
        return parse_markdown(text)
    if document_format is DocumentFormat.TEXT:
        return parse_text(text)
    raise IngestionError(f"unsupported file type: {document_format}")  # pragma: no cover


class Ingestor:
    """Persists parsed documents and their section trees."""

    def __init__(self, database: Database, collection: str = "default") -> None:
        self._database = database
        self._collection = collection

    def ingest_path(self, path: Path) -> IngestResult:
        """Ingest one file. Re-ingesting unchanged content is a no-op."""
        source = path.expanduser().resolve()
        if not source.is_file():
            raise IngestionError(f"file not found: {path}")

        parsed = parse_file(source)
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
                "SELECT id FROM documents WHERE collection_id = ? AND content_hash = ?",
                (collection_id, digest),
            ).fetchone()
            if existing is not None:
                document_id = str(existing["id"])
                count = conn.execute(
                    "SELECT COUNT(*) AS n FROM sections WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
                return IngestResult(
                    document_id=document_id,
                    source=source,
                    title=title,
                    format=document_format,
                    sections=int(count["n"]) if count is not None else 0,
                    skipped=True,
                )

            # A changed source replaces its previous version (cascades to
            # sections and, later, units/embeddings).
            conn.execute(
                "DELETE FROM documents WHERE collection_id = ? AND source_uri = ?",
                (collection_id, source_uri),
            )

            sections = build_sections(parsed, document_id=document_id, document_title=title)
            metadata = {**parsed.metadata, "title": title}
            conn.execute(
                "INSERT INTO documents"
                " (id, collection_id, source_uri, format, title, content_hash,"
                "  size_bytes, metadata_json, ingested_at, content)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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

        return IngestResult(
            document_id=document_id,
            source=source,
            title=title,
            format=document_format,
            sections=len(sections),
            skipped=False,
        )
