"""Document ingestion: parsing, normalization, structure and persistence."""

from evidencelens.ingest.blocks import Block, BlockKind, ParsedDocument, RawBlock, assemble
from evidencelens.ingest.service import Ingestor, IngestResult, detect_format, parse_file
from evidencelens.ingest.tree import build_sections

__all__ = [
    "Block",
    "BlockKind",
    "IngestResult",
    "Ingestor",
    "ParsedDocument",
    "RawBlock",
    "assemble",
    "build_sections",
    "detect_format",
    "parse_file",
]
