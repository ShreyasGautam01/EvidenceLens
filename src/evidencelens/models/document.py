"""Core document-domain models.

The hierarchy mirrors the persisted schema:

``Collection -> Document -> Section tree -> Unit`` (retrievable leaf).

Every section and unit carries a character span into the normalized source
text, so citations can always be traced back to exact quotes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    """Timezone-aware current timestamp."""
    return datetime.now(UTC)


class BaseRecord(BaseModel):
    """Immutable, strictly validated record."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DocumentFormat(StrEnum):
    """Supported source formats.

    Only formats with a real parser are listed; adding a value means adding
    an implementation and tests, not just an enum member.
    """

    PDF = "pdf"
    MARKDOWN = "markdown"
    TEXT = "text"


class UnitKind(StrEnum):
    """What a retrieval unit contains."""

    TEXT = "text"
    TABLE = "table"
    CODE = "code"
    CAPTION = "caption"


class Collection(BaseRecord):
    """A named corpus of documents."""

    id: str
    name: str
    description: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class Document(BaseRecord):
    """A single ingested source document."""

    id: str
    collection_id: str
    source_uri: str
    format: DocumentFormat
    title: str | None = None
    content_hash: str
    size_bytes: int | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    content: str | None = Field(default=None, repr=False)
    ingested_at: datetime = Field(default_factory=utc_now)


class SpanRecord(BaseRecord):
    """Base for records anchored to a character span in the source text."""

    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_span(self) -> SpanRecord:
        if self.char_end < self.char_start:
            raise ValueError("char_end must be greater than or equal to char_start")
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


class Section(SpanRecord):
    """A node in a document's heading tree."""

    id: str
    document_id: str
    parent_id: str | None = None
    ordinal: int = Field(ge=0)
    level: int = Field(ge=0, description="0 is the document root; headings are 1..6")
    title: str | None = None
    path: str


class Unit(SpanRecord):
    """A retrievable leaf of the document tree."""

    id: str
    document_id: str
    section_id: str | None = None
    ordinal: int = Field(ge=0)
    kind: UnitKind = UnitKind.TEXT
    text: str
    breadcrumb: str = ""
    token_count: int | None = Field(default=None, ge=0)
    embedding_model: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class PersistedBlock(SpanRecord):
    """A parser block stored for structure-aware chunking."""

    id: str
    document_id: str
    section_id: str | None = None
    ordinal: int = Field(ge=0)
    kind: str
    text: str
