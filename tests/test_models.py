"""Tests for the core domain models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evidencelens.models import (
    Document,
    DocumentFormat,
    QueryTrace,
    Section,
    TraceStatus,
    Unit,
)


def test_document_format_parses_from_string() -> None:
    document = Document(
        id="doc_1",
        collection_id="col_1",
        source_uri="file:///paper.pdf",
        format="pdf",
        content_hash="abc",
    )
    assert document.format is DocumentFormat.PDF


def test_unit_rejects_inverted_character_span() -> None:
    with pytest.raises(ValidationError):
        Unit(id="unit_1", document_id="doc_1", ordinal=0, text="x", char_start=10, char_end=5)


def test_section_rejects_inverted_page_span() -> None:
    with pytest.raises(ValidationError):
        Section(
            id="sec_1",
            document_id="doc_1",
            ordinal=0,
            level=1,
            path="Intro",
            char_start=0,
            char_end=10,
            page_start=3,
            page_end=2,
        )


def test_records_are_immutable() -> None:
    unit = Unit(id="unit_1", document_id="doc_1", ordinal=0, text="x", char_start=0, char_end=1)
    with pytest.raises(ValidationError):
        unit.text = "changed"


def test_trace_defaults() -> None:
    trace = QueryTrace(id="trace_1", question="What is grounded retrieval?")
    assert trace.status is TraceStatus.RUNNING
    assert trace.stages == []
    assert trace.answer is None
