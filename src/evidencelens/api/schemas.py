"""Request and response models for the local HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    database: bool
    disk_free_mb: int | None = None


class DocumentSummary(BaseModel):
    id: str
    title: str | None
    format: str
    source_uri: str
    section_count: int
    ingested_at: str


class SectionSummary(BaseModel):
    id: str
    parent_id: str | None
    level: int
    title: str | None
    path: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None


class DocumentDetail(BaseModel):
    id: str
    title: str | None
    format: str
    source_uri: str
    ingested_at: str
    content_length: int
    sections: list[SectionSummary]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: Literal["lexical", "dense"] = "lexical"
    limit: int = Field(default=5, ge=1, le=50)
    collection: str | None = None


class SearchHitModel(BaseModel):
    unit_id: str
    document_id: str
    text: str
    breadcrumb: str
    score: float
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=20)
    planner: Literal["heuristic", "llm"] = "heuristic"
    verification: Literal["off", "basic", "strict"] = "basic"
    collection: str | None = None
    conversation_id: str | None = None


class EvidenceModel(BaseModel):
    id: str
    unit_id: str
    text: str
    breadcrumb: str
    page_start: int | None
    page_end: int | None
    score: float


class AskResponse(BaseModel):
    answer: str
    trace_id: str
    status: str
    citations: list[str]
    evidence: list[EvidenceModel]
    support_ratio: float | None = None
    support_tier: str | None = None
    conversation_id: str | None = None


class ConversationResponse(BaseModel):
    id: str


class TraceSummaryModel(BaseModel):
    id: str
    question: str
    status: str
    created_at: str
    duration_ms: int | None
