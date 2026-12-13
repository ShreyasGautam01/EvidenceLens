"""Query trace models.

A trace records what the pipeline did for one question: the plan, each
stage's timing and payload, the evidence selected and the final answer.
Traces are what make the system experimentally inspectable.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from evidencelens.models.document import BaseRecord, utc_now


class TraceStatus(StrEnum):
    """Terminal or intermediate state of a query trace."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    ABSTAINED = "abstained"
    FAILED = "failed"


class StageRecord(BaseRecord):
    """One pipeline stage with timing and structured payload."""

    name: str
    duration_ms: float = Field(ge=0)
    data: dict[str, Any] = Field(default_factory=dict)


class QueryTrace(BaseRecord):
    """Everything that happened while answering one question."""

    id: str
    question: str
    status: TraceStatus = TraceStatus.RUNNING
    stages: list[StageRecord] = Field(default_factory=list)
    answer: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
