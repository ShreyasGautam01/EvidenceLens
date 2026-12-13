"""Prompt construction for grounded answering."""

from __future__ import annotations

from collections.abc import Sequence

from evidencelens.generate.context import Evidence
from evidencelens.generate.llm import Message

SYSTEM_PROMPT = (
    "You are an evidence-grounded research assistant. Answer only from the "
    "provided evidence. Cite the evidence supporting each claim with its "
    "marker, for example [E1]. Never invent evidence markers or sources. If "
    "the evidence does not answer the question, say so plainly instead of "
    "guessing."
)


def format_evidence(evidence: Sequence[Evidence]) -> str:
    """Render evidence blocks with ids, locations and exact text."""
    lines: list[str] = []
    for item in evidence:
        location = item.breadcrumb
        if item.page_start is not None:
            if item.page_end is None or item.page_end == item.page_start:
                pages = f"p.{item.page_start}"
            else:
                pages = f"pp.{item.page_start}-{item.page_end}"
            location = f"{location}, {pages}" if location else pages
        lines.append(f"[{item.id}] ({location})")
        lines.append(item.text)
        lines.append("")
    return "\n".join(lines).rstrip()


def build_messages(question: str, evidence: Sequence[Evidence]) -> list[Message]:
    """System + user messages for one grounded answer."""
    user = (
        f"Question: {question}\n\n"
        f"Evidence:\n{format_evidence(evidence)}\n\n"
        "Answer the question using only the evidence above, citing claims as [E#]."
    )
    return [
        Message(role="system", content=SYSTEM_PROMPT),
        Message(role="user", content=user),
    ]
