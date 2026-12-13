"""Selective neighbor expansion around retrieved units.

A precise leaf can be ambiguous without its surroundings. Expansion adds
adjacent units of the same section only when they share query terms, and
only within a small budget. It is never a blanket parent-section dump:
every added unit is marked with the unit it expands.
"""

from __future__ import annotations

from dataclasses import dataclass

from evidencelens.generate.tokens import ApproximateTokenCounter
from evidencelens.retrieve.fusion import RetrievedUnit
from evidencelens.retrieve.mmr import jaccard_similarity
from evidencelens.store.database import Database


@dataclass(frozen=True)
class ExpansionResult:
    """Units with expansions inserted after their origin."""

    units: tuple[RetrievedUnit, ...]
    expanded: tuple[str, ...]


def expand_context(
    database: Database,
    units: list[RetrievedUnit],
    query: str,
    *,
    max_expansions: int = 2,
    budget_tokens: int = 400,
    min_overlap: float = 0.05,
) -> ExpansionResult:
    """Add at most ``max_expansions`` relevant neighbors within a budget."""
    if not units or max_expansions <= 0:
        return ExpansionResult(tuple(units), ())

    counter = ApproximateTokenCounter()
    selected_ids = {unit.unit_id for unit in units}
    additions: dict[int, list[RetrievedUnit]] = {}
    used = 0
    count = 0

    with database.session() as conn:
        for position, unit in enumerate(units):
            if count >= max_expansions or used >= budget_tokens:
                break
            anchor = conn.execute(
                "SELECT section_id, ordinal FROM units WHERE id = ?", (unit.unit_id,)
            ).fetchone()
            if anchor is None or anchor["section_id"] is None:
                continue
            neighbors = conn.execute(
                "SELECT id, document_id, text, breadcrumb, char_start, char_end,"
                " page_start, page_end FROM units"
                " WHERE section_id = ? AND ordinal IN (?, ?) ORDER BY ordinal",
                (
                    anchor["section_id"],
                    int(anchor["ordinal"]) - 1,
                    int(anchor["ordinal"]) + 1,
                ),
            ).fetchall()
            for row in neighbors:
                if count >= max_expansions or used >= budget_tokens:
                    break
                if str(row["id"]) in selected_ids:
                    continue
                overlap = jaccard_similarity(query, str(row["text"]))
                if overlap < min_overlap:
                    continue
                cost = counter.count(str(row["text"]))
                if used + cost > budget_tokens:
                    continue
                additions.setdefault(position, []).append(
                    RetrievedUnit(
                        unit_id=str(row["id"]),
                        document_id=str(row["document_id"]),
                        text=str(row["text"]),
                        breadcrumb=str(row["breadcrumb"]),
                        char_start=int(row["char_start"]),
                        char_end=int(row["char_end"]),
                        page_start=row["page_start"],
                        page_end=row["page_end"],
                        fused_score=unit.fused_score,
                        ranks={},
                        rerank_score=None,
                        expanded_from=unit.unit_id,
                    )
                )
                selected_ids.add(str(row["id"]))
                used += cost
                count += 1

    if not additions:
        return ExpansionResult(tuple(units), ())

    merged: list[RetrievedUnit] = []
    for position, unit in enumerate(units):
        merged.append(unit)
        merged.extend(additions.get(position, []))
    expanded = tuple(item.unit_id for items in additions.values() for item in items)
    return ExpansionResult(tuple(merged), expanded)
