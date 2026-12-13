"""Query planning: turn a question into one or more search queries.

Heuristic planning is the deterministic default. LLM planning is opt-in
because it costs a model call and must prove its value in evaluation.
"""

from __future__ import annotations

import json
from typing import Protocol

from evidencelens.generate.llm import LLM, Message
from evidencelens.reason.query import (
    QueryPlan,
    QueryType,
    classify_query,
    parse_comparison,
)

_PLANNER_PROMPT = (
    "You route research questions for a document retrieval system. "
    "Return JSON only, with this shape: "
    '{"type": "lookup|comparative|multi_hop|aggregative|follow_up", '
    '"sub_queries": ["..."]}. '
    "Split multi-hop and comparative questions into the smallest independent "
    "search queries (usually 2-4). Keep the original wording when one query "
    "suffices. Never invent topics that are not in the question."
)


class QueryPlanner(Protocol):
    """Anything that turns a question into a :class:`QueryPlan`."""

    def plan(self, question: str) -> QueryPlan: ...


class HeuristicPlanner:
    """Deterministic, dependency-free planning."""

    def plan(self, question: str) -> QueryPlan:
        query_type = classify_query(question)
        sub_queries: tuple[str, ...] = (question,)
        criteria: str | None = None
        if query_type is QueryType.COMPARATIVE:
            spec = parse_comparison(question)
            if spec is not None:
                criteria = spec.criteria
                queries = [question]
                for topic in (spec.left, spec.right):
                    topic_query = f"{topic} {spec.criteria}".strip() if spec.criteria else topic
                    if topic_query not in queries:
                        queries.append(topic_query)
                sub_queries = tuple(queries)
        return QueryPlan(
            type=query_type,
            sub_queries=sub_queries,
            rationale="heuristic",
            criteria=criteria,
        )


class LLMPlanner:
    """Ask the configured model for a structured plan, falling back to heuristics."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def plan(self, question: str) -> QueryPlan:
        fallback = HeuristicPlanner().plan(question)
        try:
            response = self._llm.complete(
                [Message("system", _PLANNER_PROMPT), Message("user", question)],
                max_tokens=300,
            )
        except Exception:  # a failed planner must never fail the query
            return fallback
        return parse_plan(question, response, fallback=fallback)


def parse_plan(question: str, response: str, *, fallback: QueryPlan) -> QueryPlan:
    """Parse a model-produced plan defensively."""
    start = response.find("{")
    end = response.rfind("}")
    if start == -1 or end <= start:
        return fallback
    try:
        payload = json.loads(response[start : end + 1])
    except json.JSONDecodeError:
        return fallback
    if not isinstance(payload, dict):
        return fallback

    raw_type = payload.get("type")
    try:
        query_type = QueryType(raw_type) if isinstance(raw_type, str) else QueryType.LOOKUP
    except ValueError:
        query_type = QueryType.LOOKUP

    raw_queries = payload.get("sub_queries")
    sub_queries: tuple[str, ...] = ()
    if isinstance(raw_queries, list):
        candidates = [
            item.strip() for item in raw_queries if isinstance(item, str) and item.strip()
        ]
        sub_queries = tuple(dict.fromkeys(candidates))
    if not sub_queries:
        sub_queries = (question,)

    return QueryPlan(type=query_type, sub_queries=sub_queries, rationale="llm")
