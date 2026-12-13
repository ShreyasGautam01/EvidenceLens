"""Tests for query classification and planning."""

from __future__ import annotations

from evidencelens.reason import (
    HeuristicPlanner,
    LLMPlanner,
    QueryType,
    classify_query,
    parse_comparison,
    parse_plan,
    split_comparison,
)
from tests.fakes import ScriptedLLM


def test_classifies_lookup() -> None:
    assert classify_query("What is hybrid retrieval?") is QueryType.LOOKUP


def test_classifies_comparative() -> None:
    assert classify_query("Compare dense and lexical retrieval") is QueryType.COMPARATIVE


def test_classifies_aggregative() -> None:
    assert classify_query("Summarize the main themes across all documents") is QueryType.AGGREGATIVE


def test_classifies_multi_hop() -> None:
    assert classify_query("Which method is used and then evaluated?") is QueryType.MULTI_HOP


def test_classifies_follow_up() -> None:
    assert classify_query("What did the previous answer say?") is QueryType.FOLLOW_UP


def test_split_comparison_variants() -> None:
    assert split_comparison("compare X and Y") == ("X", "Y")
    assert split_comparison("difference between X and Y") == ("X", "Y")
    assert split_comparison("X vs Y") == ("X", "Y")
    assert split_comparison("plain question") is None


def test_heuristic_planner_keeps_original_comparison() -> None:
    plan = HeuristicPlanner().plan("Compare dense retrieval and lexical retrieval")
    assert plan.type is QueryType.COMPARATIVE
    assert plan.sub_queries == (
        "Compare dense retrieval and lexical retrieval",
        "dense retrieval",
        "lexical retrieval",
    )
    assert plan.criteria is None
    assert plan.rationale == "heuristic"


def test_parse_comparison_extracts_shared_criteria() -> None:
    spec = parse_comparison("Compare Model A and Model B on unseen attacks")
    assert spec is not None
    assert spec.left == "Model A"
    assert spec.right == "Model B"
    assert spec.criteria == "unseen attacks"


def test_comparative_plan_embeds_criteria_in_topic_queries() -> None:
    plan = HeuristicPlanner().plan("Compare Model A and Model B on unseen attacks")
    assert plan.criteria == "unseen attacks"
    assert plan.sub_queries[0] == "Compare Model A and Model B on unseen attacks"
    assert "Model A unseen attacks" in plan.sub_queries
    assert "Model B unseen attacks" in plan.sub_queries


def test_heuristic_planner_keeps_single_query() -> None:
    plan = HeuristicPlanner().plan("What is reranking?")
    assert plan.sub_queries == ("What is reranking?",)


def test_llm_planner_parses_json() -> None:
    llm = ScriptedLLM(['{"type": "multi_hop", "sub_queries": ["first step", "second step"]}'])
    plan = LLMPlanner(llm).plan("do a then b")
    assert plan.type is QueryType.MULTI_HOP
    assert plan.sub_queries == ("first step", "second step")
    assert plan.rationale == "llm"


def test_llm_planner_falls_back_on_garbage() -> None:
    llm = ScriptedLLM(["not json at all"])
    plan = LLMPlanner(llm).plan("Compare A and B")
    assert plan.type is QueryType.COMPARATIVE
    assert plan.sub_queries == ("Compare A and B", "A", "B")


def test_parse_plan_deduplicates_and_validates_type() -> None:
    fallback = HeuristicPlanner().plan("q")
    plan = parse_plan("q", '{"type": "made-up", "sub_queries": ["x", "x", " "]}', fallback=fallback)
    assert plan.type is QueryType.LOOKUP
    assert plan.sub_queries == ("x",)


def test_parse_plan_without_queries_uses_question() -> None:
    fallback = HeuristicPlanner().plan("the question")
    plan = parse_plan("the question", '{"type": "lookup"}', fallback=fallback)
    assert plan.sub_queries == ("the question",)
