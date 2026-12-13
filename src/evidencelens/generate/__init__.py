"""Answer generation: LLM port, evidence context, prompts and citations."""

from evidencelens.generate.aggregate import AggregativeResult, AggregativeSynthesizer, SourceSummary
from evidencelens.generate.cache import CachingLLM
from evidencelens.generate.citations import parse_citations, unknown_citations
from evidencelens.generate.context import Evidence, assemble_evidence
from evidencelens.generate.llm import LLM, Message, OpenAICompatibleLLM
from evidencelens.generate.profiles import GenerationProfile, get_profile
from evidencelens.generate.prompts import build_messages, format_evidence
from evidencelens.generate.tokens import ApproximateTokenCounter, TokenCounter

__all__ = [
    "LLM",
    "AggregativeResult",
    "AggregativeSynthesizer",
    "ApproximateTokenCounter",
    "CachingLLM",
    "Evidence",
    "GenerationProfile",
    "Message",
    "OpenAICompatibleLLM",
    "SourceSummary",
    "TokenCounter",
    "assemble_evidence",
    "build_messages",
    "format_evidence",
    "get_profile",
    "parse_citations",
    "unknown_citations",
]
