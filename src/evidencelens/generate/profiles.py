"""Provider capability profiles.

Different chat-completion providers accept different request shapes. Some
have fixed sampling parameters, some support a reasoning-effort control,
some have different output budgets. A profile captures those capabilities
so the adapter can build a valid payload instead of forcing one provider's
conventions onto every other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from evidencelens.errors import ConfigError

ReasoningEffort = Literal["low", "medium", "high", "max"]


@dataclass(frozen=True)
class GenerationProfile:
    """Declared capabilities of one provider/model family."""

    name: str
    temperature: float | None = 0.0
    top_p: float | None = None
    reasoning_effort: ReasoningEffort | None = None
    max_output_tokens: int = 1024
    json_mode: bool = False


PROFILES: dict[str, GenerationProfile] = {
    "openai": GenerationProfile(name="openai"),
    "ollama": GenerationProfile(name="ollama"),
    # Savant's sampling temperature is fixed by the API; omit it rather than
    # sending an invalid value. Reasoning effort is explicit and budgeted.
    "subq-savant": GenerationProfile(
        name="subq-savant",
        temperature=None,
        reasoning_effort="low",
        max_output_tokens=2048,
    ),
}


def get_profile(name: str) -> GenerationProfile:
    """Look up a profile by name, raising a clear configuration error."""
    try:
        return PROFILES[name]
    except KeyError:
        available = ", ".join(sorted(PROFILES))
        raise ConfigError(f"unknown LLM profile {name!r}; available: {available}") from None
