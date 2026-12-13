"""Token accounting for context budgets.

A budget number is meaningless without the counter that produced it, so
the counter has a stable name that is recorded in traces. The default is a
model-agnostic character estimate; a model-specific tokenizer can be
plugged in behind the same port.
"""

from __future__ import annotations

from typing import Protocol


class TokenCounter(Protocol):
    """Anything that estimates the token cost of text."""

    @property
    def name(self) -> str: ...

    def count(self, text: str) -> int: ...


class ApproximateTokenCounter:
    """Character-based estimate (~4 characters per token)."""

    name = "approx-chars-4"

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, (len(text) + 3) // 4)
