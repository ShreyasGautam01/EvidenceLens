"""Language model provider abstraction and an OpenAI-compatible adapter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx
from pydantic import SecretStr

from evidencelens.errors import GenerationError
from evidencelens.generate.profiles import GenerationProfile, ReasoningEffort

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    """One chat message."""

    role: Role
    content: str


@dataclass(frozen=True)
class CompletionUsage:
    """Token usage reported by a provider, when available."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLM(Protocol):
    """Anything that can complete a chat-style prompt."""

    @property
    def model_name(self) -> str: ...

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str: ...


class OpenAICompatibleLLM:
    """Chat-completions adapter driven by a :class:`GenerationProfile`.

    Works with OpenAI, Ollama, vLLM, LM Studio, OpenRouter, SubQ and anything
    else exposing the same endpoint shape. Fields a provider does not accept
    are omitted, never sent as placeholders.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: SecretStr | None = None,
        *,
        profile: GenerationProfile | None = None,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._profile = profile if profile is not None else GenerationProfile(name="default")
        self._timeout = timeout
        self._client = client
        self.last_usage: CompletionUsage | None = None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def profile_name(self) -> str:
        return self._profile.name

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key.get_secret_value()}"
        return headers

    def build_payload(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> dict[str, object]:
        """Build a request payload that only contains supported fields."""
        effective_temperature = (
            temperature if temperature is not None else self._profile.temperature
        )
        effective_max_tokens = (
            max_tokens if max_tokens is not None else self._profile.max_output_tokens
        )
        effective_effort = (
            reasoning_effort if reasoning_effort is not None else self._profile.reasoning_effort
        )

        payload: dict[str, object] = {
            "model": self._model,
            "messages": [
                {"role": message.role, "content": message.content} for message in messages
            ],
            "max_tokens": effective_max_tokens,
        }
        if effective_temperature is not None:
            payload["temperature"] = effective_temperature
        if self._profile.top_p is not None:
            payload["top_p"] = self._profile.top_p
        if effective_effort is not None:
            payload["reasoning_effort"] = effective_effort
        if self._profile.json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str:
        payload = self.build_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        url = f"{self._base_url}/chat/completions"
        try:
            if self._client is not None:
                response = self._client.post(url, json=payload, headers=self._headers())
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(url, json=payload, headers=self._headers())
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise GenerationError(f"LLM request failed: {exc}") from exc

        self.last_usage = _parse_usage(data)
        content = _parse_content(data)
        if not content.strip():
            raise GenerationError("LLM returned an empty response")
        return content.strip()


def _parse_content(data: object) -> str:
    if not isinstance(data, dict):
        raise GenerationError("LLM returned a non-object response")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise GenerationError("LLM response contains no choices")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise GenerationError("LLM response contains no text content")
    return content


def _parse_usage(data: object) -> CompletionUsage | None:
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    return CompletionUsage(
        prompt_tokens=prompt if isinstance(prompt, int) else None,
        completion_tokens=completion if isinstance(completion, int) else None,
    )
