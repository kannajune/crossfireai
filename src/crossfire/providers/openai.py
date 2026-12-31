"""OpenAI / OpenAI-compatible provider.

Works with the official OpenAI API and any OpenAI-compatible endpoint
(Together, Groq, Ollama, vLLM, OpenRouter, …) by passing ``base_url``.
"""

from __future__ import annotations

import os
from typing import List, Optional

from ..types import Message
from .base import Provider


DEFAULT_MODEL = "gpt-6-luna"


class OpenAIProvider(Provider):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **client_kwargs,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "The 'openai' package is required for OpenAIProvider. "
                "Install it with: pip install 'crossfireai[openai]'"
            ) from exc

        self.model = model
        self._client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL"),
            **client_kwargs,
        )

    def complete(self, messages: List[Message], *, temperature: Optional[float] = None) -> str:
        extra = {} if temperature is None else {"temperature": temperature}
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[m.as_dict() for m in messages],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()
