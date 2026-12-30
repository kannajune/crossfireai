"""Anthropic (Claude) provider."""

from __future__ import annotations

import os
from typing import List, Optional

from ..types import Message
from .base import Provider


class AnthropicProvider(Provider):
    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        *,
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
        **client_kwargs,
    ) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "The 'anthropic' package is required for AnthropicProvider. "
                "Install it with: pip install 'crossfireai[anthropic]'"
            ) from exc

        self.model = model
        self.max_tokens = max_tokens
        self._client = Anthropic(
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"), **client_kwargs
        )

    def complete(self, messages: List[Message], *, temperature: float = 0.7) -> str:
        # Anthropic takes the system prompt separately from the turn list.
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        convo = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in {"user", "assistant"}
        ]
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=temperature,
            system=system or None,
            messages=convo,
        )
        return "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        ).strip()
