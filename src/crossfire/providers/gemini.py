"""Google Gemini provider (via the ``google-genai`` SDK)."""

from __future__ import annotations

import os
from typing import List, Optional

from ..types import Message
from .base import Provider

DEFAULT_MODEL = "gemini-3.6-flash"

_ROLE_MAP = {"assistant": "model", "user": "user"}


class GeminiProvider(Provider):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: Optional[str] = None,
    ) -> None:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "The 'google-genai' package is required for GeminiProvider. "
                "Install it with: pip install 'crossfireai[gemini]'"
            ) from exc

        self.model = model
        self._genai = genai
        self._client = genai.Client(
            api_key=api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        )

    def complete(self, messages: List[Message], *, temperature: Optional[float] = None) -> str:
        from google.genai import types as gtypes

        system = "\n\n".join(m.content for m in messages if m.role == "system")
        contents = [
            gtypes.Content(
                role=_ROLE_MAP.get(m.role, "user"),
                parts=[gtypes.Part.from_text(text=m.content)],
            )
            for m in messages
            if m.role in {"user", "assistant"}
        ]
        config = gtypes.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system or None,
        )
        resp = self._client.models.generate_content(
            model=self.model, contents=contents, config=config
        )
        return (resp.text or "").strip()
