"""LLM provider adapters for crossfire.

Concrete providers import their SDK lazily, so importing this package never
requires any provider to be installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from .base import LLM, Provider, normalize

__all__ = [
    "LLM",
    "Provider",
    "normalize",
    "OpenAIProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "get_provider",
]

if TYPE_CHECKING:  # pragma: no cover
    from .anthropic import AnthropicProvider
    from .gemini import GeminiProvider
    from .openai import OpenAIProvider


def __getattr__(name: str):  # lazy re-export so SDKs stay optional
    if name == "OpenAIProvider":
        from .openai import OpenAIProvider

        return OpenAIProvider
    if name == "AnthropicProvider":
        from .anthropic import AnthropicProvider

        return AnthropicProvider
    if name == "GeminiProvider":
        from .gemini import GeminiProvider

        return GeminiProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_provider(name: str, model: Optional[str] = None, **kwargs) -> Provider:
    """Build a provider by short name: ``openai``, ``anthropic`` or ``gemini``."""
    name = name.lower().strip()
    if model:
        kwargs["model"] = model
    if name in {"openai", "oai"}:
        from .openai import OpenAIProvider

        return OpenAIProvider(**kwargs)
    if name in {"anthropic", "claude"}:
        from .anthropic import AnthropicProvider

        return AnthropicProvider(**kwargs)
    if name in {"gemini", "google"}:
        from .gemini import GeminiProvider

        return GeminiProvider(**kwargs)
    raise ValueError(
        f"Unknown provider {name!r}. Choose from: openai, anthropic, gemini."
    )
