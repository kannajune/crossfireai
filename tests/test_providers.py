"""Provider-normalization tests (no network, no SDKs)."""

from __future__ import annotations

import sys

import pytest

from crossfire.providers import get_provider
from crossfire.providers.base import normalize
from crossfire.types import Message


def test_normalize_accepts_message_callable():
    def llm(messages):
        return f"{len(messages)} messages"

    run = normalize(llm)
    out = run([Message("system", "a"), Message("user", "b")], 0.5)
    assert out == "2 messages"


def test_normalize_accepts_string_callable():
    def llm(prompt):  # first param named 'prompt' -> gets flattened string
        return prompt

    run = normalize(llm)
    out = run([Message("user", "hello")], 0.0)
    assert "USER: hello" in out
    assert out.endswith("ASSISTANT:")


def test_normalize_passes_temperature_when_accepted():
    seen = {}

    def llm(messages, temperature=0.0):
        seen["t"] = temperature
        return "ok"

    normalize(llm)([Message("user", "x")], 0.9)
    assert seen["t"] == 0.9


def test_normalize_rejects_non_callable():
    with pytest.raises(TypeError):
        normalize(42)  # type: ignore[arg-type]


def test_get_provider_unknown_name():
    with pytest.raises(ValueError):
        get_provider("not-a-provider")


@pytest.mark.parametrize("name, module", [
    ("openai", "openai"), ("anthropic", "anthropic"), ("gemini", "google"),
])
def test_get_provider_missing_sdk_raises_importerror(monkeypatch, name, module):
    monkeypatch.setitem(sys.modules, module, None)  # simulate "not installed"
    with pytest.raises(ImportError, match="crossfireai"):
        get_provider(name)
