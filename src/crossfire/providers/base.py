"""Provider abstraction.

An LLM backend is anything that can turn a list of messages into a string.
``crossfire`` accepts three shapes, in order of convenience:

* a :class:`Provider` instance (``openai``, ``anthropic``, ``gemini`` …),
* a plain callable ``(list[Message]) -> str``,
* a plain callable ``(str) -> str`` (it receives the rendered prompt).

:func:`normalize` turns any of them into a uniform ``complete`` callable so the
debate engine never has to care which one it got.
"""

from __future__ import annotations

import inspect
from typing import Callable, List, Optional, Union

from ..types import Message


class Provider:
    """Base class for concrete LLM providers.

    Subclasses implement :meth:`complete`. Keeping this a real class (rather
    than only a Protocol) lets providers share retry/temperature plumbing later
    without breaking callers.
    """

    def complete(self, messages: List[Message], *, temperature: Optional[float] = None) -> str:
        raise NotImplementedError

    def __call__(self, messages: List[Message], *, temperature: Optional[float] = None) -> str:
        return self.complete(messages, temperature=temperature)


LLM = Union[Provider, Callable[..., str]]

CompleteFn = Callable[[List[Message], Optional[float]], str]


def _render(messages: List[Message]) -> str:
    """Flatten messages to a single prompt for string-only callables."""
    parts = []
    for m in messages:
        parts.append(f"{m.role.upper()}: {m.content}")
    parts.append("ASSISTANT:")
    return "\n\n".join(parts)


def normalize(llm: LLM) -> CompleteFn:
    """Return a uniform ``(messages, temperature) -> str`` function.

    A temperature of ``None`` is not forwarded: several current models reject
    the parameter outright, so it is only sent when the caller asks for it.

    Raises ``TypeError`` if ``llm`` is not a provider or a callable.
    """
    if isinstance(llm, Provider):
        def _run(messages: List[Message], temperature: Optional[float]) -> str:
            if temperature is None:
                return llm.complete(messages)
            return llm.complete(messages, temperature=temperature)
        return _run

    if callable(llm):
        try:
            params = inspect.signature(llm).parameters
        except (ValueError, TypeError):  # builtins / C callables
            params = {}
        accepts_temperature = "temperature" in params

        def _run(messages: List[Message], temperature: Optional[float]) -> str:
            # Decide whether the callable wants messages or a flat string by
            # peeking at its first parameter name; default to messages.
            first = next(iter(params), "")
            arg: Union[List[Message], str]
            if first in {"prompt", "text", "s", "string"}:
                arg = _render(messages)
            else:
                arg = messages
            if accepts_temperature and temperature is not None:
                return str(llm(arg, temperature=temperature))
            return str(llm(arg))

        return _run

    raise TypeError(
        "llm must be a crossfire Provider or a callable; got "
        f"{type(llm).__name__!r}"
    )
