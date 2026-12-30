"""crossfire — structured multi-agent LLM debate.

Two or more agents argue a proposition across rounds; an optional judge scores
the exchange and returns a verdict. Provider-agnostic and dependency-free at
the core.

Example
-------
>>> from crossfire import Debate, Agent
>>> from crossfire.providers import get_provider
>>> llm = get_provider("gemini")                      # doctest: +SKIP
>>> result = Debate("Is RAG dead?", rounds=2, judge=True).run(llm)  # doctest: +SKIP
>>> print(result.verdict.winner)                      # doctest: +SKIP
"""

from __future__ import annotations

from .__about__ import __version__
from .agents import Agent
from .debate import Debate
from .judge import Judge
from .types import DebateResult, Message, Turn, Verdict

__all__ = [
    "Debate",
    "Agent",
    "Judge",
    "DebateResult",
    "Turn",
    "Verdict",
    "Message",
    "__version__",
]
