"""Core data types for a Crossfire debate.

Deliberately dependency-free: these are plain dataclasses so the core of
``crossfire`` can run anywhere without pulling in pydantic or an LLM SDK.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Message:
    """A single chat message handed to a provider."""

    role: str  # "system" | "user" | "assistant"
    content: str

    def as_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class Turn:
    """One agent's contribution in one round."""

    agent: str
    side: str
    round: int
    content: str

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        tag = f"{self.agent} ({self.side})" if self.side and self.side != "neutral" else self.agent
        return f"[Round {self.round}] {tag}:\n{self.content}"


@dataclass
class Verdict:
    """A judge's decision over a finished transcript."""

    winner: Optional[str]
    rationale: str
    scores: Dict[str, float] = field(default_factory=dict)
    #: True when swapping the speaker order changed the judge's decision.
    order_sensitive: bool = False

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        head = f"Winner: {self.winner}" if self.winner else "Winner: (tie / inconclusive)"
        if self.scores:
            head += "  |  " + ", ".join(f"{k}: {v:g}" for k, v in self.scores.items())
        return f"{head}\n{self.rationale}"


@dataclass
class DebateResult:
    """The full output of :meth:`crossfire.Debate.run`."""

    topic: str
    transcript: List[Turn] = field(default_factory=list)
    verdict: Optional[Verdict] = None

    def rounds(self) -> int:
        return max((t.round for t in self.transcript), default=0)

    def by_agent(self, name: str) -> List[Turn]:
        return [t for t in self.transcript if t.agent == name]

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        lines = [f"Topic: {self.topic}", ""]
        lines += [str(t) + "\n" for t in self.transcript]
        if self.verdict is not None:
            lines += ["--- Verdict ---", str(self.verdict)]
        return "\n".join(lines).rstrip() + "\n"
