"""Debaters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .types import Message, Turn

_SIDE_STANCE = {
    "for": "You argue FOR the proposition. Make the strongest honest case in favour.",
    "against": "You argue AGAINST the proposition. Make the strongest honest case opposed.",
    "pro": "You argue FOR the proposition. Make the strongest honest case in favour.",
    "con": "You argue AGAINST the proposition. Make the strongest honest case opposed.",
    "neutral": "You analyse the proposition even-handedly, surfacing the best points on all sides.",
}


@dataclass
class Agent:
    """A single debater.

    ``side`` can be ``"for"``/``"against"``/``"neutral"`` or any custom label;
    ``persona`` lets you override the stance text with a free-form brief.
    """

    name: str
    side: str = "neutral"
    persona: Optional[str] = None
    temperature: Optional[float] = None  # None = use the model's own default

    def system_prompt(self, topic: str) -> str:
        stance = self.persona or _SIDE_STANCE.get(
            self.side.lower(),
            f"You take the position: {self.side}.",
        )
        return (
            f"You are {self.name}, a sharp, concise debater in a structured debate.\n"
            f"Proposition: \"{topic}\"\n"
            f"{stance}\n"
            "Rules: stay on the proposition; respond directly to your opponent's "
            "latest points; use concrete reasoning and examples; no filler, no "
            "role-play narration. Keep each turn under ~120 words."
        )

    def build_messages(self, topic: str, transcript: List[Turn]) -> List[Message]:
        msgs: List[Message] = [Message("system", self.system_prompt(topic))]
        if not transcript:
            msgs.append(
                Message("user", "Open the debate with your first argument.")
            )
            return msgs
        history = "\n\n".join(
            f"{t.agent} ({t.side}): {t.content}" for t in transcript
        )
        msgs.append(
            Message(
                "user",
                "Debate so far:\n\n"
                f"{history}\n\n"
                "Now give your next argument, rebutting the latest opposing points.",
            )
        )
        return msgs
