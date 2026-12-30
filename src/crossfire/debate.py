"""The debate engine."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Union

from .agents import Agent
from .judge import Judge
from .providers.base import LLM, normalize
from .types import DebateResult, Turn

# Called after every turn: (turn) -> None. Handy for streaming to a UI/CLI.
TurnHook = Callable[[Turn], None]


class Debate:
    """Run a structured, multi-round debate between agents.

    Parameters
    ----------
    topic:
        The proposition under debate.
    agents:
        Two or more :class:`~crossfire.agents.Agent` instances. If omitted, a
        default For/Against pair is created.
    rounds:
        How many times each agent speaks.
    judge:
        ``True`` for a default judge, a :class:`~crossfire.judge.Judge` for a
        custom one, or ``False`` for no verdict.
    """

    def __init__(
        self,
        topic: str,
        agents: Optional[Sequence[Agent]] = None,
        *,
        rounds: int = 2,
        judge: Union[bool, Judge] = False,
    ) -> None:
        if not topic or not topic.strip():
            raise ValueError("topic must be a non-empty string")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        self.topic = topic.strip()
        self.agents: List[Agent] = list(agents) if agents else [
            Agent("Pro", side="for"),
            Agent("Con", side="against"),
        ]
        if len(self.agents) < 2:
            raise ValueError("a debate needs at least 2 agents")
        self.rounds = rounds
        if judge is True:
            self.judge: Optional[Judge] = Judge()
        elif isinstance(judge, Judge):
            self.judge = judge
        else:
            self.judge = None

    def run(self, llm: LLM, *, on_turn: Optional[TurnHook] = None) -> DebateResult:
        """Execute the debate against ``llm`` and return a :class:`DebateResult`."""
        complete = normalize(llm)
        result = DebateResult(topic=self.topic)

        for rnd in range(1, self.rounds + 1):
            for agent in self.agents:
                messages = agent.build_messages(self.topic, result.transcript)
                content = complete(messages, agent.temperature).strip()
                turn = Turn(agent=agent.name, side=agent.side, round=rnd, content=content)
                result.transcript.append(turn)
                if on_turn is not None:
                    on_turn(turn)

        if self.judge is not None:
            result.verdict = self.judge.evaluate(self.topic, result.transcript, llm)
        return result
