"""Tests that run fully offline using deterministic fake LLMs."""

from __future__ import annotations

from typing import List

import pytest

from crossfire import Agent, Debate, Judge, DebateResult
from crossfire.providers.base import Provider
from crossfire.types import Message


class ScriptedProvider(Provider):
    """Returns canned text; records every call for assertions."""

    def __init__(self, reply: str = "point."):
        self.reply = reply
        self.calls: List[List[Message]] = []

    def complete(self, messages, *, temperature: float = 0.7) -> str:
        self.calls.append(messages)
        return self.reply


def judge_provider():
    # A provider that always returns a well-formed verdict for "Pro".
    class _J(Provider):
        def complete(self, messages, *, temperature: float = 0.7) -> str:
            return (
                "RATIONALE: Pro gave concrete evidence; Con repeated itself.\n"
                "SCORE Pro: 8\n"
                "SCORE Con: 5\n"
                "WINNER: Pro"
            )

    return _J()


def test_transcript_has_rounds_times_agents_turns():
    d = Debate("Should we ship on Friday?", rounds=3)
    result = d.run(ScriptedProvider("ok"))
    assert isinstance(result, DebateResult)
    assert len(result.transcript) == 3 * 2  # 3 rounds, 2 default agents
    assert result.rounds() == 3
    assert {t.agent for t in result.transcript} == {"Pro", "Con"}


def test_default_agents_are_for_and_against():
    d = Debate("x")
    assert [a.side for a in d.agents] == ["for", "against"]


def test_on_turn_hook_is_called_per_turn():
    seen = []
    Debate("Topic here", rounds=2).run(ScriptedProvider(), on_turn=seen.append)
    assert len(seen) == 4
    assert seen[0].round == 1 and seen[-1].round == 2


def test_judge_true_produces_verdict():
    # Use a provider that answers debate turns and verdicts differently by
    # detecting the judge's instruction in the system prompt.
    class Mixed(Provider):
        def complete(self, messages, *, temperature: float = 0.7) -> str:
            sys = messages[0].content if messages else ""
            if "debate judge" in sys.lower() or "WINNER:" in sys:
                return "RATIONALE: Clear.\nSCORE Pro: 9\nSCORE Con: 4\nWINNER: Pro"
            return "my argument"

    result = Debate("Is X good?", rounds=1, judge=True).run(Mixed())
    assert result.verdict is not None
    assert result.verdict.winner == "Pro"
    assert result.verdict.scores == {"Pro": 9.0, "Con": 4.0}


def test_judge_parses_tie():
    v = Judge._parse("RATIONALE: even.\nWINNER: tie", ["Pro", "Con"])
    assert v.winner is None


def test_judge_falls_back_to_scores_when_no_winner_line():
    v = Judge._parse("SCORE Pro: 3\nSCORE Con: 7", ["Pro", "Con"])
    assert v.winner == "Con"


def test_custom_agents_and_personas():
    agents = [
        Agent("Optimist", persona="Argue the upside."),
        Agent("Skeptic", persona="Argue the risks."),
    ]
    d = Debate("New framework?", agents, rounds=1)
    result = d.run(ScriptedProvider("said"))
    assert [t.agent for t in result.transcript] == ["Optimist", "Skeptic"]


def test_empty_topic_rejected():
    with pytest.raises(ValueError):
        Debate("   ")


def test_single_agent_rejected():
    with pytest.raises(ValueError):
        Debate("x", [Agent("Solo")])


def test_bad_rounds_rejected():
    with pytest.raises(ValueError):
        Debate("x", rounds=0)
