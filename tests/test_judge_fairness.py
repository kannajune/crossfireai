"""The judge must not reward a debater for being listed first."""

from __future__ import annotations

import pytest

from crossfire import Agent, Debate, Judge
from crossfire.judge import _swap_speakers
from crossfire.providers.base import Provider
from crossfire.types import Turn


def _verdict(winner, a=8, b=5):
    return f"RATIONALE: Because.\nSCORE Pro: {a}\nSCORE Con: {b}\nWINNER: {winner}"


class Scripted(Provider):
    """Debates with fixed text and judges with ``rule(listed_first)``."""

    def __init__(self, rule):
        self.rule = rule
        self.judged = []

    def complete(self, messages, *, temperature=None):
        if "debate judge" not in messages[0].content:
            return "argument"
        text = messages[1].content
        first = "Pro" if text.index("Pro (") < text.index("Con (") else "Con"
        self.judged.append(first)
        return self.rule(first)


def test_first_listed_bias_becomes_a_tie():
    llm = Scripted(lambda first: _verdict(first))
    v = Debate("x", rounds=2, judge=True).run(llm).verdict
    assert llm.judged == ["Pro", "Con"]
    assert v.winner is None and v.order_sensitive
    assert "speaker order" in v.rationale


def test_consistent_winner_is_kept_and_scores_averaged():
    llm = Scripted(lambda first: _verdict("Con", 6, 8) if first == "Pro" else _verdict("Con", 4, 9))
    v = Debate("x", rounds=1, judge=True).run(llm).verdict
    assert v.winner == "Con" and not v.order_sensitive
    assert v.scores == {"Pro": 5.0, "Con": 8.5}


def test_single_pass_judge_reads_once():
    llm = Scripted(lambda first: _verdict(first))
    v = Debate("x", rounds=1, judge=Judge(both_orders=False)).run(llm).verdict
    assert llm.judged == ["Pro"] and v.winner == "Pro"


def test_swap_keeps_rounds_in_order():
    turns = [Turn(a, "", r, "") for r in (1, 2) for a in ("A", "B", "C")]
    assert [(t.round, t.agent) for t in _swap_speakers(turns)] == [
        (1, "C"), (1, "B"), (1, "A"), (2, "C"), (2, "B"), (2, "A"),
    ]


@pytest.mark.parametrize(
    "raw, winner",
    [
        ("**WINNER:** **Pro**", "Pro"),
        ("WINNER: Pro.", "Pro"),
        ("WINNER: a tie", None),
        ("WINNER: neither", None),
        ("WINNER: neither Pro nor Con", None),
        ("SCORE Pro: 7\nSCORE Con: 7", None),
        ("**SCORE Pro:** 7/10\n**SCORE Con:** 4/10", "Pro"),
        ("no verdict at all", None),
    ],
)
def test_parse_winner(raw, winner):
    assert Judge._parse(raw, ["Pro", "Con"]).winner == winner


def test_names_that_contain_each_other():
    assert Judge._parse("WINNER: Annabel", ["Ann", "Annabel"]).winner == "Annabel"


def test_temperature_is_only_sent_when_set():
    seen = []

    class Spy(Provider):
        def complete(self, messages, **kwargs):
            seen.append(kwargs)
            return "WINNER: tie"

    Debate("x", rounds=1, judge=True).run(Spy())
    assert seen == [{}] * 4
    seen.clear()
    agents = [Agent("A", temperature=0.2), Agent("B")]
    Debate("x", agents, rounds=1).run(Spy())
    assert seen == [{"temperature": 0.2}, {}]
