"""The judge: scores a finished transcript and picks a winner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from .providers.base import LLM, CompleteFn, normalize
from .types import Message, Turn, Verdict

_WINNER_RE = re.compile(r"WINNER\W*:\s*(.+)", re.IGNORECASE)
_SCORE_RE = re.compile(r"SCORE\s+(.+?)\W*:\W*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


@dataclass
class Judge:
    """Scores a transcript.

    LLM judges can favour whoever is listed first. With ``both_orders`` (the
    default) the judge reads the debate twice, with the speakers swapped inside
    each round. If the two readings disagree, the verdict is a tie and
    ``Verdict.order_sensitive`` is ``True``. This costs one extra LLM call.
    """

    name: str = "Judge"
    persona: Optional[str] = None
    both_orders: bool = True
    temperature: Optional[float] = None

    def system_prompt(self, topic: str, names: List[str]) -> str:
        who = ", ".join(names)
        base = self.persona or (
            "You are an impartial debate judge. You reward correctness, direct "
            "rebuttal, and concrete evidence over rhetoric or confidence."
        )
        return (
            f"{base}\n"
            f"Proposition: \"{topic}\"\n"
            f"Debaters: {who}.\n"
            "Decide who argued better. Respond in exactly this format:\n"
            "RATIONALE: <2-4 sentences>\n"
            + "".join(f"SCORE {n}: <0-10>\n" for n in names)
            + "WINNER: <one debater name, or 'tie'>"
        )

    def evaluate(self, topic: str, transcript: List[Turn], llm: LLM) -> Verdict:
        complete = normalize(llm)
        first = self._read(topic, transcript, complete)
        if not self.both_orders:
            return first
        second = self._read(topic, _swap_speakers(transcript), complete)
        scores = {
            n: (first.scores[n] + second.scores[n]) / 2
            for n in first.scores
            if n in second.scores
        }
        if first.winner == second.winner:
            return Verdict(first.winner, first.rationale, scores)
        return Verdict(
            winner=None,
            rationale=(
                "The decision changed when the speaker order was swapped "
                f"({first.winner or 'tie'}, then {second.winner or 'tie'}), "
                "so it is reported as a tie."
            ),
            scores=scores,
            order_sensitive=True,
        )

    def _read(self, topic: str, transcript: List[Turn], complete: CompleteFn) -> Verdict:
        names = list(dict.fromkeys(t.agent for t in transcript))
        history = "\n\n".join(
            f"{t.agent} ({t.side}) [round {t.round}]: {t.content}" for t in transcript
        )
        messages = [
            Message("system", self.system_prompt(topic, names)),
            Message("user", f"Full transcript:\n\n{history}\n\nNow deliver your verdict."),
        ]
        return self._parse(complete(messages, self.temperature), names)

    @staticmethod
    def _parse(raw: str, names: List[str]) -> Verdict:
        scores: Dict[str, float] = {}
        for m in _SCORE_RE.finditer(raw):
            label = _match_name(m.group(1), names)
            if label:
                scores[label] = float(m.group(2))

        winner: Optional[str] = None
        wm = _WINNER_RE.search(raw)
        if wm:
            winner = _match_name(wm.group(1), names)  # "tie" and unknown names -> None
        elif scores:
            best = max(scores.values())
            leaders = [n for n, v in scores.items() if v == best]
            winner = leaders[0] if len(leaders) == 1 else None

        rm = re.search(
            r"RATIONALE\W*:\s*(.+?)(?:\n\W*SCORE|\n\W*WINNER|$)", raw, re.IGNORECASE | re.DOTALL
        )
        rationale = rm.group(1).strip() if rm else raw.strip()
        return Verdict(winner=winner, rationale=rationale, scores=scores)


def _match_name(text: str, names: List[str]) -> Optional[str]:
    """Find the one debater named in ``text``; None if there is no clear match."""
    cleaned = text.strip().strip("*_`\"'. ").lower()
    for n in names:
        if n.lower() == cleaned:
            return n
    hits = [n for n in names if re.search(rf"(?<!\w){re.escape(n.lower())}(?!\w)", cleaned)]
    return hits[0] if len(hits) == 1 else None


def _swap_speakers(transcript: List[Turn]) -> List[Turn]:
    """Reverse who speaks first inside each round, keeping the rounds in order."""
    rounds: Dict[int, List[Turn]] = {}
    for t in transcript:
        rounds.setdefault(t.round, []).append(t)
    return [t for r in sorted(rounds) for t in reversed(rounds[r])]
