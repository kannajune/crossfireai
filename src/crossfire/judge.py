"""The judge: scores a finished transcript and picks a winner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .providers.base import LLM, normalize
from .types import Message, Turn, Verdict

_WINNER_RE = re.compile(r"WINNER:\s*(.+)", re.IGNORECASE)
_SCORE_RE = re.compile(r"SCORE\s+(.+?):\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


@dataclass
class Judge:
    name: str = "Judge"
    persona: Optional[str] = None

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
        names: List[str] = []
        for t in transcript:
            if t.agent not in names:
                names.append(t.agent)
        complete = normalize(llm)
        history = "\n\n".join(
            f"{t.agent} ({t.side}) [round {t.round}]: {t.content}" for t in transcript
        )
        messages = [
            Message("system", self.system_prompt(topic, names)),
            Message("user", f"Full transcript:\n\n{history}\n\nNow deliver your verdict."),
        ]
        raw = complete(messages, 0.0)
        return self._parse(raw, names)

    @staticmethod
    def _parse(raw: str, names: List[str]) -> Verdict:
        scores = {}
        for m in _SCORE_RE.finditer(raw):
            label = m.group(1).strip()
            try:
                scores[label] = float(m.group(2))
            except ValueError:
                continue

        winner: Optional[str] = None
        wm = _WINNER_RE.search(raw)
        if wm:
            claimed = wm.group(1).strip().strip(".").strip()
            if claimed.lower() in {"tie", "draw", "none", "inconclusive"}:
                winner = None
            else:
                # map to a known debater name if possible
                for n in names:
                    if n.lower() in claimed.lower():
                        winner = n
                        break
                else:
                    winner = claimed
        elif scores:
            winner = max(scores, key=scores.get)

        rationale = raw.strip()
        rm = re.search(r"RATIONALE:\s*(.+?)(?:\nSCORE|\nWINNER|$)", raw, re.IGNORECASE | re.DOTALL)
        if rm:
            rationale = rm.group(1).strip()
        return Verdict(winner=winner, rationale=rationale, scores=scores)
