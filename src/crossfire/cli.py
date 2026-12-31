"""Command-line interface: ``crossfire "topic" --rounds 3 --judge``."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .__about__ import __version__
from .agents import Agent
from .debate import Debate
from .judge import Judge
from .types import Turn


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="crossfire",
        description="Run a structured multi-agent LLM debate.",
    )
    p.add_argument("topic", nargs="?", help="The proposition to debate.")
    p.add_argument("-r", "--rounds", type=int, default=2, help="Rounds per agent (default: 2).")
    p.add_argument("-j", "--judge", action="store_true", help="Add a judge and print a verdict.")
    p.add_argument(
        "-p", "--provider", default="openai",
        help="LLM provider: openai | anthropic | gemini (default: openai).",
    )
    p.add_argument("-m", "--model", default=None, help="Model id (provider default if omitted).")
    p.add_argument(
        "--for", dest="for_name", default="Pro", help="Name of the FOR debater.",
    )
    p.add_argument(
        "--against", dest="against_name", default="Con", help="Name of the AGAINST debater.",
    )
    p.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature (default: the model's own; some models reject it).",
    )
    p.add_argument(
        "--single-pass-judge", action="store_true",
        help="Judge once instead of in both speaker orders (cheaper, less fair).",
    )
    p.add_argument("--no-stream", action="store_true", help="Print only at the end.")
    p.add_argument("--version", action="version", version=f"crossfire {__version__}")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.topic:
        print("error: a debate topic is required.\n", file=sys.stderr)
        _build_parser().print_help(sys.stderr)
        return 2

    try:
        from .providers import get_provider

        llm = get_provider(args.provider, model=args.model)
    except Exception as exc:  # noqa: BLE001 - surface a clean CLI message
        print(f"error: could not initialise provider {args.provider!r}: {exc}", file=sys.stderr)
        return 1

    agents = [
        Agent(args.for_name, side="for", temperature=args.temperature),
        Agent(args.against_name, side="against", temperature=args.temperature),
    ]
    judge = Judge(both_orders=not args.single_pass_judge) if args.judge else False
    debate = Debate(args.topic, agents, rounds=args.rounds, judge=judge)

    def _echo(turn: Turn) -> None:
        print(str(turn) + "\n")

    on_turn = None if args.no_stream else _echo
    if on_turn is None:
        print(f"Debating: {args.topic}\n")

    try:
        result = debate.run(llm, on_turn=on_turn)
    except KeyboardInterrupt:  # pragma: no cover
        print("\n(interrupted)", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"error during debate: {exc}", file=sys.stderr)
        return 1

    if args.no_stream:
        for t in result.transcript:
            print(str(t) + "\n")

    if result.verdict is not None:
        print("--- Verdict ---")
        print(str(result.verdict))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
