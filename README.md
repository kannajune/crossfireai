# crossfire 🔥

**Structured multi-agent LLM debate — agents argue, a judge decides.**

[![PyPI](https://img.shields.io/pypi/v/crossfireai.svg)](https://pypi.org/project/crossfireai/)
[![Python](https://img.shields.io/pypi/pyversions/crossfireai.svg)](https://pypi.org/project/crossfireai/)
[![CI](https://github.com/kannajune/crossfireai/actions/workflows/ci.yml/badge.svg)](https://github.com/kannajune/crossfireai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A single LLM call is confident even when it's wrong. **crossfire** puts two (or
more) agents on opposing sides of a question, runs them through several rounds
of rebuttal, and — optionally — has a **judge** score the exchange and declare a
winner. Adversarial pressure surfaces the weak arguments a lone model glosses
over.

- 🧩 **Provider-agnostic** — OpenAI (and OpenAI-compatible endpoints), Anthropic, Google Gemini, or **any callable**.
- 🪶 **Zero required dependencies** — the core is pure stdlib; SDKs are optional extras.
- ⚖️ **Judge / LLM-as-judge** — structured verdicts with per-agent scores.
- 🛠️ **Library + CLI** — script it, or `crossfire "..."` from the terminal.
- 🧪 **Typed & tested** — `py.typed`, offline tests, CI across Python 3.9–3.13.

---

## Install

```bash
pip install crossfireai            # core only
pip install "crossfireai[gemini]"  # + Google Gemini
pip install "crossfireai[all]"     # OpenAI + Anthropic + Gemini
```

> The distribution is `crossfireai`; the import is `crossfire`.

## Quickstart

```python
from crossfire import Debate, Agent, Judge
from crossfire.providers import get_provider

llm = get_provider("gemini")   # reads GEMINI_API_KEY (or GOOGLE_API_KEY)

debate = Debate(
    topic="Should a 20-person startup adopt microservices?",
    agents=[Agent("Pro", side="for"), Agent("Con", side="against")],
    rounds=3,
    judge=True,
)

result = debate.run(llm)
print(result)                      # full transcript + verdict
print(result.verdict.winner)      # "Pro" / "Con" / None (tie)
print(result.verdict.scores)      # {"Pro": 8.0, "Con": 5.0}
```

### Custom personas

```python
agents = [
    Agent("Optimist", persona="Argue the upside; cite concrete wins."),
    Agent("Skeptic",  persona="Attack assumptions; demand evidence."),
    Agent("Pragmatist", persona="Weigh cost, risk and time-to-value."),
]
Debate("Is RAG dead?", agents, rounds=2, judge=Judge()).run(llm)
```

### Bring your own model (no SDK needed)

Any callable works. If its first parameter is named `prompt`/`text` it receives
a flat string; otherwise it receives a list of `Message` objects.

```python
def my_llm(prompt: str) -> str:
    return call_whatever_you_want(prompt)

Debate("Tabs or spaces?", rounds=1).run(my_llm)
```

## CLI

```bash
export GEMINI_API_KEY=...        # or OPENAI_API_KEY / ANTHROPIC_API_KEY
crossfire "Is serverless cheaper at scale?" --rounds 3 --judge --provider gemini
```

```
crossfire "<topic>" [--rounds N] [--judge]
          [--provider openai|anthropic|gemini] [--model ID]
          [--for NAME] [--against NAME] [--temperature T] [--no-stream]
```

Turns stream to stdout as they're generated; the verdict prints at the end.

## How it works

```
        ┌──────────── round 1 ───────────┐   ┌──── round N ────┐
topic → │  Pro ──argues──▶  Con ──rebuts │ … │  Pro ▶  Con     │ ─▶ Judge ─▶ Verdict
        └────────────────────────────────┘   └─────────────────┘
```

Each agent sees the full transcript so far and is prompted to rebut the latest
opposing points. After the final round, the judge reads the whole transcript
and returns a structured `Verdict(winner, rationale, scores)`.

## Why debate?

Multi-agent debate and "LLM-as-judge" consistently expose reasoning errors that
a single pass hides — useful for **decision support, red-teaming a plan,
evaluating options, and generating balanced pros/cons** instead of a one-sided
answer.

## Roadmap

- [ ] Consensus mode (agents converge instead of competing)
- [ ] Token / cost accounting on `DebateResult`
- [ ] Async `arun()` and parallel multi-topic batches
- [ ] MCP server wrapper (`crossfire` as a tool for any agent)

## License

MIT © Kannan Dharmalingam
