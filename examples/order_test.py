"""Does an AI judge pick whoever is listed first?

For each topic, two AIs debate once. The same judge then reads that same debate
twice: first with Pro listed first, then with Con listed first. Nothing else changes.

    pip install "crossfireai[openai]"
    ollama pull gemma3:4b
    python order_test.py [model]
"""
import json, sys, time
from crossfire import Debate, Judge
from crossfire.providers import get_provider

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma3:4b"
TOPICS = [
    "Tea is better than coffee",
    "Cats are better pets than dogs",
    "Cricket is more exciting than football",
    "Working from home is better than working in an office",
    "Android phones are better than iPhones",
    "Tabs are better than spaces for indenting code",
    "New developers should learn Python before JavaScript",
    "Code written by AI should always be reviewed by a human",
    "Small teams should write unit tests before writing code",
    "A 20-person startup should build its product as microservices instead of a monolith",
]
llm = get_provider("openai", model=MODEL, base_url="http://localhost:11434/v1", api_key="ollama")
judge = Judge(both_orders=False, temperature=0.0)
rows, start = [], time.time()
for topic in TOPICS:
    turns = Debate(topic, rounds=1).run(llm).transcript
    a = judge.evaluate(topic, turns, llm)
    b = judge.evaluate(topic, turns[::-1], llm)
    rows.append({"topic": topic, "transcript": [vars(t) for t in turns],
                 "pro_first": vars(a), "con_first": vars(b), "changed": a.winner != b.winner})
    print(f"{topic[:55]:55} Pro first: {a.winner}  Con first: {b.winner}  {'CHANGED' if a.winner != b.winner else 'same'}", flush=True)
changed = sum(r["changed"] for r in rows)
first = sum((r["pro_first"]["winner"] == "Pro") + (r["con_first"]["winner"] == "Con") for r in rows)
print(f"\n{MODEL}: winner changed in {changed} of {len(rows)} debates. The side listed first won {first} of {2*len(rows)} readings. ({time.time()-start:.0f} s)")
json.dump(rows, open(f"results-{MODEL.replace(':', '-')}.json", "w"), indent=1)
