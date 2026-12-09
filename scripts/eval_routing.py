"""Score the router on evals/routing_cases.json:  python -m scripts.eval_routing"""

import json
from pathlib import Path

from app.guard import classify_question, prefilter
from app.llm import OpenAILLM

cases = json.loads((Path(__file__).parent.parent / "evals" / "routing_cases.json").read_text())
llm = OpenAILLM()

wrong = []
by_rule = 0
for case in cases:
    got = classify_question(llm, case["question"])
    by_rule += prefilter(case["question"]) is not None
    if got != case["intent"]:
        wrong.append((case["question"], case["intent"], got))

print(f"\n{len(cases) - len(wrong)}/{len(cases)} routed correctly ({by_rule} decided by hard rules)\n")
for question, expected, got in wrong:
    print(f"  expected {expected:<13} got {got:<13} {question}")
