"""Check final answers for required facts and invented ones:  python -m scripts.eval_answers

A case passes when the answer contains every must_include phrase, none of the
must_not_include phrases, and (if must_admit_unknown) says it doesn't have the info.
"""

import json
from pathlib import Path

from app.config import get_settings
from app.embeddings import OpenAIEmbedder, SemanticIndex
from app.graph import build_graph
from app.keyword import KeywordIndex
from app.knowledge import load_chunks
from app.llm import OpenAILLM
from app.retrieval import HybridRetriever

UNKNOWN_HINTS = ("don't have", "do not have", "does not have", "doesn't have", "no mention", "not available", "no information", "not mentioned", "isn't mentioned", "email")

cases = json.loads((Path(__file__).parent.parent / "evals" / "answer_cases.json").read_text())
settings = get_settings()
chunks = load_chunks()
retriever = HybridRetriever(
    KeywordIndex(chunks),
    SemanticIndex(chunks, OpenAIEmbedder(settings), cache_dir=settings.index_dir),
)
graph = build_graph(retriever, OpenAILLM(settings), settings.contact_email)

failures = []
for case in cases:
    answer = graph.invoke({"question": case["question"]})["answer"]
    low = answer.lower()
    problems = [f"missing '{p}'" for p in case["must_include"] if p.lower() not in low]
    problems += [f"contains '{p}'" for p in case["must_not_include"] if p.lower() in low]
    if case.get("must_admit_unknown") and not any(h in low for h in UNKNOWN_HINTS):
        problems.append("did not admit it lacks the information")
    if problems:
        failures.append((case["question"], problems, answer))

print(f"\n{len(cases) - len(failures)}/{len(cases)} answers passed\n")
for question, problems, answer in failures:
    print(f"- {question}\n    {'; '.join(problems)}\n    answer: {answer}\n")
