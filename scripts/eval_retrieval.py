"""Score retrieval against evals/retrieval_cases.json:  python -m scripts.eval_retrieval

A question is a "hit@k" if at least one acceptable chunk is in the top k results.
"""

import json
from pathlib import Path

from app.config import get_settings
from app.embeddings import OpenAIEmbedder, SemanticIndex
from app.keyword import KeywordIndex
from app.knowledge import load_chunks
from app.retrieval import HybridRetriever

cases = json.loads((Path(__file__).parent.parent / "evals" / "retrieval_cases.json").read_text())
settings = get_settings()
chunks = load_chunks()
keyword = KeywordIndex(chunks)
semantic = SemanticIndex(chunks, OpenAIEmbedder(settings), cache_dir=settings.index_dir)
hybrid = HybridRetriever(keyword, semantic)

print(f"\n{len(cases)} questions\n")
print(f"{'method':<10} {'hit@3':>6} {'hit@5':>6}")
misses: dict[str, list[str]] = {}
for name, index in (("keyword", keyword), ("semantic", semantic), ("hybrid", hybrid)):
    hits = {3: 0, 5: 0}
    for case in cases:
        ids = [c.id for c, _ in index.search(case["question"], k=5)]
        for k in hits:
            if set(ids[:k]) & set(case["expect"]):
                hits[k] += 1
        if not set(ids) & set(case["expect"]):
            misses.setdefault(name, []).append(case["question"])
    print(f"{name:<10} {hits[3]}/{len(cases):<4} {hits[5]}/{len(cases):<4}")

for name, questions in misses.items():
    print(f"\nMissed by {name} (top 5):")
    for q in questions:
        print(f"  - {q}")
