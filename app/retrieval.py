"""Hybrid retrieval: merge keyword and semantic rankings with reciprocal rank fusion.

BM25 scores (0 to ~7) and cosine similarities (~0.4 to 0.6) live on different scales,
so adding them is meaningless. Reciprocal rank fusion (RRF) ignores the scores and
uses only each chunk's *rank* in each list: a chunk earns 1 / (k + rank) from every
list it appears in. Chunks that both methods rank well rise to the top.
"""

from typing import Protocol

from app.knowledge import Chunk


class Searcher(Protocol):
    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]: ...


def reciprocal_rank_fusion(
    rankings: list[list[Chunk]], k: int = 60
) -> list[tuple[Chunk, float]]:
    """Fuse several ranked lists of chunks into one, best first."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            by_id[chunk.id] = chunk
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [(by_id[cid], scores[cid]) for cid in ordered]


class HybridRetriever:
    """Runs keyword and semantic search, then fuses the two result lists."""

    def __init__(
        self, keyword: Searcher, semantic: Searcher, fetch: int = 20, rrf_k: int = 60
    ):
        self._keyword = keyword
        self._semantic = semantic
        self._fetch = fetch  # how many results to take from each method before fusing
        self._rrf_k = rrf_k

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        keyword_hits = [c for c, _ in self._keyword.search(query, self._fetch)]
        semantic_hits = [c for c, _ in self._semantic.search(query, self._fetch)]
        return reciprocal_rank_fusion([keyword_hits, semantic_hits], self._rrf_k)[:k]
