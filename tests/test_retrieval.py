import json
from pathlib import Path

from app.keyword import KeywordIndex
from app.knowledge import Chunk, load_chunks
from app.retrieval import HybridRetriever, reciprocal_rank_fusion


def make(cid):
    return Chunk(id=cid, source="x.md", title="T", heading=cid, topics=(), text=cid)


A, B, C, D = (make(x) for x in "ABCD")


def test_chunk_in_both_lists_beats_chunk_in_one():
    fused = reciprocal_rank_fusion([[A, B, C], [B, D]])
    assert fused[0][0].id == "B"  # rank 2 and rank 1 beats A's single rank 1


def test_every_chunk_appears_once():
    fused = reciprocal_rank_fusion([[A, B], [B, C], [C, D]])
    assert sorted(c.id for c, _ in fused) == ["A", "B", "C", "D"]


def test_empty_lists_are_fine():
    assert reciprocal_rank_fusion([[], []]) == []
    assert [c.id for c, _ in reciprocal_rank_fusion([[A], []])] == ["A"]


class Stub:
    def __init__(self, chunks):
        self._chunks = chunks

    def search(self, query, k=5):
        return [(c, 1.0) for c in self._chunks][:k]


def test_hybrid_uses_both_methods_and_respects_k():
    hybrid = HybridRetriever(Stub([A, B]), Stub([C, B]))
    results = hybrid.search("q", k=2)
    assert len(results) == 2
    assert results[0][0].id == "B"


def test_hybrid_works_when_keyword_finds_nothing():
    hybrid = HybridRetriever(Stub([]), Stub([C, D]))
    assert [c.id for c, _ in hybrid.search("q")] == ["C", "D"]


def test_eval_cases_point_at_real_chunks():
    """If you edit the knowledge files, chunk ids can shift: this catches stale cases."""
    cases = json.loads((Path(__file__).parent.parent / "evals" / "retrieval_cases.json").read_text())
    valid = {c.id for c in load_chunks()}
    for case in cases:
        assert case["expect"], case
        assert set(case["expect"]) <= valid, case["question"]


def test_keyword_only_baseline_is_reasonable():
    cases = json.loads((Path(__file__).parent.parent / "evals" / "retrieval_cases.json").read_text())
    kw = KeywordIndex(load_chunks())
    hits = sum(
        bool({c.id for c, _ in kw.search(case["question"], 5)} & set(case["expect"]))
        for case in cases
    )
    assert hits >= 10
