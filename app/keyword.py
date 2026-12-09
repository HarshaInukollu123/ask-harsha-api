"""Keyword search with BM25.

BM25 ranks chunks by how many of the question's words they contain, weighting rare
words more than common ones and softening the effect of very long chunks. It
understands nothing about meaning, which is exactly why it complements embeddings:
it nails exact terms (names, tools, acronyms) that embeddings only approximate.
"""

import re

from rank_bm25 import BM25Okapi

from app.knowledge import Chunk

# Words that appear in almost every question and carry no signal for matching.
STOPWORDS = frozenset(
    "a an and are as at be by did do does for from has have he her his how i in is it "
    "its me my of on or s so than that the their them they this to was were what when "
    "where which who whom why will with you your harsha".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split into alphanumeric words, and drop stopwords."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def _index_text(chunk: Chunk) -> str:
    """What BM25 sees for a chunk: its context text plus its topic tags as keywords."""
    return f"{chunk.embed_text}\n{' '.join(chunk.topics)}"


class KeywordIndex:
    """BM25 index over chunks."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(_index_text(c)) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return up to k chunks that share words with the query, best first.

        Chunks with a score of zero or less share nothing useful and are dropped.
        """
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in ranked if scores[i] > 0]
