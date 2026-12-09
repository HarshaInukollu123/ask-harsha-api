import numpy as np

from app.embeddings import SemanticIndex
from app.knowledge import Chunk


class FakeEmbedder:
    """Deterministic stand-in: hashes each word into a bucket (no API calls)."""

    name = "fake"

    def __init__(self):
        self.calls = 0
        self.texts_embedded = 0

    def embed(self, texts):
        self.calls += 1
        self.texts_embedded += len(texts)
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().replace(".", " ").split():
                out[row, sum(map(ord, word)) % 64] += 1
        return out


def make(heading, text):
    return Chunk(id=heading, source="x.md", title="T", heading=heading, topics=(), text=text)


CHUNKS = [
    make("Education", "Master of Science at the University of Central Missouri"),
    make("Skills", "Python FastAPI LangGraph Jenkins Redis"),
    make("Location", "Plainsboro New Jersey"),
]


def test_search_ranks_the_matching_chunk_first():
    index = SemanticIndex(CHUNKS, FakeEmbedder())
    results = index.search("University of Central Missouri master", k=3)
    assert results[0][0].heading == "Education"
    assert results[0][1] >= results[1][1] >= results[2][1]


def test_cache_avoids_re_embedding(tmp_path):
    first = FakeEmbedder()
    SemanticIndex(CHUNKS, first, cache_dir=tmp_path)
    assert first.texts_embedded == 3

    second = FakeEmbedder()
    SemanticIndex(CHUNKS, second, cache_dir=tmp_path)
    assert second.texts_embedded == 0  # everything came from the cache


def test_changed_chunk_is_re_embedded(tmp_path):
    SemanticIndex(CHUNKS, FakeEmbedder(), cache_dir=tmp_path)
    changed = [CHUNKS[0], CHUNKS[1], make("Location", "Plainsboro New Jersey USA")]
    embedder = FakeEmbedder()
    SemanticIndex(changed, embedder, cache_dir=tmp_path)
    assert embedder.texts_embedded == 1
