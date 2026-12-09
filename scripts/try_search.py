"""Try semantic search from the command line:  python -m scripts.try_search "your question" """

import sys

from app.config import get_settings
from app.embeddings import OpenAIEmbedder, SemanticIndex
from app.knowledge import load_chunks

query = " ".join(sys.argv[1:]) or "Where did Harsha study?"
settings = get_settings()
index = SemanticIndex(load_chunks(), OpenAIEmbedder(settings), cache_dir=settings.index_dir)
print(f"\nQuestion: {query}\n")
for chunk, score in index.search(query, k=5):
    print(f"{score:.3f}  {chunk.id:<22} {chunk.heading}")
