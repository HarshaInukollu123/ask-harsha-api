"""Compare keyword and semantic search:  python -m scripts.compare_search "your question" """

import sys

from app.config import get_settings
from app.embeddings import OpenAIEmbedder, SemanticIndex
from app.keyword import KeywordIndex
from app.knowledge import load_chunks

query = " ".join(sys.argv[1:]) or "Where did Harsha study?"
settings = get_settings()
chunks = load_chunks()
keyword = KeywordIndex(chunks)
semantic = SemanticIndex(chunks, OpenAIEmbedder(settings), cache_dir=settings.index_dir)

print(f"\nQuestion: {query}")
for label, index in (("KEYWORD (BM25)", keyword), ("SEMANTIC (embeddings)", semantic)):
    print(f"\n{label}")
    results = index.search(query, k=5)
    for chunk, score in results or []:
        print(f"  {score:6.3f}  {chunk.id:<22} {chunk.heading}")
    if not results:
        print("  (no matches)")
