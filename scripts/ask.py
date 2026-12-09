"""Ask the full agent from the command line:  python -m scripts.ask "your question" """

import sys

from app.config import get_settings
from app.embeddings import OpenAIEmbedder, SemanticIndex
from app.graph import build_graph
from app.keyword import KeywordIndex
from app.knowledge import load_chunks
from app.llm import OpenAILLM
from app.retrieval import HybridRetriever

question = " ".join(sys.argv[1:]) or "Where did Harsha study?"
settings = get_settings()
chunks = load_chunks()
retriever = HybridRetriever(
    KeywordIndex(chunks),
    SemanticIndex(chunks, OpenAIEmbedder(settings), cache_dir=settings.index_dir),
)
graph = build_graph(retriever, OpenAILLM(settings), settings.contact_email)

result = graph.invoke({"question": question})
print(f"\nQuestion: {question}")
print(f"Intent:   {result['intent']}")
print(f"\n{result['answer']}\n")
if result.get("action"):
    print(f"Action:   {result['action']}")
if result.get("sources"):
    print("Sources:  " + "; ".join(f"{s['source']} / {s['heading']}" for s in result["sources"]))
