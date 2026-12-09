"""The web API the portfolio site calls.  Run:  uvicorn app.api:app --reload"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import get_settings
from app.ratelimit import RateLimiter


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    source: str
    heading: str


class ChatResponse(BaseModel):
    answer: str
    intent: str
    action: str | None = None
    sources: list[Source] = []


def build_default_graph():
    """Build the real agent (needs OPENAI_API_KEY). Kept out of module import for tests."""
    from app.embeddings import OpenAIEmbedder, SemanticIndex
    from app.graph import build_graph
    from app.keyword import KeywordIndex
    from app.knowledge import load_chunks
    from app.llm import OpenAILLM
    from app.retrieval import HybridRetriever

    settings = get_settings()
    chunks = load_chunks()
    retriever = HybridRetriever(
        KeywordIndex(chunks),
        SemanticIndex(chunks, OpenAIEmbedder(settings), cache_dir=settings.index_dir),
    )
    return build_graph(retriever, OpenAILLM(settings), settings.contact_email)


def create_app(graph=None) -> FastAPI:
    settings = get_settings()
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.graph = graph or build_default_graph()
        yield

    app = FastAPI(title="Ask Harsha API", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_methods=["POST", "GET"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request):
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question is empty.")
        if len(question) > settings.max_question_chars:
            raise HTTPException(status_code=413, detail="Question is too long.")

        visitor = request.client.host if request.client else "unknown"
        if not limiter.allow(visitor):
            raise HTTPException(status_code=429, detail="Too many questions. Please wait a minute.")

        result = await run_in_threadpool(request.app.state.graph.invoke, {"question": question})
        return ChatResponse(
            answer=result["answer"],
            intent=result["intent"],
            action=result.get("action"),
            sources=[Source(source=s["source"], heading=s["heading"]) for s in result.get("sources", [])],
        )

    return app


app = create_app()
