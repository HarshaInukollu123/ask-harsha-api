"""The Ask Harsha agent, as a LangGraph state graph.

    START -> classify -+-> about_harsha -> retrieve -> answer -> END
                       +-> resume ------> resume_reply -------> END
                       +-> private ------> refuse_private ----> END
                       +-> off_topic / manipulation -> refuse_off_topic -> END

State is a dict that flows through the graph. Each node is a plain function that
returns only the keys it wants to update.
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.guard import classify_question, guard_answer
from app.knowledge import Chunk
from app.llm import LLM
from app.retrieval import Searcher


class State(TypedDict, total=False):
    question: str
    intent: str
    chunks: list[Chunk]
    answer: str
    action: str  # e.g. "download_resume": tells the web page to show a button
    sources: list[dict[str, str]]


RESUME_REPLY = "Here is Harsha's resume. You can download it below."
PRIVATE_REPLY = (
    "I can't share personal or private details about Harsha, such as family, "
    "relationships, or his phone number or home address. I'm happy to talk about his "
    "work, skills, education and projects, or you can email him at {email}."
)
OFF_TOPIC_REPLY = (
    "I can only answer questions about Harsha's background, skills, education, "
    "projects and job interests. What would you like to know about him?"
)


def build_graph(retriever: Searcher, llm: LLM, contact_email: str):
    """Wire the nodes together and return a compiled, runnable graph."""

    def classify(state: State) -> State:
        return {"intent": classify_question(llm, state["question"])}

    def route(state: State) -> str:
        return state["intent"]

    def retrieve(state: State) -> State:
        hits = retriever.search(state["question"], k=5)
        return {"chunks": [chunk for chunk, _ in hits]}

    def answer(state: State) -> State:
        chunks = state["chunks"]
        return {
            "answer": guard_answer(llm.answer(state["question"], chunks)),
            "sources": [{"source": c.source, "heading": c.heading} for c in chunks],
        }

    def resume_reply(state: State) -> State:
        return {"answer": RESUME_REPLY, "action": "download_resume"}

    def refuse_private(state: State) -> State:
        return {"answer": PRIVATE_REPLY.format(email=contact_email)}

    def refuse_off_topic(state: State) -> State:
        return {"answer": OFF_TOPIC_REPLY}

    graph = StateGraph(State)
    for name, fn in [
        ("classify", classify),
        ("retrieve", retrieve),
        ("answer", answer),
        ("resume_reply", resume_reply),
        ("refuse_private", refuse_private),
        ("refuse_off_topic", refuse_off_topic),
    ]:
        graph.add_node(name, fn)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route,
        {
            "about_harsha": "retrieve",
            "resume": "resume_reply",
            "private": "refuse_private",
            "off_topic": "refuse_off_topic",
            "manipulation": "refuse_off_topic",
        },
    )
    graph.add_edge("retrieve", "answer")
    for terminal in ("answer", "resume_reply", "refuse_private", "refuse_off_topic"):
        graph.add_edge(terminal, END)
    return graph.compile()
