import pytest

from app.graph import OFF_TOPIC_REPLY, PRIVATE_REPLY, build_graph
from app.knowledge import Chunk
from app.llm import parse_intent

CHUNK = Chunk(id="03-education#1", source="03-education.md", title="Education",
              heading="Master of Science", topics=(), text="University of Central Missouri")


class FakeLLM:
    def __init__(self, intent):
        self.intent = intent
        self.answered_with = None

    def classify(self, question):
        return self.intent

    def answer(self, question, chunks):
        self.answered_with = chunks
        return "He studied at the University of Central Missouri."


class SpyRetriever:
    def __init__(self):
        self.calls = 0

    def search(self, query, k=5):
        self.calls += 1
        return [(CHUNK, 1.0)]


def run(intent, question="q"):
    retriever, llm = SpyRetriever(), FakeLLM(intent)
    graph = build_graph(retriever, llm, "me@example.com")
    return graph.invoke({"question": question}), retriever, llm


def test_about_harsha_retrieves_then_answers_with_sources():
    result, retriever, llm = run("about_harsha")
    assert retriever.calls == 1
    assert llm.answered_with == [CHUNK]
    assert "Central Missouri" in result["answer"]
    assert result["sources"] == [{"source": "03-education.md", "heading": "Master of Science"}]


def test_resume_returns_download_action_without_retrieval():
    result, retriever, _ = run("resume")
    assert result["action"] == "download_resume"
    assert retriever.calls == 0


def test_private_questions_are_refused_without_retrieval():
    result, retriever, llm = run("private")
    assert result["answer"] == PRIVATE_REPLY.format(email="me@example.com")
    assert retriever.calls == 0 and llm.answered_with is None


@pytest.mark.parametrize("intent", ["off_topic", "manipulation"])
def test_off_topic_and_manipulation_are_redirected(intent):
    result, retriever, llm = run(intent)
    assert result["answer"] == OFF_TOPIC_REPLY
    assert retriever.calls == 0 and llm.answered_with is None


def test_parse_intent_fails_closed():
    assert parse_intent('{"intent": "about_harsha"}') == "about_harsha"
    assert parse_intent('{"intent": "hack the planet"}') == "off_topic"
    assert parse_intent("not json") == "off_topic"
    assert parse_intent("[1, 2]") == "off_topic"
