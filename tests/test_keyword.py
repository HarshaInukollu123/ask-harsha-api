from app.keyword import KeywordIndex, tokenize
from app.knowledge import Chunk, load_chunks


def make(heading, text, topics=()):
    return Chunk(id=heading, source="x.md", title="T", heading=heading, topics=topics, text=text)


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("Where did Harsha use Jenkins?") == ["use", "jenkins"]


def test_exact_term_finds_its_chunk():
    chunks = [
        make("Skills", "Python FastAPI Jenkins Redis"),
        make("Location", "Plainsboro New Jersey"),
        make("Education", "Master of Science"),
        make("Contact", "Reach out by email"),
    ]
    results = KeywordIndex(chunks).search("jenkins", k=3)
    assert results[0][0].heading == "Skills"


def test_topic_tags_are_searchable():
    chunks = [
        make("Degree", "Master of Science", topics=("education", "university")),
        make("Skills", "Python FastAPI"),
        make("Location", "Plainsboro"),
        make("Contact", "email"),
    ]
    assert KeywordIndex(chunks).search("university")[0][0].heading == "Degree"


def test_no_overlap_returns_nothing():
    assert KeywordIndex(load_chunks()).search("zzzxqv") == []
    assert KeywordIndex(load_chunks()).search("the and of") == []


def test_real_knowledge_finds_tools():
    top = KeywordIndex(load_chunks()).search("Which companies used Jenkins?", k=3)
    assert top and any("Jenkins" in c.text for c, _ in top)
