from fastapi.testclient import TestClient

from app.api import create_app
from app.ratelimit import RateLimiter


class FakeGraph:
    def invoke(self, state):
        if "resume" in state["question"]:
            return {"intent": "resume", "answer": "Here you go.", "action": "download_resume"}
        return {
            "intent": "about_harsha",
            "answer": "He lives in Plainsboro.",
            "sources": [{"source": "07-contact.md", "heading": "Location"}],
        }


def client():
    return TestClient(create_app(FakeGraph()))


def test_health():
    with client() as c:
        assert c.get("/health").json() == {"status": "ok"}


def test_chat_returns_answer_and_sources():
    with client() as c:
        r = c.post("/chat", json={"question": "Where does he live?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "He lives in Plainsboro."
    assert body["sources"] == [{"source": "07-contact.md", "heading": "Location"}]
    assert body["action"] is None


def test_resume_returns_download_action():
    with client() as c:
        assert c.post("/chat", json={"question": "send resume"}).json()["action"] == "download_resume"


def test_empty_question_is_rejected():
    with client() as c:
        assert c.post("/chat", json={"question": ""}).status_code == 422
        assert c.post("/chat", json={"question": "   "}).status_code == 422


def test_too_long_question_is_rejected():
    with client() as c:
        assert c.post("/chat", json={"question": "a" * 501}).status_code == 413


def test_rate_limit_kicks_in():
    with client() as c:
        codes = [c.post("/chat", json={"question": "hi"}).status_code for _ in range(12)]
    assert codes[:10] == [200] * 10
    assert 429 in codes[10:]


def test_cors_allows_only_configured_origin():
    with client() as c:
        ok = c.options("/chat", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
        bad = c.options("/chat", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-origin" not in bad.headers


def test_limiter_window_resets():
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    assert limiter.allow("a") and limiter.allow("a") and not limiter.allow("a")
    assert limiter.allow("b")
    now[0] = 61
    assert limiter.allow("a")
