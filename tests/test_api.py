import pytest
from fastapi.testclient import TestClient

from shl_recommender import api


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as client:
        yield client


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_health(client, monkeypatch):
    body = client.get("/health").json()
    assert body == {"status": "healthy", "assessments": 389, "gemini_model": None, "commit": None}
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-helium")
    monkeypatch.setenv("RENDER_GIT_COMMIT", "0123456789abcdef")
    response = client.get("/health")
    assert (response.json()["gemini_model"], response.json()["commit"]) == ("gemini-helium", "0123456")
    assert "secret-key" not in response.text


def test_recommend(client):
    body = client.post("/recommend", json={"query": "Java developers, done in 40 minutes", "top_k": 3}).json()
    assert body["source"] == "text"
    assert body["max_minutes"] == 40
    assert len(body["results"]) == 3
    assert any("Java" in item["name"] for item in body["results"])
    assert body["results"][0]["test_types"] == ["Knowledge & Skills"]


def test_time_limit_choices(client):
    query = "Java developers, done in 40 minutes"
    assert client.post("/recommend", json={"query": query, "max_minutes": 10}).json()["max_minutes"] == 10
    off = client.post("/recommend", json={"query": query, "detect_time_limit": False}).json()
    assert off["max_minutes"] is None


def test_long_text_is_not_read_for_a_time_limit(client):
    query = "Support agent who replies within 5 minutes. " + "Works with customers by phone. " * 30
    body = client.post("/recommend", json={"query": query}).json()
    assert body["max_minutes"] is None
    assert body["summary"] is None
    assert body["results"]


@pytest.mark.parametrize(
    "body", [{"query": "  "}, {}, {"query": "x", "top_k": 11}, {"query": "x", "max_minutes": 0}]
)
def test_bad_requests(client, body):
    assert client.post("/recommend", json=body).status_code == 422


def test_job_page(client, monkeypatch):
    monkeypatch.setattr(api, "read_job_page", lambda url: "Accounts payable clerk")
    body = client.post("/recommend", json={"query": "https://example.com/job"}).json()
    assert body["source"] == "job_page"
    assert "Accounts Payable" in body["results"][0]["name"]


def test_job_page_error_reaches_the_user(client):
    response = client.post("/recommend", json={"query": "http://127.0.0.1/"})
    assert response.status_code == 422
    assert response.json()["detail"] == "That link does not point to a public website."


def test_summary_is_used_for_the_search(client, monkeypatch):
    monkeypatch.setattr(api, "summarize", lambda text: "Selenium tester")
    body = client.post("/recommend", json={"query": "A long description. " * 60}).json()
    assert body["summary"] == "Selenium tester"
    assert "Selenium" in body["results"][0]["name"]
