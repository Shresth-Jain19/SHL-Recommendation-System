import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from shl_recommender import job_posts
from shl_recommender.job_posts import JobPageError, extract_job_text, fetch, is_url, summarize

BODY = "We need a Java developer with experience and skills. You will work with business teams. " * 4


def test_is_url():
    assert is_url("https://example.com/job")
    assert not is_url("see https://example.com/job")
    assert not is_url("http job")


@pytest.mark.parametrize("wrap", [lambda p: p, lambda p: [p], lambda p: {"@graph": [{"@type": "Thing"}, p]}])
def test_reads_embedded_job_posting(wrap):
    posting = {"@type": "JobPosting", "title": "Java Developer", "description": f"&lt;p&gt;{BODY}&lt;/p&gt;"}
    page = (
        f'<html><script type="application/ld+json">{json.dumps(wrap(posting))}</script><p>Sign in</p></html>'
    )
    text = extract_job_text(page.encode())
    assert text.startswith("Java Developer. We need a Java developer")
    assert "<p>" not in text


def test_falls_back_to_page_text():
    broken = "<script type='application/ld+json'>{bad</script>"
    page = f"<html>{broken}<body><article><p>{BODY}</p></article></body></html>"
    assert "Java developer" in extract_job_text(page.encode())


@pytest.mark.parametrize("page", [b"", b"<html><body>Please sign in</body></html>"])
def test_unreadable_page_is_an_error(page):
    with pytest.raises(JobPageError):
        extract_job_text(page)


def test_a_general_careers_page_is_refused():
    text = "Work on problems that matter. We embrace diverse perspectives and backgrounds. " * 10
    with pytest.raises(JobPageError, match="does not look like a single job"):
        extract_job_text(f"<html><body><article><p>{text}</p></article></body></html>".encode())


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost:8000/",
        "http://10.0.0.5/",
        "http://169.254.169.254/latest/meta-data",
        "http://0.0.0.0/",
        "http://2130706433/",
        "http://user:pw@example.com/",
        "http://[::1]/",
    ],
)
def test_internal_addresses_are_refused(url):
    with pytest.raises(JobPageError):
        fetch(url)


@pytest.fixture
def site(monkeypatch):
    """A local web server, with the public address check switched off for the host job.test only."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.hosts.append(self.headers["Host"])
            status, headers, body = {
                "/job": (200, {}, BODY.encode()),
                "/move": (302, {"Location": "/job"}, b""),
                "/loop": (302, {"Location": "/loop"}, b""),
                "/inside": (302, {"Location": "http://127.0.0.1:1/"}, b""),
                "/big": (200, {}, b"x" * (job_posts.MAX_BYTES + 1)),
            }.get(self.path, (403, {}, b""))
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            with contextlib.suppress(OSError):
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.hosts = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    real = job_posts._public_address
    monkeypatch.setattr(
        job_posts,
        "_public_address",
        lambda host, port: "127.0.0.1" if host == "job.test" else real(host, port),
    )
    yield server, f"http://job.test:{server.server_port}"
    server.shutdown()


def test_fetch_follows_redirects_and_keeps_the_host_name(site):
    server, base = site
    assert fetch(base + "/move") == BODY.encode()
    assert server.hosts == [f"job.test:{server.server_port}"] * 2


@pytest.mark.parametrize("path", ["/loop", "/inside", "/big", "/forbidden"])
def test_fetch_failures_are_explained(site, path):
    with pytest.raises(JobPageError):
        fetch(site[1] + path)


def test_summary_needs_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert summarize(BODY) is None


def gemini_answer(text):
    return {
        "steps": [
            {"type": "user_input", "content": [{"type": "text", "text": "in"}]},
            {"type": "model_output", "content": [{"type": "text", "text": text}]},
        ]
    }


GOOD = gemini_answer('{"title": "Java Developer", "skills": ["Java", "teamwork"]}')


@pytest.mark.parametrize(
    ("answers", "expected", "calls"),
    [
        ([(200, GOOD)], "Java Developer. Java, teamwork", 1),
        ([(503, {}), (200, GOOD)], "Java Developer. Java, teamwork", 2),
        ([(429, {}), (429, {})], None, 2),
        ([(400, {})], None, 1),
        ([None, (200, GOOD)], "Java Developer. Java, teamwork", 2),
        ([(200, gemini_answer("not json"))], None, 1),
        ([(200, gemini_answer('{"title": "Java Developer"}'))], None, 1),
        ([(200, {"unexpected": True})], None, 1),
    ],
)
def test_summary(monkeypatch, answers, expected, calls):
    sent = []

    def post(url, **kwargs):
        sent.append(kwargs["json"])
        answer = answers[len(sent) - 1]
        if answer is None:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(answer[0], json=answer[1], request=httpx.Request("POST", url))

    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setattr(job_posts.httpx, "post", post)
    monkeypatch.setattr(job_posts.time, "sleep", lambda seconds: None)
    assert summarize(BODY) == expected
    assert len(sent) == calls
    assert all(body["store"] is False for body in sent)
