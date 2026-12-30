"""The pages here are small hand-written copies of the old catalog's layout, not saved SHL pages."""

import json

import httpx
import pytest
import scrape_catalog as scraper

YES, NO = '<span class="catalogue__circle -yes"></span>', '<span class="catalogue__circle"></span>'
SITE = {
    "Individual Test Solutions": [f"skill-{n}" for n in range(14)],
    "Pre-packaged Job Solutions": ["manager-solution"],
}


def list_page(start: int, type_id: int) -> str:
    heading = list(SITE)[0 if type_id == 1 else 1]
    rows = "".join(
        f'<tr><td><a href="/solutions/products/product-catalog/view/{slug}/">{slug}</a></td>'
        f"<td>{YES}</td><td>{NO}</td><td><span>K</span> <span>S</span></td></tr>"
        for slug in SITE[heading][start : start + 12]
    )
    return f"<table><tr><th>{heading}</th><th>Remote</th><th>Adaptive</th><th>Type</th></tr>{rows}</table>"


DETAIL = """<h4>Description</h4><p>Tests a skill.</p><h4>Job levels</h4><p>Graduate, Manager,</p>
<h4>Languages</h4><p>English (USA), French,</p>
<h4>Assessment length</h4><p>Approximate Completion Time in minutes = 9</p>"""


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def site(request):
    if "/view/" in request.url.path:
        return httpx.Response(200, text=DETAIL)
    params = request.url.params
    return httpx.Response(200, text=list_page(int(params["start"]), int(params["type"])))


def test_reads_every_page_of_both_sections():
    records = scraper.scrape(client(site), pause=0)
    assert len(records) == 15
    assert [r["section"] for r in records].count("pre-packaged") == 1
    assert records[0] == {
        "name": "skill-0",
        "url": "https://www.shl.com/solutions/products/product-catalog/view/skill-0/",
        "remote_testing": "🟢",
        "adaptive/irt_support": "🔴",
        "test_type": "KS",
        "section": "individual",
        "description": "Tests a skill.",
        "duration": "Approximate Completion Time in minutes = 9",
        "languages": ["English (USA)", "French"],
        "job_level": "Graduate, Manager,",
    }


def test_retries_server_errors(monkeypatch):
    monkeypatch.setattr(scraper.time, "sleep", lambda seconds: None)
    answers = iter([503, 503, 200])
    page = scraper.get(
        client(lambda r: httpx.Response(next(answers), text="ok")), scraper.BASE, "product-catalog"
    )
    assert page == "ok"


def test_stops_when_the_catalog_is_gone():
    def moved(request):
        if "product-catalog" in request.url.path:
            return httpx.Response(301, headers={"Location": "https://www.shl.com/products/"})
        return httpx.Response(200, text="Our products")

    with pytest.raises(scraper.CatalogMissing):
        scraper.scrape(client(moved), pause=0)


def test_a_page_without_a_description_is_an_error():
    with pytest.raises(ValueError, match="no description"):
        scraper.parse_detail("<h1>Oops</h1>")


def test_compare_with_the_saved_catalog():
    saved = json.loads(scraper.SAVED.read_text(encoding="utf-8"))
    changed = [{**saved[0], "remote_testing": "🔴"}, *saved[2:]]
    result = scraper.compare(saved, changed)
    assert (len(result["missing"]), result["added"], len(result["changed"])) == (1, [], 1)
