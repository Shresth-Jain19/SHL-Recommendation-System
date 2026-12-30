"""Scrape SHL's product catalog: every list page, then every assessment page.

    uv run python scraper/scrape_catalog.py --out data/new_scrape.json

SHL removed the catalog during 2026, so this currently stops with an explanation and writes nothing.
It is kept because it shows how the data was collected, and --base can point it at a copy of the old
site with the same page layout. The result is compared with data/SHL_RAW.json and never overwrites it.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "data" / "SHL_RAW.json"
BASE = "https://www.shl.com/solutions/products/product-catalog/"
PAGE_SIZE = 12
MAX_PAGES = 200
SECTIONS = {"individual": 1, "pre-packaged": 2}  # the "type" value in the catalog's page links
FIELDS = {
    "Description": "description",
    "Job levels": "job_level",
    "Languages": "languages",
    "Assessment length": "duration",
}


class CatalogMissing(Exception):
    pass


def dot(cell) -> str:
    """The catalog showed yes or no as a green or red dot."""
    return "🟢" if cell and cell.select_one("[class*='-yes'], [class*='green']") else "🔴"


def parse_list(html: str, page_url: str, heading: str) -> list[dict]:
    """Rows of the table whose header starts with the given section name."""
    for table in BeautifulSoup(html, "html.parser").find_all("table"):
        header = table.find("th")
        if not header or not header.get_text(strip=True).lower().startswith(heading):
            continue
        rows = []
        for row in table.find_all("tr"):
            cells = row.find_all("td")
            link = cells[0].find("a", href=True) if cells else None
            if not link:
                continue
            if len(cells) < 4:
                raise ValueError(f"{page_url}: expected 4 columns, found {len(cells)}")
            rows.append(
                {
                    "name": link.get_text(" ", strip=True),
                    "url": urljoin(page_url, link["href"]),
                    "remote_testing": dot(cells[1]),
                    "adaptive/irt_support": dot(cells[2]),
                    "test_type": "".join(cells[3].get_text().split()),
                }
            )
        return rows
    return []


def parse_detail(html: str) -> dict:
    found = dict.fromkeys(FIELDS.values(), "")
    for heading in BeautifulSoup(html, "html.parser").find_all(["h2", "h3", "h4"]):
        field = FIELDS.get(heading.get_text(strip=True))
        value = heading.find_next_sibling()
        if field and value:
            found[field] = value.get_text(" ", strip=True)
    if not found["description"]:
        raise ValueError("no description on the page")
    return {
        "description": found["description"],
        "duration": found["duration"] or "Duration not specified",
        "languages": [name.strip() for name in found["languages"].split(",") if name.strip()],
        "job_level": found["job_level"] or "Level not specified",
    }


def get(client: httpx.Client, url: str, expected: str, tries: int = 4) -> str:
    for attempt in range(tries):
        try:
            response = client.get(url)
            if response.status_code < 500 and response.status_code != 429:
                response.raise_for_status()
                if expected not in response.url.path:
                    raise CatalogMissing(f"{url} now redirects to {response.url}")
                return response.text
        except httpx.TransportError:
            pass
        if attempt < tries - 1:
            time.sleep(2**attempt)
    raise RuntimeError(f"no answer from {url} after {tries} tries")


def scrape(client: httpx.Client, base: str = BASE, pause: float = 1.0) -> list[dict]:
    """Follow each section until a page brings nothing new, then read every assessment page."""
    records: dict[str, dict] = {}
    for section, type_id in SECTIONS.items():
        for page in range(MAX_PAGES):
            url = f"{base}?start={page * PAGE_SIZE}&type={type_id}"
            rows = parse_list(get(client, url, "product-catalog"), url, section)
            new = [row for row in rows if row["url"] not in records]
            if page == 0 and not new:
                raise CatalogMissing(f"no {section} table at {url}")
            for row in new:
                records[row["url"]] = {**row, "section": section}
            print(f"{section}: page {page + 1}, {len(new)} assessments")
            if len(new) < PAGE_SIZE:
                break
            time.sleep(pause)
    for number, record in enumerate(records.values(), 1):
        try:
            record.update(parse_detail(get(client, record["url"], "/view/")))
        except ValueError as error:
            raise ValueError(f"{record['url']}: {error}") from error
        print(f"{number}/{len(records)} {record['name']}")
        time.sleep(pause)
    return list(records.values())


def compare(old: list[dict], new: list[dict]) -> dict[str, list[str]]:
    before, after = (
        {item["url"].rstrip("/").rsplit("/", 1)[-1]: item for item in items} for items in (old, new)
    )
    fields = ("name", "description", "duration", "test_type", "remote_testing", "adaptive/irt_support")
    return {
        "missing": sorted(before.keys() - after.keys()),
        "added": sorted(after.keys() - before.keys()),
        "changed": sorted(
            k for k in before.keys() & after.keys() if any(before[k][f] != after[k][f] for f in fields)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", default=BASE, help="address of the catalog's first page")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    headers = {"User-Agent": "Mozilla/5.0 (compatible; shl-recommender-scraper/2.0)"}
    try:
        with httpx.Client(headers=headers, follow_redirects=True, timeout=20) as client:
            records = scrape(client, args.base)
    except CatalogMissing as error:
        sys.exit(f"The catalog is not available: {error}. Nothing was written.")
    args.out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(records)} assessments to {args.out}")
    for kind, names in compare(json.loads(SAVED.read_text(encoding="utf-8")), records).items():
        print(f"{kind}: {len(names)}", *names[:20], sep="\n  ")


if __name__ == "__main__":
    main()
