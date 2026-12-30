"""Load the scraped SHL catalog and turn its free-text fields into usable values."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TEST_TYPES = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


@dataclass(frozen=True, slots=True)
class Assessment:
    name: str
    url: str  # address in the 2025 catalog: identifies the assessment, but SHL has removed the page
    related_page: str  # closest page on SHL's current site
    description: str
    duration: str
    max_minutes: int | None  # None when the catalog gives no number
    test_types: tuple[str, ...]
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    remote_testing: bool
    adaptive: bool
    pre_packaged: bool


def parse_duration(raw: str) -> tuple[str, int | None]:
    """Return a readable duration and the longest time in minutes, if one is given."""
    text = raw.rpartition("=")[2].strip()
    numbers = [int(n) for n in re.findall(r"\d+", text)]
    if not numbers:
        return (text if text in ("Untimed", "Variable") else "Not listed"), None
    longest = max(numbers)
    if text.startswith("Untimed"):
        return f"Untimed, about {longest} min", longest
    if text.startswith("max"):
        return f"Up to {longest} min", longest
    if len(numbers) > 1:
        return f"{min(numbers)} to {longest} min", longest
    return f"{longest} min", longest


def _tidy(text: str) -> str:
    return " ".join(text.split())


def parse_record(raw: dict, related_page: str) -> Assessment:
    duration, max_minutes = parse_duration(raw["duration"])
    levels = [_tidy(level) for level in raw["job_level"].split(",")]
    return Assessment(
        name=_tidy(raw["name"]),
        url=raw["url"],
        related_page=related_page,
        description=_tidy(raw["description"]),
        duration=duration,
        max_minutes=max_minutes,
        test_types=tuple(TEST_TYPES[code] for code in raw["test_type"]),
        job_levels=tuple(level for level in levels if level and level != "Level not specified"),
        languages=tuple(raw["languages"]),
        remote_testing=raw["remote_testing"] == "🟢",
        adaptive=raw["adaptive/irt_support"] == "🟢",
        pre_packaged=raw["pre_packaged"],
    )


def mark_pre_packaged(records: list[dict]) -> list[dict]:
    """The first catalog page showed two tables: 12 pre-packaged job solutions, then individual tests."""
    first_page = [r["url"] for r in records if r["source_tab"] == 1][:12]
    return [{**r, "pre_packaged": r["url"] in first_page} for r in records]


def load_catalog(data_dir: Path = DATA_DIR) -> list[Assessment]:
    records = json.loads((data_dir / "SHL_RAW.json").read_text(encoding="utf-8"))
    related = json.loads((data_dir / "related_pages.json").read_text(encoding="utf-8"))
    return [parse_record(r, related[r["url"]]) for r in mark_pre_packaged(records)]
