import pytest
from evaluate import load, score
from retrievers import METHODS

from shl_recommender.catalog import load_catalog
from shl_recommender.search import SearchEngine, find_time_limit


@pytest.mark.parametrize(
    ("query", "limit"),
    [
        ("completed in 40 minutes.", 40),
        ("max duration of 60 minutes", 60),
        ("20 minutes or less", 20),
        ("under 1 hour", 60),
        ("a 30-minute max test", 30),
        ("Java developer with 5 years in banking", None),
        ("a test that takes 30 minutes", None),
        ("within 0 minutes", None),
    ],
)
def test_time_limit(query, limit):
    assert find_time_limit(query) == limit


def test_time_limit_is_enforced_but_unknown_durations_stay(engine):
    results = engine.search("personality questionnaire", k=50, max_minutes=20)
    assert results
    assert all(item.max_minutes is None or item.max_minutes <= 20 for item in results)
    assert any(item.max_minutes is None for item in results)


def test_individual_only(engine):
    query = "branch manager for a retail bank"
    assert any(item.pre_packaged for item in engine.search(query))
    assert not any(item.pre_packaged for item in engine.search(query, k=50, individual_only=True))


def test_words_outside_the_catalog_do_not_break_search(engine):
    assert len(engine.search("zzzxqy", k=5)) == 5
    assert len(engine.search("!!!", k=5)) == 5


def test_nothing_fits(engine, tmp_path):
    items = [item for item in engine.catalog if item.max_minutes and item.max_minutes > 5][:3]
    assert SearchEngine(items, tmp_path / "index.npz").search("java", max_minutes=1) == []


def test_stale_index_is_rebuilt(engine, tmp_path):
    path = tmp_path / "index.npz"
    catalog = load_catalog()
    SearchEngine(catalog[:3], path)
    changed = SearchEngine(catalog[3:7], path)
    assert changed._vectors.shape[0] == 4


# Best score for each measure among the four methods in the 2025 app's evaluation.
FLOOR = {
    "recall@3": 0.542,
    "recall@5": 0.711,
    "recall@10": 0.861,
    "precision@3": 0.720,
    "reciprocal_rank": 0.904,
}


def test_search_quality_does_not_drop(engine):
    catalog, labels = load()
    scores = score(METHODS["app"](catalog), labels["queries"])["mean"]
    below = {name: scores[name] for name, floor in FLOOR.items() if scores[name] < floor}
    assert not below, f"below the 2025 scores: {below}"
