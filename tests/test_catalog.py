import pytest

from shl_recommender.catalog import load_catalog, parse_duration

PREFIX = "Approximate Completion Time in minutes = "


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (PREFIX + "49", ("49 min", 49)),
        (PREFIX + "30 minutes", ("30 min", 30)),
        (PREFIX + "15 to 35", ("15 to 35 min", 35)),
        (PREFIX + "max 45", ("Up to 45 min", 45)),
        (PREFIX + "Untimed, approx. 25", ("Untimed, about 25 min", 25)),
        (PREFIX + "Untimed", ("Untimed", None)),
        (PREFIX + "Variable", ("Variable", None)),
        (PREFIX + "-", ("Not listed", None)),
        (PREFIX + "TBC", ("Not listed", None)),
        ("Duration not specified", ("Not listed", None)),
    ],
)
def test_durations(raw, expected):
    assert parse_duration(raw) == expected


def test_whole_catalog_loads():
    catalog = load_catalog()
    assert len(catalog) == len({item.url for item in catalog}) == 389
    assert sum(item.pre_packaged for item in catalog) == 12
    assert all(item.test_types and item.description for item in catalog)
    assert all(item.related_page.startswith("https://www.shl.com/products/") for item in catalog)
