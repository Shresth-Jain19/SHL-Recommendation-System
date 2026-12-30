import pytest

from shl_recommender.catalog import load_catalog
from shl_recommender.search import SearchEngine


@pytest.fixture(scope="session")
def engine():
    return SearchEngine(load_catalog())
