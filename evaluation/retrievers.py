"""Search methods under test. Each takes the catalog and returns search(query, k) -> catalog items."""
import re

MODEL_NAME = "all-mpnet-base-v2"  # the model in the 2025 version of the app


def document_text(item, max_chars=None):
    """Same text as the 2025 app, which cut descriptions at 200 characters."""
    description = item["description"][:max_chars] if max_chars else item["description"]
    return f"{item['name']}: {description}: {item['url']}"


def bm25(catalog, max_chars=None):
    """Keyword-only baseline: no embeddings."""
    from rank_bm25 import BM25Okapi

    def tokens(text):
        return re.findall(r"[a-z0-9+#]+", text.lower())

    index = BM25Okapi([tokens(document_text(item, max_chars)) for item in catalog])

    def search(query, k):
        scores = index.get_scores(tokens(query))
        order = sorted(range(len(catalog)), key=lambda i: -scores[i])[:k]
        return [catalog[i] for i in order]

    return search


def mpnet(catalog, max_chars=None):
    """The 2025 app's search: MPNet embeddings compared with L2 distance (Chroma's default)."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode([document_text(item, max_chars) for item in catalog])

    def search(query, k):
        distance = np.linalg.norm(vectors - model.encode([query])[0], axis=1)
        return [catalog[i] for i in np.argsort(distance, kind="stable")[:k]]

    return search


def app(catalog):
    """The search the app uses today, including the time limit it reads from the query."""
    from shl_recommender.catalog import load_catalog
    from shl_recommender.search import SearchEngine, find_time_limit

    engine = SearchEngine(load_catalog())
    by_url = {item["url"]: item for item in catalog}

    def search(query, k):
        return [by_url[item.url] for item in engine.search(query, k, find_time_limit(query))]

    return search


METHODS = {
    "app": app,
    "bm25-200": lambda catalog: bm25(catalog, 200),
    "bm25-full": lambda catalog: bm25(catalog),
    "mpnet-200": lambda catalog: mpnet(catalog, 200),
    "mpnet-full": lambda catalog: mpnet(catalog),
}
