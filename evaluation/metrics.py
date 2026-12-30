"""Ranking metrics. Results are matched on assessment URL, which is unique in the catalog."""


def hits_at_k(ranked_urls, relevant_urls, k):
    """How many different relevant assessments appear in the top k."""
    return len(set(ranked_urls[:k]) & set(relevant_urls))


def recall_at_k(ranked_urls, relevant_urls, k):
    if not relevant_urls:
        raise ValueError("a query needs at least one relevant assessment")
    return hits_at_k(ranked_urls, relevant_urls, k) / len(set(relevant_urls))


def precision_at_k(ranked_urls, relevant_urls, k):
    return hits_at_k(ranked_urls, relevant_urls, k) / k


def reciprocal_rank(ranked_urls, relevant_urls):
    """1 / position of the first relevant result, or 0 if there is none."""
    relevant = set(relevant_urls)
    for position, url in enumerate(ranked_urls, 1):
        if url in relevant:
            return 1 / position
    return 0.0
