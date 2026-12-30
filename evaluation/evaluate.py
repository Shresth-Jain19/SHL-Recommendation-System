"""Score the search on the labelled queries in evaluation/queries.json.

    python evaluation/evaluate.py                                # all four methods
    python evaluation/evaluate.py --methods bm25-200 bm25-full   # no model download

mpnet-200 is what the app uses today. Results go to evaluation/results.json and results.md.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from metrics import precision_at_k, recall_at_k, reciprocal_rank
from retrievers import METHODS

HERE = Path(__file__).parent
K_VALUES = (3, 5, 10)


def load():
    catalog = json.loads((HERE.parent / "data" / "SHL_RAW.json").read_text(encoding="utf-8"))
    labels = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
    known = {item["url"] for item in catalog}
    for q in labels["queries"]:
        missing = [r["name"] for r in q["relevant"] if r["url"] not in known]
        if missing:
            raise ValueError(f"{q['id']}: not in the catalog: {missing}")
    return catalog, labels


def score(search, queries):
    rows = []
    for q in queries:
        relevant = [r["url"] for r in q["relevant"]]
        results = search(q["query"], max(K_VALUES))
        ranked = [item["url"] for item in results]
        row = {"id": q["id"], "top_10": [item["name"] for item in results],
               "reciprocal_rank": reciprocal_rank(ranked, relevant)}
        for k in K_VALUES:
            row[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
            row[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
        rows.append(row)
    names = [key for key in rows[0] if key not in ("id", "top_10")]
    return {"mean": {name: round(mean(r[name] for r in rows), 3) for name in names}, "queries": rows}


def to_markdown(results, labels):
    columns = [f"recall@{k}" for k in K_VALUES] + [f"precision@{k}" for k in K_VALUES] + ["reciprocal_rank"]
    lines = ["# Search results", "",
             f"Mean over {len(labels['queries'])} queries. Labels: {labels['label_status']}.", "",
             "| Method | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for name, result in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{result['mean'][c]:.3f}" for c in columns) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    catalog, labels = load()
    results = {name: score(METHODS[name](catalog), labels["queries"]) for name in args.methods}
    (HERE / "results.json").write_text(
        json.dumps({"label_status": labels["label_status"], "methods": results}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    report = to_markdown(results, labels)
    (HERE / "results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
