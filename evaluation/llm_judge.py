"""Can a small open-source LLM tell which search results are relevant? No API key needed.

    uv run --group baselines python evaluation/llm_judge.py    # about 5 minutes on a 2-core CPU, plus a 4 GB download

For each query, the model sees each of the 2025 app's top 10 results and answers Yes or No: is it relevant?
Its answers are compared with the labels in queries.json, and its confidence is used to re-order the 10.
Runs on a laptop CPU. Results go to evaluation/judge_results.json and judge_results.md.
"""
import argparse
import json
import random
import time
from pathlib import Path
from statistics import mean

from evaluate import load
from metrics import precision_at_k, recall_at_k, reciprocal_rank

HERE = Path(__file__).parent
MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")
TOP_K = 10

PROMPT = """A recruiter is searching a catalog of assessments.

Search: {query}

Assessment: {name}
Description: {description}
{duration}

Does this assessment test a skill, role or ability that the search names, and fit any time limit the search states? Answer Yes or No."""


def build_prompt(query, item):
    return PROMPT.format(query=query, name=item["name"], description=item["description"],
                         duration=" ".join(item["duration"].split()))


def local_judge(model_name):
    """Return judge(prompt) -> probability of Yes, counting only the Yes and No answers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).eval()
    answers = [tokenizer.encode(word, add_special_tokens=False)[0] for word in ("Yes", "No")]

    def judge(prompt):
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True)
        with torch.inference_mode():
            logits = model(**tokenizer(text, return_tensors="pt")).logits[0, -1, answers]
        return torch.softmax(logits.float(), dim=0)[0].item()

    return judge


def auc(scores, truth):
    """Chance that a relevant result gets a higher score than one that is not relevant."""
    yes = [s for s, t in zip(scores, truth) if t]
    no = [s for s, t in zip(scores, truth) if not t]
    return mean((a > b) + 0.5 * (a == b) for a in yes for b in no)


def verdict_metrics(pairs):
    scores, truth = [p["yes"] for p in pairs], [p["relevant"] for p in pairs]
    said_yes = [s > 0.5 for s in scores]
    hits = sum(y and t for y, t in zip(said_yes, truth))
    found_yes = hits / sum(truth)
    found_no = sum(not y and not t for y, t in zip(said_yes, truth)) / (len(truth) - sum(truth))
    return {"accuracy": mean(y == t for y, t in zip(said_yes, truth)),
            "relevant_kept": found_yes, "irrelevant_rejected": found_no,
            "balanced_accuracy": (found_yes + found_no) / 2, "auc": auc(scores, truth)}


def ranking(rows, key):
    out = []
    for row in rows:
        urls = [p["url"] for p in (row["pairs"] if key is None else sorted(row["pairs"], key=key))]
        out.append({"precision@3": precision_at_k(urls, row["labels"], 3),
                    "recall@3": recall_at_k(urls, row["labels"], 3),
                    "reciprocal_rank": reciprocal_rank(urls, row["labels"])})
    return out


def interval(differences, repeats=10000, seed=0):
    """95% bootstrap interval for the mean difference, resampling queries."""
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(repeats))
    return means[int(repeats * 0.025)], means[int(repeats * 0.975)]


def evaluate_model(judge, search, queries):
    rows, started = [], time.perf_counter()
    for q in queries:
        labels = [r["url"] for r in q["relevant"]]
        rows.append({"id": q["id"], "labels": labels, "pairs": [
            {"name": item["name"], "url": item["url"], "relevant": item["url"] in labels,
             "yes": judge(build_prompt(q["query"], item))} for item in search(q["query"], TOP_K)]})
    pairs = [p for row in rows for p in row["pairs"]]
    before, after = ranking(rows, None), ranking(rows, lambda p: -p["yes"])
    return {"seconds_per_result": (time.perf_counter() - started) / len(pairs), "results_judged": len(pairs),
            "relevant_results": sum(p["relevant"] for p in pairs), "verdicts": verdict_metrics(pairs),
            "ranking": {m: {"before": mean(r[m] for r in before), "after": mean(r[m] for r in after),
                            "change_95": interval([a[m] - b[m] for a, b in zip(after, before)])}
                        for m in before[0]},
            "rows": rows}


def to_markdown(results, label_status):
    first = next(iter(results.values()))
    lines = ["# LLM relevance check", "",
             f"Each model judged {first['results_judged']} results (the app's top 10 for each query); "
             f"{first['relevant_results']} are relevant according to the labels. Labels: {label_status}.", "",
             "| Model | Relevant kept | Irrelevant rejected | Balanced accuracy | AUC | Seconds per result |",
             "|---|---|---|---|---|---|"]
    for name, r in results.items():
        v = r["verdicts"]
        lines.append(f"| {name} | {v['relevant_kept']:.1%} | {v['irrelevant_rejected']:.1%} | "
                     f"{v['balanced_accuracy']:.1%} | {v['auc']:.3f} | {r['seconds_per_result']:.1f} |")
    lines += ["", "Guessing scores 50% balanced accuracy and 0.5 AUC.", "",
              "Re-ordering the top 10 by the model's confidence:", "",
              "| Model | Measure | App order | Re-ordered | 95% interval for the change |", "|---|---|---|---|---|"]
    for name, r in results.items():
        for measure, m in r["ranking"].items():
            low, high = m["change_95"]
            lines.append(f"| {name} | {measure} | {m['before']:.3f} | {m['after']:.3f} | {low:+.3f} to {high:+.3f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS), help="Hugging Face chat models")
    args = parser.parse_args()
    from retrievers import METHODS
    catalog, labels = load()
    search, results = METHODS["mpnet-200"](catalog), {}
    for name in args.models:
        results[name] = evaluate_model(local_judge(name), search, labels["queries"])
        (HERE / "judge_results.json").write_text(
            json.dumps({"label_status": labels["label_status"], "models": results}, indent=2, ensure_ascii=False),
            encoding="utf-8")
    report = to_markdown(results, labels["label_status"])
    (HERE / "judge_results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
