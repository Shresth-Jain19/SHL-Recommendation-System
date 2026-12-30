"""Test how well an LLM explains the search results, and compare models.

1. generate   Each model explains the top 3 results for every query, twice, using only catalog text.
              Keys: GEMINI_API_KEY and/or GROQ_API_KEY (environment or .env).
      uv run --group baselines python evaluation/llm_eval.py generate --model gemini:<model id> --model groq:<model id>
2. A person fills in evaluation/scoring_sheet.csv. The model name is hidden, and rows are shuffled.
      relevance 1-5  does the reason say why this assessment suits this query?
      grounded  1-5  is every claim supported by the catalog text shown?
3. summarise  Joins the scores back to the models and writes evaluation/llm_results.md.
      uv run --group baselines python evaluation/llm_eval.py summarise
"""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
ANSWERS = HERE / "llm_answers.json"
SHEET = HERE / "scoring_sheet.csv"
REPORT = HERE / "llm_results.md"
RUNS = 2
TOP_K = 3

PROMPT = """A recruiter searched for: {query}

The search returned these assessments:
{context}

For each assessment, write one sentence on whether and why it suits this search.
Use only the text above. If an assessment does not fit, say so. Do not add facts.
Reply with a JSON list only: [{{"url": "...", "reason": "..."}}]"""


def build_prompt(query, items):
    context = "\n\n".join(
        f"Name: {i['name']}\nURL: {i['url']}\nDuration: {i['duration']}\nDescription: {i['description']}"
        for i in items)
    return PROMPT.format(query=query, context=context)


def call_gemini(model, prompt):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(model=model, contents=prompt, config={"temperature": 0})
    usage = response.usage_metadata
    output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    return response.text or "", usage.prompt_token_count or 0, output


def call_groq(model, prompt):
    import requests
    for attempt in range(5):
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            json={"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]},
            timeout=90)
        if response.status_code != 429:
            break
        time.sleep(float(response.headers.get("retry-after", 5 * (attempt + 1))))
    response.raise_for_status()
    body = response.json()
    return body["choices"][0]["message"]["content"] or "", body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"]


PROVIDERS = {"gemini": call_gemini, "groq": call_groq}


def parse_answer(text, items):
    """Return {url: reason}, or None if the reply breaks the format or covers the wrong assessments."""
    start, end = text.find("["), text.rfind("]")
    try:
        rows = json.loads(text[start:end + 1])
        reasons = {row["url"]: row["reason"].strip() for row in rows}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if len(rows) != len(items) or set(reasons) != {i["url"] for i in items} or not all(reasons.values()):
        return None
    return reasons


def generate(models, search, queries, providers=PROVIDERS):
    answers = []
    for q in queries:
        items = search(q["query"], TOP_K)
        prompt = build_prompt(q["query"], items)
        for model in models:
            provider, model_id = model.split(":", 1)
            for run in range(1, RUNS + 1):
                started = time.perf_counter()
                text, tokens_in, tokens_out = providers[provider](model_id, prompt)
                answers.append({
                    "model": model, "query_id": q["id"], "query": q["query"], "run": run,
                    "seconds": round(time.perf_counter() - started, 2),
                    "tokens_in": tokens_in, "tokens_out": tokens_out, "raw": text,
                    "reasons": parse_answer(text, items),
                    "items": [{key: i[key] for key in ("name", "url", "duration", "description")} for i in items]})
    return answers


def sheet_rows(answers, seed=0):
    """One row per reason, shuffled, with no model name. Replies that broke the format are not scored."""
    rows = []
    for n, a in enumerate(answers):
        for i, item in enumerate(a["items"]):
            if a["reasons"]:
                rows.append({"row_id": f"{n}-{i}", "query": a["query"], "assessment": item["name"],
                             "catalog_text": f"{item['duration']}. {item['description']}",
                             "reason": a["reasons"][item["url"]], "relevance": "", "grounded": ""})
    random.Random(seed).shuffle(rows)
    return rows


def summarise(answers, scored):
    """Per model: mean scores, run-to-run agreement, format errors, speed and tokens."""
    scores = {}
    for row in scored:
        values = {key: int(row[key]) for key in ("relevance", "grounded")}
        if not all(1 <= v <= 5 for v in values.values()):
            raise ValueError(f"row {row['row_id']}: scores must be 1 to 5")
        scores[row["row_id"]] = values
    summary = {}
    for model in dict.fromkeys(a["model"] for a in answers):
        mine = [(n, a) for n, a in enumerate(answers) if a["model"] == model]
        found = {(a["query_id"], i, a["run"]): scores[f"{n}-{i}"]
                 for n, a in mine if a["reasons"] for i in range(len(a["items"]))}
        pairs = [(v, found[(q, i, 2)]) for (q, i, run), v in found.items() if run == 1 and (q, i, 2) in found]
        summary[model] = {
            "relevance": mean(v["relevance"] for v in found.values()) if found else None,
            "grounded": mean(v["grounded"] for v in found.values()) if found else None,
            "same_scores_both_runs": mean(a == b for a, b in pairs) if pairs else None,
            "format_errors": sum(a["reasons"] is None for _, a in mine), "replies": len(mine),
            "seconds": mean(a["seconds"] for _, a in mine),
            "tokens_in": mean(a["tokens_in"] for _, a in mine),
            "tokens_out": mean(a["tokens_out"] for _, a in mine)}
    return summary


def to_markdown(summary):
    def show(value, spec):
        return "-" if value is None else format(value, spec)
    lines = ["# LLM explanation results", "",
             "Relevance and grounding are mean scores from 1 to 5, given by a person who could not see the model name.",
             "Cost per reply = tokens in and out x the provider's current price.", "",
             "| Model | Relevance | Grounded | Same scores in both runs | Format errors | Seconds | Tokens in | Tokens out |",
             "|---|---|---|---|---|---|---|---|"]
    for model, s in summary.items():
        lines.append(f"| {model} | {show(s['relevance'], '.2f')} | {show(s['grounded'], '.2f')} | "
                     f"{show(s['same_scores_both_runs'], '.0%')} | {s['format_errors']} of {s['replies']} | "
                     f"{s['seconds']:.1f} | {s['tokens_in']:.0f} | {s['tokens_out']:.0f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--model", action="append", required=True, help="gemini:<model id> or groq:<model id>")
    gen.add_argument("--method", default="app", help="search method from retrievers.py")
    commands.add_parser("summarise")
    args = parser.parse_args()

    if args.command == "generate":
        bad = [m for m in args.model if m.split(":", 1)[0] not in PROVIDERS or ":" not in m]
        if bad:
            parser.error(f"use gemini:<model id> or groq:<model id>, not {bad}")
        if SHEET.exists():
            parser.error(f"{SHEET.name} already exists; move it first so your scores are not overwritten")
        from dotenv import load_dotenv
        from evaluate import load
        from retrievers import METHODS
        load_dotenv()
        catalog, labels = load()
        answers = generate(args.model, METHODS[args.method](catalog), labels["queries"])
        ANSWERS.write_text(json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8")
        rows = sheet_rows(answers)
        if not rows:
            raise SystemExit("No reply followed the format. Look at the raw text in llm_answers.json.")
        with SHEET.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} reasons to score in {SHEET}")
    else:
        answers = json.loads(ANSWERS.read_text(encoding="utf-8"))
        with SHEET.open(newline="", encoding="utf-8-sig") as f:
            scored = list(csv.DictReader(f))
        blank = [r["row_id"] for r in scored if not r["relevance"].strip() or not r["grounded"].strip()]
        if blank:
            raise SystemExit(f"{len(blank)} rows still need scores, for example {blank[0]}")
        report = to_markdown(summarise(answers, scored))
        REPORT.write_text(report, encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
