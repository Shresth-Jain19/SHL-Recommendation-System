import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
import llm_eval
from evaluate import load
from metrics import precision_at_k, recall_at_k, reciprocal_rank


def test_metrics_by_hand():
    ranked, relevant = ["a", "x", "b", "y"], ["a", "b", "c"]
    assert recall_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
    assert precision_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(["x", "a"], relevant) == 0.5
    assert reciprocal_rank(["x"], relevant) == 0


def test_only_exact_assessments_count():
    # The old scorer matched names loosely, so SSIS counted as a hit for "SQL".
    assert recall_at_k(["url/sql-server-integration-services"], ["url/sql-new"], 1) == 0


def test_recall_cannot_exceed_one():
    assert recall_at_k(["a", "a", "a"], ["a"], 3) == 1


def test_labels_are_in_the_catalog():
    _, labels = load()
    assert len(labels["queries"]) == 25
    for q in labels["queries"]:
        urls = [r["url"] for r in q["relevant"]]
        assert urls and len(urls) == len(set(urls))


ITEMS = [{"name": n, "url": n, "duration": "9", "description": "d"} for n in "abc"]


def reply(urls="abc"):
    return json.dumps([{"url": u, "reason": f"fits {u}"} for u in urls])


def test_parse_answer_rejects_wrong_or_missing_assessments():
    assert llm_eval.parse_answer("```json\n" + reply() + "\n```", ITEMS) == {u: f"fits {u}" for u in "abc"}
    assert llm_eval.parse_answer(reply("abd"), ITEMS) is None
    assert llm_eval.parse_answer(reply("ab"), ITEMS) is None
    assert llm_eval.parse_answer("no json", ITEMS) is None


def test_generate_score_and_summarise():
    providers = {"good": lambda m, p: (reply(), 10, 5), "bad": lambda m, p: ("sorry", 10, 5)}
    queries = [{"id": "q1", "query": "one"}, {"id": "q2", "query": "two"}]
    answers = llm_eval.generate(["good:m", "bad:m"], lambda q, k: ITEMS[:k], queries, providers)
    rows = llm_eval.sheet_rows(answers)
    assert len(rows) == 2 * 2 * 3
    assert all("good" not in str(r.values()) for r in rows)
    first = rows[0]["row_id"]
    for r in rows:
        r["relevance"], r["grounded"] = "4", "5"
    rows[0]["relevance"] = "1"
    summary = llm_eval.summarise(answers, rows)
    assert summary["good:m"]["relevance"] == pytest.approx((11 * 4 + 1) / 12)
    assert summary["good:m"]["same_scores_both_runs"] == pytest.approx(5 / 6), first
    assert summary["bad:m"]["format_errors"] == 2 * 2
    assert summary["bad:m"]["relevance"] is None
    assert "bad:m | - |" in llm_eval.to_markdown(summary)


def test_scores_outside_range_are_refused():
    with pytest.raises(ValueError):
        llm_eval.summarise([], [{"row_id": "0-0", "relevance": "6", "grounded": "5"}])


def test_judge_metrics_by_hand():
    import llm_judge

    pairs = [{"yes": y, "relevant": t} for y, t in ((0.9, True), (0.4, True), (0.6, False), (0.1, False))]
    v = llm_judge.verdict_metrics(pairs)
    assert (v["relevant_kept"], v["irrelevant_rejected"], v["accuracy"]) == (0.5, 0.5, 0.5)
    assert v["auc"] == 0.75


def test_judge_reorders_by_confidence():
    import llm_judge

    items = [{"name": n, "url": n, "description": "d", "duration": "9"} for n in "abcdefghij"]
    queries = [{"id": "q1", "query": "find j", "relevant": [{"name": "j", "url": "j"}]}]
    r = llm_judge.evaluate_model(lambda p: float("Assessment: j" in p), lambda q, k: items[:k], queries)
    assert r["ranking"]["reciprocal_rank"]["before"] == pytest.approx(0.1)
    assert r["ranking"]["reciprocal_rank"]["after"] == 1
    assert r["verdicts"]["balanced_accuracy"] == 1
