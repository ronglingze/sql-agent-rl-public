"""Coverage-aware benchmark summaries."""

from collections import Counter


def common_scored_ex(runs: list[dict[str, int | None]]) -> dict:
    scored = [{key for key, value in run.items() if value is not None} for run in runs]
    common = set.intersection(*scored) if scored else set()
    return {"count": len(common),
            "ex": [sum(run[key] for key in common) / len(common) if common else None for run in runs]}


def _accuracy(rows, metric):
    results = [row["metrics"][metric] for row in rows]
    missing = Counter(r["reason"] for r in results if r["reward"] is None)
    scored = len(rows) - sum(missing.values())
    correct = sum(r["reward"] == 1 for r in results)
    return {
        "total": len(rows), "scored": scored, "correct": correct, "missing": len(rows) - scored,
        "coverage": scored / len(rows), "accuracy_on_scored": correct / scored if scored else None,
        "accuracy": correct / scored if scored == len(rows) else None, "missing_reasons": dict(missing),
    }


def summarize(rows):
    if not rows:
        raise ValueError("no scores")
    levels = sorted({row["difficulty"] for row in rows if row["difficulty"]})
    submitted = sum(row["submitted"] for row in rows)
    executed = sum(row["execution_status"] == "ok" for row in rows)
    return {
        "total": len(rows),
        "metrics": {key: _accuracy(rows, key) for key in rows[0]["metrics"]},
        "ex_by_difficulty": {
            level: _accuracy([row for row in rows if row["difficulty"] == level], "ex") for level in levels
        },
        "submit_rate": submitted / len(rows),
        "execution_ok_per_submission": executed / submitted if submitted else None,
        "mean_assistant_tokens": sum(row["tokens"]["assistant"] for row in rows) / len(rows),
        "mean_tool_calls": sum(row["tool_calls"] for row in rows) / len(rows),
    }
