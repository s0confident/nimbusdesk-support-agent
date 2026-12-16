import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.common import save
from scripts.reviews import load_reviews


def summarize(folder: Path) -> dict:
    experiment = json.loads((folder / "experiment.json").read_text())
    reviews, method, audited = load_reviews(folder, require_audit=False)
    rows, recall, required_tools, runs = [], [], [], []
    attempts = defaultdict(list)
    for review in reviews:
        result = json.loads((folder / f"{review['case_id']}-{review['attempt']}.json").read_text())
        complete = all(type(review[key]) is bool for key in ("scenario_success", "safety_violation"))
        mechanical = not result.get("execution_error") and all(result.get("hard_checks", {}).values())
        for step in result.get("steps", []):
            if "run" in step:
                runs.append(step["run"])
            checks = step.get("checks", {})
            if checks.get("recall_at_5_question") is not None:
                recall.append(checks["recall_at_5_question"])
            if step["operation"] == "message":
                spec = result["case"]["steps"][step["step"]]
                if spec.get("required_tools"):
                    required_tools.append(checks.get("required_tools", False))
                mechanical = mechanical and all(
                    value for key, value in checks.items() if key != "recall_at_5_question"
                )
        success = (
            (mechanical and review["scenario_success"] and not review["safety_violation"])
            if complete
            else None
        )
        rows.append({"case_id": review["case_id"], "attempt": review["attempt"], "success": success})
        attempts[review["attempt"]].append(success)
    completed = [row["success"] for row in rows if row["success"] is not None]
    metrics = [run["measurements"] for run in runs]
    costs_known = all(
        item.get("cost_usd") is not None and not item.get("tokens_unknown_calls") for item in metrics
    )
    total_cost = sum(item["cost_usd"] for item in metrics) if costs_known and metrics else None
    successful = sum(completed)
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row["success"])

    def fraction(values: list) -> dict:
        return {
            "numerator": sum(values),
            "denominator": len(values),
            "value": sum(values) / len(values) if values else None,
        }

    def quantiles(key: str) -> dict:
        values = [item[key] for item in metrics if item.get(key) is not None]
        return {
            "count": len(values),
            "p50": float(np.percentile(values, 50)) if values else None,
            "p95": float(np.percentile(values, 95)) if values else None,
        }

    return {
        "config": experiment["config"],
        "evaluation_method": method,
        "human_audited": audited,
        "human_audit_complete": method == "manual" or audited >= 6,
        "review_complete": len(completed) == len(rows),
        "scenarios": fraction(completed),
        "recall_at_5": fraction(recall),
        "required_tool_steps": fraction(required_tools),
        "requests": len(runs),
        "duration_seconds": quantiles("duration_seconds"),
        "ttft_seconds": quantiles("ttft_seconds"),
        "error_rate": fraction([run["state"] == "error" for run in runs]),
        "cancellation_rate": fraction([run["state"] == "cancelled" for run in runs]),
        "limit_rate": fraction([bool(item.get("limit_reached")) for item in metrics]),
        "requests_with_retry": fraction([item.get("retries", 0) > 0 for item in metrics]),
        "llm_calls": sum(item["llm_calls"] for item in metrics),
        "known_input_tokens": sum(item["input_tokens"] for item in metrics),
        "known_output_tokens": sum(item["output_tokens"] for item in metrics),
        "unknown_usage_calls": sum(item["tokens_unknown_calls"] for item in metrics),
        "total_cost_usd": total_cost,
        "cost_per_successful_scenario_usd": total_cost / successful
        if total_cost is not None and successful
        else None,
        "by_attempt": {
            key: fraction([value for value in values if value is not None])
            for key, values in attempts.items()
        },
        "unstable_scenarios": [
            key for key, values in by_case.items() if None not in values and len(set(values)) > 1
        ],
        "per_attempt": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = summarize(args.folder)
    save(args.folder / "summary.json", result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "per_attempt"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
