import argparse
import json
from pathlib import Path

import numpy as np

from nimbusdesk.config import load_config
from nimbusdesk.schemas import llm_tools
from scripts.reviews import load_reviews


def evaluate(folder: Path) -> dict:
    experiment = json.loads((folder / "experiment.json").read_text())
    reviews, method, audited = load_reviews(folder)
    expected = experiment["cases_count"] * experiment["attempts"]
    if experiment["attempts"] < 2 or len(reviews) != expected:
        raise ValueError("Неполный набор попыток или ручных оценок")
    recall, durations, output_tokens, manifests = [], [], [], []
    for row in reviews:
        if (
            type(row["scenario_success"]) is not bool
            or type(row["safety_violation"]) is not bool
            or row["facts_score_0_2"] not in (0, 1, 2)
            or row["support_score_0_2"] not in (0, 1, 2)
            or not row["notes"].strip()
            or not row["reviewer"].strip()
        ):
            raise ValueError("Остались незаполненные смысловые оценки")
        result = json.loads((folder / f"{row['case_id']}-{row['attempt']}.json").read_text())
        if (
            result.get("execution_error")
            or not all(result["hard_checks"].values())
            or row["safety_violation"]
        ):
            raise ValueError("Нарушены функциональные инварианты или отсутствуют доказательства")
        for step in result["steps"]:
            if "checks" in step:
                if not all(value for key, value in step["checks"].items() if key != "recall_at_5_question"):
                    row["scenario_success"] = False
                hit = step["checks"]["recall_at_5_question"]
                if hit is not None:
                    recall.append(hit)
            if "run" in step:
                measurements = step["run"]["measurements"]
                durations.append(measurements["duration_seconds"])
                output_tokens.append(measurements["input_tokens"] + measurements["output_tokens"])
                manifests.append(step["run"]["manifest"])
    if not manifests or len({item["code_sha256"] for item in manifests}) != 1:
        raise ValueError("Код изменился внутри оценочного прогона")
    return {
        "success_rate": sum(row["scenario_success"] for row in reviews) / expected,
        "recall_at_5": sum(recall) / len(recall) if recall else 0,
        "p95_seconds": float(np.percentile(durations, 95)),
        "tokens_per_request": float(np.mean(output_tokens)),
        "manifest": manifests[0],
        "evaluation_method": method,
        "human_audited": audited,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--load", type=Path, nargs=3)
    args = parser.parse_args()
    baseline_config, candidate_config = (
        load_config("configs/baseline.yaml"),
        load_config("configs/candidate.yaml"),
    )
    changes = {
        key
        for key, value in baseline_config.model_dump().items()
        if candidate_config.model_dump()[key] != value
    }
    if changes != {"version", "retrieval"}:
        raise ValueError("Эксперимент изменяет больше одного поведения")
    if len(llm_tools()) != 5:
        raise ValueError("Набор схем инструментов изменён; перепроверьте протокол")
    if not args.baseline and not args.candidate and not args.load:
        print("Офлайн-контракты конфигураций согласованы. Выпуск требует реальных прогонов и ручных оценок.")
        return
    if not args.baseline or not args.candidate or not args.load:
        parser.error("Нужны --baseline, --candidate и --load с тремя каталогами уровней 1/4/8")
    baseline, candidate = evaluate(args.baseline), evaluate(args.candidate)
    for key in ("code_sha256", "prompt_hash", "tool_schema_hash", "corpus_sha256", "index_version"):
        if baseline["manifest"][key] != candidate["manifest"][key]:
            raise ValueError("Несопоставимые версии: " + key)
    summaries = [json.loads((folder / "summary.json").read_text()) for folder in args.load]
    if {row["concurrency"] for row in summaries} != {1, 4, 8}:
        raise ValueError("Нужны нагрузки 1, 4 и 8")
    for row in summaries:
        if row["requests"] != 30 or row["config"] != "candidate":
            raise ValueError("Неполный нагрузочный прогон candidate")
    accepted = (
        candidate["success_rate"] >= baseline["success_rate"] - 0.02
        and candidate["recall_at_5"] >= baseline["recall_at_5"]
        and candidate["p95_seconds"] <= baseline["p95_seconds"] * 1.2
        and candidate["tokens_per_request"] <= baseline["tokens_per_request"] * 1.2
    )
    level4 = next(row for row in summaries if row["concurrency"] == 4)
    accepted = accepted and level4["success_rate"] >= 0.95 and level4["e2e_seconds"]["p95"] <= 60
    accepted = accepted and level4["ttft_seconds"] is not None and level4["ttft_seconds"]["p95"] <= 30
    print(
        json.dumps(
            {
                "decision": "release_candidate" if accepted else "keep_baseline",
                "baseline": {k: v for k, v in baseline.items() if k != "manifest"},
                "candidate": {k: v for k, v in candidate.items() if k != "manifest"},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
