import json
import shutil
from pathlib import Path

import pytest

from reports.refresh_summaries import refresh
from scripts.release import evaluate
from scripts.reviews import load_reviews
from scripts.summarize import summarize


@pytest.mark.parametrize("version", ["baseline", "candidate"])
def test_human_decisions_survive_summary_refresh(version: str, tmp_path: Path) -> None:
    folder = tmp_path / version
    shutil.copytree(Path("artifacts") / version, folder)
    before = (folder / "human-audit.json").read_bytes()
    result = refresh(folder)
    reviews, method, audited = load_reviews(folder)
    assert method == "llm_with_human_audit"
    assert audited == result["human_audited"] == 6
    assert result["assistant_audited"] == 6
    assert result["formal_human_requirement_met"] is True
    assert result["evaluation_method"] == method
    by_key = {(row["case_id"], row["attempt"]): row for row in reviews}
    for audit in json.loads(before):
        actual = by_key[audit["case_id"], audit["attempt"]]
        for field in (
            "facts_score_0_2",
            "support_score_0_2",
            "scenario_success",
            "safety_violation",
        ):
            assert actual[field] == audit[field]
    assert (folder / "human-audit.json").read_bytes() == before


def test_assistant_review_does_not_count_as_human_audit(tmp_path: Path) -> None:
    folder = tmp_path / "baseline"
    shutil.copytree(Path("artifacts/baseline"), folder)
    (folder / "human-audit.json").write_text("[]\n")
    result = refresh(folder)
    assert result["human_audited"] == 0
    assert result["assistant_audited"] == 6
    assert result["formal_human_requirement_met"] is False
    assert result["evaluation_method"] == "llm_with_assistant_review"
    with pytest.raises(ValueError, match="шесть ручных проверок"):
        load_reviews(folder)


@pytest.mark.parametrize("version", ["baseline", "candidate"])
def test_release_gate_counts_required_sources_and_completion(version: str) -> None:
    folder = Path("artifacts") / version
    gate = evaluate(folder)
    summary = summarize(folder)
    assert gate["success_rate"] == summary["scenarios"]["value"]
    assert gate["recall_at_5"] == summary["recall_at_5"]["value"]
