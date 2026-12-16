"""Пересчитывает метрики и сохраняет происхождение вторичного ревью."""

import argparse
import json
from pathlib import Path

from scripts.summarize import summarize


def refresh(folder: Path) -> dict:
    result = summarize(folder)
    audit_path = folder / "assistant-audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        result["assistant_audited"] = len(audit)
        if not result["human_audited"] and result["evaluation_method"] != "manual":
            result["evaluation_method"] = "llm_with_assistant_review"
    result["formal_human_requirement_met"] = result["human_audit_complete"]
    (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        result = refresh(folder)
        print(folder, result["scenarios"])


if __name__ == "__main__":
    main()
