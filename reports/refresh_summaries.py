"""Пересчитывает метрики и сохраняет происхождение вторичного ревью."""

import argparse
import json
from pathlib import Path

from scripts.summarize import summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        result = summarize(folder)
        audit_path = folder / "assistant-audit.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            result.update(
                evaluation_method="llm_with_assistant_review",
                assistant_audited=len(audit),
                human_audited=0,
                human_audit_complete=False,
                formal_human_requirement_met=False,
            )
        (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(folder, result["scenarios"])


if __name__ == "__main__":
    main()
