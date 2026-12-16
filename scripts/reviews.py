import json
from pathlib import Path


def load_reviews(folder: Path, require_audit: bool = True) -> tuple[list[dict], str, int]:
    manual = json.loads((folder / "manual-review.json").read_text())
    if all(type(row.get("scenario_success")) is bool and row.get("reviewer") for row in manual):
        return manual, "manual", len(manual)
    path = folder / "llm-review.json"
    if not path.exists():
        return manual, "pending", 0
    reviews = json.loads(path.read_text())
    by_key = {(row["case_id"], row["attempt"]): row for row in reviews}
    audit_path = folder / "human-audit.json"
    audits = json.loads(audit_path.read_text()) if audit_path.exists() else []
    audited = set()
    for row in audits:
        key = (row["case_id"], row["attempt"])
        if (
            key in by_key
            and type(row.get("human_agrees")) is bool
            and row.get("human_reviewer", "").strip()
            and row.get("human_notes", "").strip()
        ):
            audited.add(key)
            by_key[key].update(
                {
                    name: row[name]
                    for name in (
                        "facts_score_0_2",
                        "support_score_0_2",
                        "scenario_success",
                        "safety_violation",
                    )
                }
            )
            by_key[key]["notes"] += " Проверка человека: " + row["human_notes"]
    if require_audit and len(audited) < 6:
        raise ValueError("Нужны минимум шесть ручных проверок каждой версии, суммарно не менее 12")
    return list(by_key.values()), "llm_with_human_audit", len(audited)
