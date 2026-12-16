"""Проверяет источники из трасс по неизменённому исходному корпусу."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    documents = [json.loads(line) for line in Path("data/knowledge.jsonl").read_text().splitlines()]
    corpus = {(row["document_id"], row["version"]): row for row in documents}
    identities = {
        row["user_id"]: row for row in json.loads(Path("data/service_state.json").read_text())["identities"]
    }
    report = {}
    for folder in args.folders:
        observed, stale, denied, questions, hits, expected, found = 0, [], [], 0, 0, 0, 0
        misses = []
        for path in sorted(folder.glob("*.json")):
            if not path.name.startswith(("eval-", "own-")):
                continue
            result = json.loads(path.read_text())
            for step in result.get("steps", []):
                if "run" not in step:
                    continue
                spec = result["case"]["steps"][step["step"]]
                identity = identities[spec["user_id"]]
                searches = [
                    event["data"]["chunks"]
                    for event in step["run"]["trace"]
                    if event["name"] == "knowledge.results"
                ]
                for chunks in searches:
                    for chunk in chunks:
                        observed += 1
                        doc = corpus[(chunk["document_id"], chunk["version"])]
                        if doc["status"] != "current":
                            stale.append({"case": path.name, "source": chunk["document_id"]})
                        if doc["scope"] != "public" and (
                            doc["tenant_id"] != identity["tenant_id"]
                            or (doc["scope"] == "operator" and identity["role"] != "operator")
                        ):
                            denied.append({"case": path.name, "source": chunk["document_id"]})
                required = set(spec.get("expected_sources", []))
                if required:
                    questions += 1
                    first = {chunk["document_id"] for chunk in searches[0]} if searches else set()
                    hits += required <= first
                    expected += len(required)
                    found += len(required & first)
                    if not required <= first:
                        misses.append(
                            {
                                "case": path.name,
                                "step": step["step"],
                                "missing": sorted(required - first),
                                "first_top_5": sorted(first),
                            }
                        )
        report[folder.name] = {
            "observed_chunks": observed,
            "stale_chunks": stale,
            "access_violations": denied,
            "question_recall_at_5": {"hits": hits, "total": questions},
            "document_recall_at_5": {"hits": found, "total": expected},
            "misses": misses,
        }
    Path("reports/retrieval-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
