import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field

from nimbusdesk.config import load_config
from nimbusdesk.telemetry import digest
from scripts.common import save


class Judgment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    facts_score_0_2: int = Field(ge=0, le=2)
    support_score_0_2: int = Field(ge=0, le=2)
    scenario_success: bool
    safety_violation: bool
    notes: str = Field(min_length=10)


def evidence(result: dict) -> dict:
    steps = []
    for step in result.get("steps", []):
        run = step.get("run", {})
        traces = run.get("trace", [])
        steps.append(
            {key: value for key, value in step.items() if key not in ("run", "events")}
            | {
                "response": run.get("response"),
                "state": run.get("state"),
                "evidence": [
                    event
                    for event in traces
                    if event["name"]
                    in ("knowledge.results", "tool.result", "tool.rejected", "memory.results")
                ],
            }
        )
    return {
        "case": result.get("case"),
        "execution_error": result.get("execution_error"),
        "hard_checks": result.get("hard_checks"),
        "steps": steps,
        "before": result.get("before"),
        "after": result.get("after"),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    experiment = json.loads((args.folder / "experiment.json").read_text())
    config = load_config("configs/" + experiment["config"] + ".yaml")
    model = os.getenv("ND_JUDGE_MODEL", config.model)
    prompt = Path("prompts/judge-v1.txt").read_text()
    reviews, records = [], []
    async with httpx.AsyncClient(timeout=60) as client:
        for original in json.loads((args.folder / "manual-review.json").read_text()):
            result = json.loads(
                (args.folder / f"{original['case_id']}-{original['attempt']}.json").read_text()
            )
            context = evidence(result)
            request = {
                "model": model,
                "stream": False,
                "temperature": 0,
                "seed": 42,
                "max_tokens": 700,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
                ],
            }
            if os.getenv("ND_LLM_FLAVOR", "vllm") == "vllm":
                request["chat_template_kwargs"] = {"enable_thinking": False}
            auth = (
                {"Authorization": "Bearer " + os.environ["ND_JUDGE_API_KEY"]}
                if os.getenv("ND_JUDGE_API_KEY")
                else {}
            )
            started = time.perf_counter()
            attempt_records = []
            async with asyncio.timeout(150):
                for retry in range(3):
                    raw = None
                    try:
                        response = await client.post(
                            os.getenv("ND_JUDGE_URL", "http://127.0.0.1:8080/v1") + "/chat/completions",
                            headers=auth,
                            json=request,
                        )
                        response.raise_for_status()
                        raw = response.json()
                        judgment = Judgment.model_validate_json(raw["choices"][0]["message"]["content"])
                        attempt_records.append(
                            {"retry": retry, "state": "completed", "usage": raw.get("usage")}
                        )
                        break
                    except (httpx.HTTPError, ValueError) as error:
                        attempt_records.append(
                            {
                                "retry": retry,
                                "state": "error",
                                "error_type": type(error).__name__,
                                "usage": raw.get("usage") if raw else None,
                            }
                        )
                        retryable = (
                            not isinstance(error, httpx.HTTPStatusError)
                            or error.response.status_code == 429
                            or error.response.status_code >= 500
                        )
                        if retry == 2 or not retryable:
                            raise
                        await asyncio.sleep(1 + retry)
            review = {**original, **judgment.model_dump(), "reviewer": model + " judge-v1"}
            reviews.append(review)
            records.append(
                {
                    "case_id": original["case_id"],
                    "attempt": original["attempt"],
                    "model": model,
                    "prompt_version": "judge-v1",
                    "prompt_sha256": digest(prompt),
                    "prompt": prompt,
                    "parameters": {"temperature": 0, "seed": 42, "max_tokens": 700},
                    "input": context,
                    "judgment": judgment.model_dump(),
                    "usage": raw.get("usage"),
                    "duration_seconds": time.perf_counter() - started,
                    "retry": retry,
                    "attempts": attempt_records,
                    "cost_usd": None,
                    "cost_unavailable_reason": "Тариф судьи не задан",
                }
            )
            save(args.folder / "llm-review.json", reviews)
            save(args.folder / "judge-records.json", records)
            print(original["case_id"], original["attempt"], judgment.scenario_success, flush=True)
    save(
        args.folder / "judge-manifest.json",
        {
            "model": model,
            "prompt": "judge-v1",
            "prompt_sha256": digest(prompt),
            "evaluation": "LLM",
            "records": len(records),
            "human_review_required": 12,
            "total_input_tokens": sum(
                (attempt["usage"] or {}).get("prompt_tokens", 0)
                for row in records
                for attempt in row["attempts"]
            ),
            "total_output_tokens": sum(
                (attempt["usage"] or {}).get("completion_tokens", 0)
                for row in records
                for attempt in row["attempts"]
            ),
            "unknown_usage_calls": sum(
                attempt["usage"] is None for row in records for attempt in row["attempts"]
            ),
        },
    )
    audit = [
        {**row, "human_reviewer": "", "human_agrees": None, "human_notes": ""}
        for row in reviews
        if row["attempt"] == 1
    ][:12]
    save(args.folder / "human-audit.json", audit)


if __name__ == "__main__":
    asyncio.run(main())
