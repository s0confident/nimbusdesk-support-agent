import argparse
import asyncio
import json
import os
import time
from uuid import uuid4

import httpx
import numpy as np

from scripts.common import checked, headers, output_directory, save, send_message

MIX = [
    "Привет!",
    "Какой у нашей организации текущий тариф?",
    "Какой статус T100?",
    "Сколько дней хранится корзина на Team?",
    "Можно ли загрузить файл 1200 МиБ на Team?",
    "Есть ли сейчас проблема с загрузкой у нас?",
]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=["baseline", "candidate"])
    parser.add_argument("--concurrency", type=int, choices=[1, 4, 8], required=True)
    args = parser.parse_args()
    namespace = "load-" + uuid4().hex
    auth = headers("alice", namespace)
    folder = output_directory(f"load-{args.config}-c{args.concurrency}")
    semaphore = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(
        base_url=os.getenv("ND_APP_URL", "http://127.0.0.1:8000"), timeout=120
    ) as client:
        await checked(client, "POST", "/admin/seed", headers=auth)
        async with httpx.AsyncClient(
            base_url=os.getenv("ND_DOMAIN_EVAL_URL", "http://127.0.0.1:8001"), timeout=120
        ) as domain:
            await checked(domain, "POST", "/admin/seed", headers=auth)

        async def one(index: int, warmup: bool) -> dict:
            async with semaphore:
                try:
                    cid = (await checked(client, "POST", "/conversations", headers=auth))["conversation_id"]
                    result = await send_message(client, auth, cid, MIX[index % len(MIX)])
                    if not result["run"]["config"].startswith(args.config + "-"):
                        raise RuntimeError("В нагрузке использована другая версия конфигурации")
                    return {"index": index, "warmup": warmup, "text": MIX[index % len(MIX)], **result}
                except Exception as error:
                    return {
                        "index": index,
                        "warmup": warmup,
                        "error": type(error).__name__,
                        "http_status": error.response.status_code
                        if isinstance(error, httpx.HTTPStatusError)
                        else None,
                    }

        warmup = await asyncio.gather(*(one(index, True) for index in range(6)))
        started = time.perf_counter()
        rows = await asyncio.gather(*(one(index, False) for index in range(30)))
        elapsed = time.perf_counter() - started
    save(folder / "warmup.json", warmup)
    with (folder / "raw.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    successes = [row for row in rows if row.get("run", {}).get("state") == "completed"]
    durations = [row["client_duration_seconds"] for row in rows if "client_duration_seconds" in row]
    ttft = [row["client_ttft_seconds"] for row in rows if row.get("client_ttft_seconds") is not None]

    def percentiles(values: list[float]) -> dict | None:
        return (
            {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}
            if values
            else None
        )

    save(
        folder / "summary.json",
        {
            "config": args.config,
            "concurrency": args.concurrency,
            "requests": 30,
            "successes": len(successes),
            "success_rate": len(successes) / 30,
            "errors": 30 - len(successes),
            "wall_seconds": elapsed,
            "throughput_rps": 30 / elapsed,
            "successful_rps": len(successes) / elapsed,
            "e2e_seconds": percentiles(durations),
            "ttft_seconds": percentiles(ttft),
            "ttft_denominator": len(ttft),
            "mix": MIX,
            "warning": "p95 по 30 запросам имеет высокую неопределённость; ошибки без текста исключены из TTFT",
        },
    )
    print(folder)


if __name__ == "__main__":
    asyncio.run(main())
