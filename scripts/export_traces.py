import argparse
import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx

from scripts.common import checked, headers, output_directory, save


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    target = output_directory("traces")
    for case_id, title in (
        ("eval-01", "ordinary"),
        ("eval-08", "multiple-tools"),
        ("eval-17", "write-recovery"),
    ):
        result = json.loads((args.folder / f"{case_id}-1.json").read_text())
        if title == "write-recovery":
            run = next(
                (step["confirmation_run"] for step in result["steps"] if "confirmation_run" in step), None
            )
        else:
            run = next((step["run"] for step in result["steps"] if "run" in step), None)
        if not run:
            raise ValueError("Отсутствует необходимая трасса: " + title)
        save(target / (title + ".json"), {"scenario": case_id, "source": "real_llm_and_http", "run": run})
    namespace = "cancel-" + uuid4().hex
    auth = headers("alice", namespace)
    async with httpx.AsyncClient(
        base_url=os.getenv("ND_APP_URL", "http://127.0.0.1:8000"), timeout=120
    ) as client:
        await checked(client, "POST", "/admin/seed", headers=auth)
        cid = (await checked(client, "POST", "/conversations", headers=auth))["conversation_id"]
        request_id, event = None, ""
        async with client.stream(
            "POST",
            "/messages",
            headers=auth,
            json={
                "conversation_id": cid,
                "text": "Подробно объясни ограничения размеров файлов и восстановления удалённых данных для всех тарифов.",
                "idempotency_key": str(uuid4()),
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                if line.startswith("data:"):
                    data = json.loads(line[5:])
                    if event == "accepted":
                        request_id = data["request_id"]
                    if event == "text" and data["delta"].strip():
                        break
        for _ in range(100):
            run = await checked(client, "GET", "/requests/" + request_id, headers=auth)
            if run["state"] != "running":
                break
            await asyncio.sleep(0.1)
        if run["state"] != "cancelled":
            raise ValueError("Запрос не завершился отменой; требуется отдельный разбор")
        save(target / "cancelled.json", {"source": "real_client_disconnect", "run": run})
    print(target)


if __name__ == "__main__":
    asyncio.run(main())
