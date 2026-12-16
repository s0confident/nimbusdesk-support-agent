import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx


def headers(user: str, namespace: str = "default") -> dict[str, str]:
    identities = json.loads(os.environ["ND_AUTH_TOKENS"])
    token = next(key for key, value in identities.items() if value["user_id"] == user)
    result = {"Authorization": "Bearer " + token}
    if namespace != "default":
        result.update(
            {"x-experiment-namespace": namespace, "x-experiment-token": os.environ["ND_EXPERIMENT_TOKEN"]}
        )
    return result


def output_directory(prefix: str) -> Path:
    path = Path("results") / (prefix + "-" + uuid4().hex[:12])
    path.mkdir(parents=True)
    (path / "started.json").write_text(json.dumps({"started_at": datetime.now(UTC).isoformat()}) + "\n")
    return path


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


async def checked(client: httpx.AsyncClient, method: str, path: str, **kwargs) -> dict:
    response = await client.request(method, path, **kwargs)
    response.raise_for_status()
    return response.json()


async def send_message(
    client: httpx.AsyncClient,
    auth: dict,
    conversation_id: str,
    text: str,
    key: str | None = None,
    display: bool = False,
) -> dict:
    started = time.perf_counter()
    events, first_text = [], None
    event_type = "message"
    async with client.stream(
        "POST",
        "/messages",
        headers=auth,
        json={"conversation_id": conversation_id, "text": text, "idempotency_key": key or str(uuid4())},
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                event_type = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                events.append({"event": event_type, "data": data})
                if event_type == "text":
                    if data["delta"].strip() and first_text is None:
                        first_text = time.perf_counter() - started
                    if display:
                        print(data["delta"], end="", flush=True)
                if event_type == "proposal" and display:
                    print("\nПредложение: " + json.dumps(data, ensure_ascii=False))
    if display:
        print()
    result = {
        "events": events,
        "client_duration_seconds": time.perf_counter() - started,
        "client_ttft_seconds": first_text,
    }
    accepted = next((item["data"] for item in events if item["event"] == "accepted"), None)
    if not accepted:
        raise RuntimeError("В потоке отсутствует идентификатор запроса")
    result["run"] = await checked(client, "GET", "/requests/" + accepted["request_id"], headers=auth)
    return result
