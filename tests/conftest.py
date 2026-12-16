import hashlib
import json
import secrets
from pathlib import Path

import httpx
import numpy as np
import pytest_asyncio

from nimbusdesk.api import create_app
from nimbusdesk.config import Settings
from nimbusdesk.db import Database
from nimbusdesk.domain import create_domain, seed_domain


class FakeEmbedding:
    async def encode(self, texts: list[str], query: bool = False) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = np.zeros(384)
            for word in text.lower().split():
                vector[int.from_bytes(hashlib.sha256(word.encode()).digest()[:2], "big") % 384] += 1
            vector /= max(float(np.linalg.norm(vector)), 1)
            vectors.append(vector.tolist())
        return vectors


def completion(
    text: str = "Здравствуйте!", tool: str | None = None, args: dict | None = None
) -> httpx.Response:
    delta = (
        {"content": text}
        if not tool
        else {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call-test",
                    "function": {"name": tool, "arguments": json.dumps(args or {})},
                }
            ]
        }
    )
    events = [
        {"choices": [{"delta": delta}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
    ]
    data = "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, text=data, headers={"content-type": "text/event-stream"})


@pytest_asyncio.fixture
async def system(tmp_path):
    source = json.loads(Path("data/service_state.json").read_text())
    tokens = {record["user_id"]: secrets.token_urlsafe(32) for record in source["identities"]}
    auth = {tokens[record["user_id"]]: record for record in source["identities"]}
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.sqlite",
        llm_url="http://llm/v1",
        llm_api_key="",
        domain_url="http://domain",
        auth_tokens=json.dumps(auth),
        config_path="configs/baseline.yaml",
        experiment_token=secrets.token_urlsafe(32),
        domain_key=secrets.token_urlsafe(32),
    )
    db = Database(settings.database_url)
    await db.initialize()
    await seed_domain(db)
    domain_app = create_domain(settings, db)
    domain = httpx.AsyncClient(transport=httpx.ASGITransport(app=domain_app), base_url="http://domain")
    replies = []
    calls = []
    domain_failures = []

    async def router(request: httpx.Request) -> httpx.Response:
        if request.url.host == "domain":
            response = await domain.request(
                request.method, request.url.path, headers=request.headers, content=await request.aread()
            )
            if request.method == "POST" and request.url.path == "/tickets" and domain_failures:
                raise domain_failures.pop(0)
            return response
        calls.append(json.loads(await request.aread()))
        if replies:
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return completion()

    transport = httpx.AsyncClient(transport=httpx.MockTransport(router))
    app = create_app(settings, db, FakeEmbedding(), transport)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app")

    def headers(user: str = "alice") -> dict:
        return {"Authorization": "Bearer " + tokens[user]}

    yield {
        "app": app,
        "client": client,
        "domain": domain,
        "db": db,
        "headers": headers,
        "replies": replies,
        "calls": calls,
        "settings": settings,
        "embedding": FakeEmbedding(),
        "domain_failures": domain_failures,
    }
    await client.aclose()
    await transport.aclose()
    await domain.aclose()
    await db.close()
