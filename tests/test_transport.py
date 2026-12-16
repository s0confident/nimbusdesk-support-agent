import asyncio
import json
import socket

import httpx
import uvicorn

from nimbusdesk.db import Run
from tests.conftest import completion
from tests.test_contracts import conversation


class SlowProvider(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        await asyncio.sleep(10)
        yield b"data: [DONE]\n\n"


async def test_network_disconnect_cancels_provider_and_preserves_state(system):
    cid = await conversation(system)
    system["replies"].extend([completion("FINAL"), httpx.Response(200, stream=SlowProvider())])
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(system["app"], lifespan="off", log_level="error"))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.01)
        else:
            raise RuntimeError("HTTP-сервер не запустился")
        request_id = None
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            async with client.stream(
                "POST",
                "/messages",
                headers=system["headers"](),
                json={"conversation_id": cid, "text": "Привет", "idempotency_key": "disconnect"},
            ) as response:
                event = ""
                async for line in response.aiter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    if event == "accepted" and line.startswith("data:"):
                        request_id = json.loads(line[5:])["request_id"]
                    if event == "text" and line.startswith("data:"):
                        break
        for _ in range(100):
            async with system["db"].sessions() as session:
                row = await session.get(Run, request_id)
                if row.state == "cancelled":
                    break
            await asyncio.sleep(0.02)
        assert row.state == "cancelled"
        assert row.id not in system["app"].state.agent.active
        assert len(system["calls"]) == 2
    finally:
        server.should_exit = True
        await task
