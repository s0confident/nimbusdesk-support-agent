import asyncio
import json
import os
from uuid import uuid4

import httpx

from scripts.common import checked, headers, send_message


async def main() -> None:
    user = os.getenv("ND_USER", "alice")
    auth = headers(user)
    async with httpx.AsyncClient(
        base_url=os.getenv("ND_APP_URL", "http://127.0.0.1:8000"), timeout=120
    ) as client:
        conversation = await checked(client, "POST", "/conversations", headers=auth)
        cid = conversation["conversation_id"]
        print(f"Диалог {cid}. /new, /remember ключ текст, /forget ключ, /confirm ID HASH, /quit")
        while True:
            text = await asyncio.to_thread(input, "> ")
            if text == "/quit":
                break
            if text == "/new":
                cid = (await checked(client, "POST", "/conversations", headers=auth))["conversation_id"]
                print(cid)
            elif text.startswith("/remember "):
                _, key, value = text.split(" ", 2)
                print(await checked(client, "PUT", "/memories/" + key, headers=auth, json={"value": value}))
            elif text.startswith("/forget "):
                print(await checked(client, "DELETE", "/memories/" + text.split(" ", 1)[1], headers=auth))
            elif text.startswith("/confirm "):
                _, proposal_id, content_hash = text.split()
                print(
                    await checked(
                        client,
                        "POST",
                        "/confirm",
                        headers=auth,
                        json={
                            "proposal_id": proposal_id,
                            "content_hash": content_hash,
                            "idempotency_key": str(uuid4()),
                        },
                    )
                )
            elif text.strip():
                try:
                    result = await send_message(client, auth, cid, text, display=True)
                    print(
                        json.dumps(
                            {key: result["run"][key] for key in ("request_id", "state", "measurements")},
                            ensure_ascii=False,
                        )
                    )
                except httpx.HTTPError as error:
                    print("Ошибка запроса: " + type(error).__name__)


if __name__ == "__main__":
    asyncio.run(main())
