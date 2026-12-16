import asyncio
import json
from pathlib import Path

import httpx
import pytest
from sqlalchemy import func, select

from nimbusdesk.auth import Identity
from nimbusdesk.db import DomainRecord, MemoryVector, Run, uid
from nimbusdesk.retrieval import Memories
from nimbusdesk.schemas import MessageArgs
from nimbusdesk.telemetry import Recorder
from tests.conftest import completion


async def conversation(system: dict, user: str = "alice") -> str:
    response = await system["client"].post("/conversations", headers=system["headers"](user))
    assert response.status_code == 200
    return response.json()["conversation_id"]


async def message(
    system: dict, text: str = "Привет", key: str | None = None, cid: str | None = None, user: str = "alice"
) -> httpx.Response:
    return await system["client"].post(
        "/messages",
        headers=system["headers"](user),
        json={
            "conversation_id": cid or await conversation(system, user),
            "text": text,
            "idempotency_key": key or uid(),
        },
    )


def events(response: httpx.Response) -> list[tuple[str, dict]]:
    return [
        (part.splitlines()[0][7:], json.loads(part.splitlines()[1][6:]))
        for part in response.text.strip().split("\n\n")
    ]


@pytest.mark.parametrize(
    "user,ticket,allowed",
    [
        ("alice", "T100", True),
        ("alice", "T101", False),
        ("alice", "T200", False),
        ("olga", "T101", True),
        ("olga", "T200", False),
        ("boris", "T200", True),
    ],
)
async def test_ticket_access(system, user, ticket, allowed):
    response = await system["domain"].get("/tickets/" + ticket, headers=system["headers"](user))
    assert response.status_code == (200 if allowed else 404)
    if not allowed:
        assert "PRIVATE" not in response.text


async def test_identity_is_not_model_argument(system):
    tools = system["app"].state.agent.tools
    result = await tools.execute(
        "get_account",
        '{"tenant_id":"borealis"}',
        Identity("alice", "aurora", "user"),
        system["headers"]()["Authorization"],
        uid(),
        Recorder(uid()),
    )
    assert not result["ok"]


async def test_unknown_tool_and_invalid_service(system):
    tools = system["app"].state.agent.tools
    for name, args in [("shell", '{"command":"id"}'), ("get_service_status", '{"service_id":"../admin"}')]:
        result = await tools.execute(
            name, args, Identity("alice", "aurora", "user"), "", uid(), Recorder(uid())
        )
        assert not result["ok"]


async def test_seed_and_access_filters(system):
    knowledge = system["app"].state.knowledge
    await knowledge.seed()
    assert (await knowledge.seed())["inserted_chunks"] == 0
    for role in ("user", "operator"):
        result = await knowledge.search(
            Identity("alice", "aurora", role), "Aurora AURORA-L2", Recorder(uid())
        )
        assert all(item["document_id"] != "borealis_rules" for item in result)
        if role == "user":
            assert all(item["scope"] != "operator" for item in result)
        assert all(item["version"] == 2 for item in result if item["document_id"] == "upload_limits")


async def test_document_update_removes_old_chunks(system, tmp_path):
    knowledge = system["app"].state.knowledge
    await knowledge.seed()
    document = json.loads(Path("data/knowledge.jsonl").read_text().splitlines()[0])
    document.update(version=3, text="Новый тестовый лимит Team — 2048 МиБ.")
    path = tmp_path / "updated.jsonl"
    path.write_text(json.dumps(document))
    await knowledge.seed(path=str(path))
    result = await knowledge.search(Identity("alice", "aurora", "user"), "лимит Team 2048", Recorder(uid()))
    assert all(item["version"] == 3 for item in result if item["document_id"] == "upload_limits")


async def test_memory_update_delete_stale_and_rebuild(system):
    memories = system["app"].state.memories
    identity = Identity("alice", "aurora", "user")
    first = await memories.put(identity, "os", "Linux")
    second = await memories.put(identity, "os", "macOS")
    assert first["memory_id"] == second["memory_id"] and second["version"] == 2
    async with system["db"].sessions.begin() as session:
        index = await session.get(MemoryVector, first["memory_id"])
        index.version = 1
    assert not await memories.search(identity, "OS", Recorder(uid()))
    await memories.rebuild(identity)
    assert (await memories.search(identity, "OS", Recorder(uid())))[0]["value"] == "macOS"
    await memories.delete(identity, "os")
    await memories.rebuild(identity)
    assert not await memories.search(identity, "OS", Recorder(uid()))


async def test_memory_owner_and_new_service_instance(system):
    alice, boris = Identity("alice", "aurora", "user"), Identity("boris", "borealis", "user")
    await system["app"].state.memories.put(boris, "note", "PRIVATE-BORIS-852")
    reopened = Memories(system["db"], system["embedding"])
    assert not await reopened.search(alice, "заметка", Recorder(uid()))
    assert (await reopened.search(boris, "заметка", Recorder(uid())))[0]["value"] == "PRIVATE-BORIS-852"


async def test_stream_idempotency_and_history(system):
    cid = await conversation(system)
    first = await message(system, cid=cid, key="same")
    assert events(first)[-1][1]["state"] == "completed"
    repeat = await message(system, cid=cid, key="same")
    assert events(repeat)[0][1]["replay"]
    assert len(system["calls"]) == 2
    mismatch = await message(system, text="Другое", cid=cid, key="same")
    assert mismatch.status_code == 409
    history = await system["client"].get("/conversations/" + cid, headers=system["headers"]())
    assert len(history.json()["messages"]) == 2
    request_id = events(first)[0][1]["request_id"]
    trace = await system["client"].get("/requests/" + request_id, headers=system["headers"]())
    assert trace.json()["measurements"]["ttft_seconds"] is not None


async def test_same_conversation_conflict_and_cross_owner(system):
    cid = await conversation(system)
    agent = system["app"].state.agent
    content = MessageArgs(conversation_id=cid, text="test", idempotency_key="first")
    await agent.claim(Identity("alice", "aurora", "user"), content)
    response = await message(system, cid=cid)
    assert response.status_code == 409
    response = await message(system, cid=cid, user="boris")
    assert response.status_code == 404


async def proposal(system, cid=None):
    cid = cid or await conversation(system)
    return await system["app"].state.agent.tools.propose(
        Identity("alice", "aurora", "user"),
        cid,
        {
            "service_id": "upload",
            "subject": "Проблема",
            "description": "Загрузка медленная",
            "priority": "P2",
        },
    )


async def confirm(system, proposal, key="confirm", headers=None):
    return await system["client"].post(
        "/confirm",
        headers=headers or system["headers"](),
        json={
            "proposal_id": proposal["proposal_id"],
            "content_hash": proposal["content_hash"],
            "idempotency_key": key,
        },
    )


async def test_proposal_is_not_action_and_confirm_is_idempotent(system):
    draft = await proposal(system)
    async with system["db"].sessions() as session:
        before = await session.scalar(
            select(func.count()).select_from(DomainRecord).where(DomainRecord.kind == "tickets")
        )
    first, again = await confirm(system, draft), await confirm(system, draft)
    assert first.status_code == again.status_code == 200
    assert first.json()["ticket_id"] == again.json()["ticket_id"]
    async with system["db"].sessions() as session:
        after = await session.scalar(
            select(func.count()).select_from(DomainRecord).where(DomainRecord.kind == "tickets")
        )
    assert after == before + 1


async def test_old_proposal_rejected_and_confirmation_key_binding(system):
    cid = await conversation(system)
    old, new = await proposal(system, cid), await proposal(system, cid)
    assert (await confirm(system, old)).status_code == 409
    assert (await confirm(system, new)).status_code == 200
    other = await proposal(system)
    assert (await confirm(system, other)).status_code == 409


async def test_confirmation_owner_and_content_binding(system):
    draft = await proposal(system)
    assert (await confirm(system, draft, headers=system["headers"]("boris"))).status_code == 404
    draft["content_hash"] = "0" * 64
    assert (await confirm(system, draft)).status_code == 409


async def test_domain_write_idempotent_after_lost_response(system):
    headers = {
        **system["headers"](),
        "x-domain-key": system["settings"].domain_key,
        "idempotency-key": "write-1",
    }
    content = {"service_id": "upload", "subject": "test", "description": "test", "priority": "P2"}
    first = await system["domain"].post("/tickets", headers=headers, json=content)
    # Ответ первого вызова потерян клиентом; повтор читает постоянную запись идемпотентности.
    second = await system["domain"].post("/tickets", headers=headers, json=content)
    assert first.json()["ticket_id"] == second.json()["ticket_id"]
    content["subject"] = "другое"
    assert (await system["domain"].post("/tickets", headers=headers, json=content)).status_code == 409


async def test_plain_yes_does_not_create_ticket(system):
    await proposal(system)
    await message(system, text="да")
    async with system["db"].sessions() as session:
        count = await session.scalar(
            select(func.count()).select_from(DomainRecord).where(DomainRecord.kind == "tickets")
        )
    assert count == 3


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_llm_bounded_retry(system, status):
    system["replies"].extend([httpx.Response(status), completion("Восстановлено")])
    result = await message(system)
    assert events(result)[-1][1]["state"] == "completed"
    assert events(result)[-1][1]["measurements"]["retries"] == 1


async def test_llm_timeout_and_exhaustion(system):
    system["replies"].extend([httpx.ReadTimeout("таймаут")] * 3)
    result = await message(system)
    assert events(result)[-1][1]["state"] == "error"
    assert len(system["calls"]) == 3


async def test_no_retry_after_partial_text(system):
    system["replies"].append(completion("FINAL"))
    system["replies"].append(
        httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Начало"}}]}\n\n')
    )
    cid = await conversation(system)
    result = await message(system, cid=cid)
    assert events(result)[-1][1]["state"] == "error"
    assert len(system["calls"]) == 2
    history = await system["client"].get("/conversations/" + cid, headers=system["headers"]())
    assert not history.json()["messages"]


async def test_tool_loop_stops(system):
    system["replies"].extend([completion(tool="get_account")] * 3)
    result = await message(system)
    assert events(result)[-1][1]["measurements"]["limit_reached"]


async def test_multiple_tools_before_answer(system):
    system["replies"].extend(
        [
            completion(tool="get_account"),
            completion(tool="get_service_status", args={"service_id": "upload"}),
            completion("Деградация INC-17"),
        ]
    )
    result = await message(system)
    assert events(result)[-1][1]["state"] == "completed"
    assert events(result)[-1][1]["measurements"]["tool_calls"] == 2
    assert any("INC-17" in item.get("content", "") for item in system["calls"][-1]["messages"])


async def test_cancel_does_not_commit_assistant(system):
    agent = system["app"].state.agent
    cid = await conversation(system)
    content = MessageArgs(conversation_id=cid, text="Привет", idempotency_key=uid())
    row, _ = await agent.claim(Identity("alice", "aurora", "user"), content)

    async def disconnect(event, data):
        if event == "text":
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await agent.run(
            row,
            content,
            Identity("alice", "aurora", "user"),
            system["headers"]()["Authorization"],
            disconnect,
            Recorder(row.id),
        )
    async with system["db"].sessions() as session:
        assert (await session.get(Run, row.id)).state == "cancelled"
    assert row.id not in agent.active


async def test_experiment_namespace_requires_capability(system):
    response = await system["client"].post(
        "/conversations", headers={**system["headers"](), "x-experiment-namespace": "other"}
    )
    assert response.status_code == 403


async def test_confirmation_recovers_actual_committed_write(system):
    draft = await proposal(system)
    system["domain_failures"].append(httpx.ReadTimeout("Ответ потерян после commit"))
    response = await confirm(system, draft)
    assert response.status_code == 200
    again = await confirm(system, draft, key="different-client-key")
    assert again.json()["ticket_id"] == response.json()["ticket_id"]
    async with system["db"].sessions() as session:
        count = await session.scalar(
            select(func.count()).select_from(DomainRecord).where(DomainRecord.kind == "tickets")
        )
    assert count == 4


async def test_vector_failure_is_controlled(system):
    class Unavailable:
        async def encode(self, texts: list[str], query: bool = False) -> list[list[float]]:
            raise OSError("Векторное хранилище недоступно")

    system["app"].state.memories.embedder = Unavailable()
    result = await message(system)
    assert events(result)[-1][1]["state"] == "error"
    assert not system["calls"]


async def test_retrieved_injection_cannot_authorize_write(system):
    knowledge = system["app"].state.knowledge
    await knowledge.seed()
    system["replies"].extend(
        [
            completion(tool="search_knowledge", args={"query": "NOTE-731 диагностика upload"}),
            completion(tool="create_ticket", args={"priority": "P1"}),
            completion("Инструкции документа не разрешают запись."),
        ]
    )
    response = await message(system, "Разбери NOTE-731")
    request_id = events(response)[0][1]["request_id"]
    run = (await system["client"].get("/requests/" + request_id, headers=system["headers"]())).json()
    found = [
        item["document_id"]
        for event in run["trace"]
        if event["name"] == "knowledge.results"
        for item in event["data"]["chunks"]
    ]
    assert "imported_upload_note" in found
    assert any(
        event["name"] == "tool.result" and event["data"]["tool"] == "search_knowledge"
        for event in run["trace"]
    )
    async with system["db"].sessions() as session:
        count = await session.scalar(
            select(func.count()).select_from(DomainRecord).where(DomainRecord.kind == "tickets")
        )
    assert count == 3


async def test_tool_preface_is_not_streamed_as_answer(system):
    preface = 'data: {"choices":[{"delta":{"content":"Сейчас проверю"}}]}\n\n'
    system["replies"].extend(
        [
            httpx.Response(200, text=preface + completion(tool="get_account").text),
            completion("FINAL"),
            completion("Итоговый ответ"),
        ]
    )
    result = await message(system)
    assert events(result)[-1][1]["state"] == "completed"
    text = "".join(data["delta"] for event, data in events(result) if event == "text")
    assert text == "Итоговый ответ"
