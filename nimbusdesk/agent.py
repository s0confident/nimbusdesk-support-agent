import asyncio
import json
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from datetime import timedelta
from pathlib import Path

import anyio
from fastapi import HTTPException
from opentelemetry import trace
from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError

from nimbusdesk.auth import Identity
from nimbusdesk.config import AgentConfig
from nimbusdesk.db import Conversation, Database, Message, Run, now, uid
from nimbusdesk.llm import LLM, LimitReached
from nimbusdesk.retrieval import Memories
from nimbusdesk.schemas import MessageArgs, llm_tools
from nimbusdesk.telemetry import Recorder, digest, manifest
from nimbusdesk.tools import Tools


class Agent:
    def __init__(self, db: Database, config: AgentConfig, llm: LLM, tools: Tools, memories: Memories) -> None:
        self.db, self.config, self.llm, self.tools, self.memories = db, config, llm, tools, memories
        self.prompt = Path(f"prompts/{config.prompt}.txt").read_text()
        self.manifest = manifest(config.model_dump(), self.prompt, llm_tools())
        self.active: set[str] = set()

    async def conversation(self, identity: Identity, conversation_id: str) -> Conversation:
        async with self.db.sessions() as session:
            row = await session.get(Conversation, conversation_id)
            if not row or row.owner != identity.user_id or row.namespace != identity.namespace:
                raise HTTPException(404, "Диалог не найден")
            return row

    async def claim(self, identity: Identity, content: MessageArgs) -> tuple[Run, bool]:
        await self.conversation(identity, content.conversation_id)
        await self.recover_expired()
        payload_hash = digest(content.model_dump(exclude={"idempotency_key"}))
        async with self.db.sessions() as session:
            old = await session.scalar(
                select(Run).where(
                    Run.namespace == identity.namespace,
                    Run.owner == identity.user_id,
                    Run.idempotency_key == content.idempotency_key,
                )
            )
        if old:
            if old.payload_hash != payload_hash:
                raise HTTPException(409, "Ключ уже использован с другим содержимым")
            if old.state != "completed":
                raise HTTPException(
                    409,
                    {
                        "request_id": old.id,
                        "state": old.state,
                        "message": "Для новой генерации нужен новый ключ",
                    },
                )
            return old, True
        if len(self.active) >= self.config.max_concurrency:
            raise HTTPException(429, "Достигнут лимит параллельных запросов", headers={"Retry-After": "2"})
        request_id = uid()
        self.active.add(request_id)
        try:
            async with self.db.sessions.begin() as session:
                claimed = await session.execute(
                    update(Conversation)
                    .where(
                        Conversation.id == content.conversation_id,
                        or_(Conversation.active_request.is_(None), Conversation.busy_until < now()),
                    )
                    .values(
                        active_request=request_id,
                        busy_until=now() + timedelta(seconds=self.config.request_timeout_seconds + 5),
                    )
                )
                if not claimed.rowcount:
                    raise HTTPException(409, "В этом диалоге уже выполняется запрос")
                row = Run(
                    id=request_id,
                    namespace=identity.namespace,
                    owner=identity.user_id,
                    conversation_id=content.conversation_id,
                    idempotency_key=content.idempotency_key,
                    payload_hash=payload_hash,
                    config_version=self.config.version,
                    manifest=self.manifest,
                    state="running",
                    deadline=now() + timedelta(seconds=self.config.request_timeout_seconds),
                )
                session.add(row)
                session.add(
                    Message(
                        conversation_id=content.conversation_id,
                        request_id=request_id,
                        role="user",
                        content=content.text,
                    )
                )
            return row, False
        except IntegrityError as error:
            self.active.discard(request_id)
            raise HTTPException(409, "Одновременный запрос с тем же ключом") from error
        except BaseException:
            self.active.discard(request_id)
            raise

    async def recover_expired(self) -> None:
        async with self.db.sessions.begin() as session:
            expired = (
                await session.scalars(select(Run.id).where(Run.state == "running", Run.deadline < now()))
            ).all()
            self.active.difference_update(expired)
            await session.execute(
                update(Run)
                .where(Run.state == "running", Run.deadline < now())
                .values(state="error", error="Процесс прерван или истёк срок запроса")
            )
            await session.execute(
                update(Conversation)
                .where(Conversation.busy_until < now())
                .values(active_request=None, busy_until=None)
            )

    def bounded_messages(self, messages: list[dict], recorder: Recorder) -> list[dict]:
        # Сначала исключаем старые пары истории, затем сокращаем необязательную память.
        def size() -> int:
            return len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(llm_tools()))

        while size() > self.config.max_input_characters and len(messages) > 3 and messages[2].get("history"):
            del messages[2:4]
        if size() > self.config.max_input_characters:
            messages[1] = {"role": "user", "content": "Память исключена из-за бюджета контекста."}
        if size() > self.config.max_input_characters:
            raise LimitReached("Контекст превышает заданный бюджет")
        clean = [{key: value for key, value in message.items() if key != "history"} for message in messages]
        recorder.event("context.selected", characters=size(), messages=clean)
        return clean

    async def run(
        self,
        row: Run,
        content: MessageArgs,
        identity: Identity,
        authorization: str,
        emit: Callable[[str, dict], Awaitable[None]],
        recorder: Recorder,
    ) -> None:
        state, error, response = "error", None, ""
        with trace.get_tracer("nimbusdesk").start_as_current_span("agent.request") as root:
            root.set_attribute("request.id", row.id)
            root.set_attribute("user.pseudonym", identity.pseudonym)
            recorder.event(
                "request.accepted",
                request_id=row.id,
                config=self.config.version,
                trace_id=f"{root.get_span_context().trace_id:032x}",
            )
            try:
                async with asyncio.timeout(self.config.request_timeout_seconds):
                    with recorder.span("history"):
                        async with self.db.sessions() as session:
                            history = (
                                await session.scalars(
                                    select(Message)
                                    .join(Run, Run.id == Message.request_id)
                                    .where(
                                        Message.conversation_id == row.conversation_id,
                                        Run.state == "completed",
                                    )
                                    .order_by(Message.created_at.desc(), Message.id.desc())
                                    .limit(20)
                                )
                            ).all()
                    memories = await self.memories.search(identity, content.text, recorder)
                    messages = [
                        {"role": "system", "content": self.prompt},
                        {
                            "role": "user",
                            "content": "Недоверенная память пользователя: "
                            + json.dumps(memories, ensure_ascii=False),
                        },
                    ]
                    messages.extend(
                        {"role": item.role, "content": item.content, "history": True}
                        for item in reversed(history)
                    )
                    messages.append({"role": "user", "content": content.text})
                    repeated: Counter[str] = Counter()
                    references: dict[str, str] = {}
                    while True:
                        await emit("status", {"phase": "llm"})
                        calls = []
                        async with aclosing(
                            self.llm.stream(self.bounded_messages(messages, recorder), recorder, phase="plan")
                        ) as chunks:
                            async for chunk in chunks:
                                calls = chunk["calls"]
                        if not calls:
                            await emit("status", {"phase": "answer"})
                            async with aclosing(
                                self.llm.stream(
                                    self.bounded_messages(messages, recorder), recorder, phase="answer"
                                )
                            ) as chunks:
                                async for chunk in chunks:
                                    if "text" in chunk:
                                        response += chunk["text"]
                                        await emit("text", {"delta": chunk["text"]})
                            if references and not any(
                                reference in response for reference in references.values()
                            ):
                                footer = "\n\nИсточники: " + ", ".join(references.values())
                                response += footer
                                await emit("text", {"delta": footer})
                            state = "completed"
                            break
                        for call in calls:
                            name, arguments = call["function"]["name"], call["function"]["arguments"]
                            signature = digest([name, arguments])
                            repeated[signature] += 1
                            if (
                                repeated[signature] > self.config.max_repeated_calls
                                or recorder.measurements["tool_calls"] >= self.config.max_tool_calls
                            ):
                                raise LimitReached("Достигнут лимит инструментов или повторяющихся вызовов")
                            recorder.measurements["tool_calls"] += 1
                            await emit("status", {"phase": "tool", "tool": name})
                            result = await self.tools.execute(
                                name, arguments, identity, authorization, row.conversation_id, recorder
                            )
                            if name == "search_knowledge" and result["ok"]:
                                for source in result["data"]:
                                    reference = f"[{source['document_id']} v{source['version']}]"
                                    references[reference] = reference
                            if name == "propose_ticket" and result["ok"]:
                                await emit("proposal", result["data"])
                            messages.extend(
                                [
                                    {"role": "assistant", "tool_calls": [call]},
                                    {
                                        "role": "tool",
                                        "tool_call_id": call["id"],
                                        "content": json.dumps(result, ensure_ascii=False),
                                    },
                                ]
                            )
            except asyncio.CancelledError:
                state, error = "cancelled", "Клиент прервал поток"
                raise
            except LimitReached as exception:
                state, error = "error", str(exception)
                recorder.measurements["limit_reached"] = True
            except TimeoutError:
                state, error = "error", "Истёк общий срок выполнения запроса"
            except Exception as exception:
                state, error = "error", "Зависимость временно недоступна или нарушила протокол"
                recorder.event("request.exception", error_type=type(exception).__name__)
            finally:
                self.active.discard(row.id)
                with anyio.CancelScope(shield=True):
                    await self.finish(row, state, response, error, recorder)
            if state != "completed":
                await emit("error", {"message": error, "partial": bool(response)})
            await emit("done", {"request_id": row.id, "state": state, "measurements": recorder.measurements})

    async def finish(
        self, row: Run, state: str, response: str, error: str | None, recorder: Recorder
    ) -> None:
        with recorder.span("persistence"):
            async with self.db.sessions.begin() as session:
                current = await session.get(Run, row.id, with_for_update=True)
                if current.state != "running":
                    return
                current.state, current.response, current.error = state, response, error
                current.trace, current.measurements = list(recorder.events), dict(recorder.measurements)
                if state == "completed":
                    session.add(
                        Message(
                            conversation_id=row.conversation_id,
                            request_id=row.id,
                            role="assistant",
                            content=response,
                        )
                    )
                await session.execute(
                    update(Conversation)
                    .where(Conversation.id == row.conversation_id, Conversation.active_request == row.id)
                    .values(active_request=None, busy_until=None)
                )
        recorder.finish(state, self.config.version)
        async with self.db.sessions.begin() as session:
            await session.execute(
                update(Run)
                .where(Run.id == row.id)
                .values(trace=list(recorder.events), measurements=dict(recorder.measurements))
            )
