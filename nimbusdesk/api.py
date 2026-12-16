import asyncio
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from nimbusdesk.agent import Agent
from nimbusdesk.auth import Auth
from nimbusdesk.config import Settings, load_config
from nimbusdesk.db import Chunk, Confirmation, Conversation, Database, Message, Proposal, Run, now, uid
from nimbusdesk.http_tools import DomainClient
from nimbusdesk.llm import LLM
from nimbusdesk.retrieval import Embedder, Knowledge, LocalEmbedder, Memories
from nimbusdesk.schemas import ConfirmArgs, MemoryArgs, MessageArgs
from nimbusdesk.telemetry import Recorder, configure_tracing, digest
from nimbusdesk.tools import Tools


def create_app(
    settings: Settings,
    database: Database | None = None,
    embedder: Embedder | None = None,
    client: httpx.AsyncClient | None = None,
) -> FastAPI:
    config = load_config(settings.config_path)
    db = database or Database(settings.database_url)
    auth = Auth(settings)
    embedding = embedder or LocalEmbedder(
        config.embedding_model, config.embedding_revision, settings.embedding_path
    )
    http = client or httpx.AsyncClient()
    knowledge = Knowledge(db, embedding, config)
    memories = Memories(db, embedding)
    domain = DomainClient(settings, config, http)
    tools = Tools(db, knowledge, domain)
    agent = Agent(db, config, LLM(settings, config, http), tools, memories)

    async def recover() -> None:
        while True:
            await agent.recover_expired()
            await asyncio.sleep(2)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await db.initialize()
        configure_tracing(settings.otel_url)
        task = asyncio.create_task(recover())
        yield
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        if client is None:
            await http.aclose()
        if database is None:
            await db.close()

    app = FastAPI(title="NimbusDesk support agent", version="0.1.0", lifespan=lifespan)
    app.state.agent, app.state.db, app.state.memories, app.state.knowledge = agent, db, memories, knowledge

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        return JSONResponse(
            {"code": f"HTTP_{error.status_code}", "message": error.detail},
            status_code=error.status_code,
            headers=error.headers,
        )

    @app.get("/health")
    async def health(llm: bool = False) -> Response:
        checks = {"app": "ok", "config": config.version, "llm": "not_checked"}
        status_code = 200
        try:
            async with db.sessions() as session:
                await session.execute(select(1))
            checks["database"] = "ok"
            vector = (await embedding.encode(["health"]))[0]
            checks["embeddings"] = "ok"
            async with db.sessions() as session:
                statement = select(Chunk).limit(1)
                if db.engine.dialect.name == "postgresql":
                    statement = select(Chunk.embedding.cosine_distance(vector)).limit(1)
                await session.execute(statement)
            checks["vector_store"] = "ok"
            response = await http.get(settings.domain_url + "/health", timeout=5)
            response.raise_for_status()
            checks["domain"] = "ok"
            if settings.otel_url:
                response = await http.get("http://jaeger:16686/", timeout=5)
                response.raise_for_status()
                checks["traces"] = "ok"
        except Exception as error:
            checks["dependencies"] = type(error).__name__
            status_code = 503
        if llm:
            try:
                headers = {"Authorization": "Bearer " + settings.llm_api_key} if settings.llm_api_key else {}
                response = await http.get(settings.llm_url + "/models", headers=headers, timeout=5)
                response.raise_for_status()
                checks["llm"] = "reachable_models_endpoint"
            except httpx.HTTPError:
                checks["llm"] = "unavailable"
        return JSONResponse(checks, status_code=status_code)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/conversations")
    async def create_conversation(request: Request) -> dict:
        identity = auth.authenticate(request)
        async with db.sessions.begin() as session:
            conversation = Conversation(namespace=identity.namespace, owner=identity.user_id)
            session.add(conversation)
            await session.flush()
            return {"conversation_id": conversation.id}

    @app.get("/conversations/{conversation_id}")
    async def get_conversation(request: Request, conversation_id: str) -> dict:
        identity = auth.authenticate(request)
        await agent.conversation(identity, conversation_id)
        async with db.sessions() as session:
            rows = (
                await session.scalars(
                    select(Message)
                    .join(Run, Run.id == Message.request_id)
                    .where(Message.conversation_id == conversation_id, Run.state == "completed")
                    .order_by(Message.created_at, Message.id)
                )
            ).all()
            return {
                "conversation_id": conversation_id,
                "messages": [{"role": row.role, "content": row.content} for row in rows],
            }

    @app.post("/messages")
    async def message(request: Request, content: MessageArgs) -> StreamingResponse:
        identity = auth.authenticate(request)
        started = Recorder(uid())
        row, replay = await agent.claim(identity, content)
        started.request_id = row.id

        async def events() -> AsyncIterator[str]:
            def encode(event: str, data: dict) -> str:
                return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            if replay:
                yield encode(
                    "accepted", {"request_id": row.id, "config": row.config_version, "replay": replay}
                )
                yield encode("text", {"delta": row.response})
                yield encode(
                    "done", {"request_id": row.id, "state": row.state, "measurements": row.measurements}
                )
                return
            queue: asyncio.Queue = asyncio.Queue(maxsize=1)

            async def emit(event: str, data: dict) -> None:
                acknowledgment = asyncio.Event()
                await queue.put((event, data, acknowledgment))
                await acknowledgment.wait()

            async def produce() -> None:
                try:
                    await agent.run(row, content, identity, request.headers["authorization"], emit, started)
                finally:
                    with suppress(asyncio.QueueFull):
                        queue.put_nowait(None)

            task = asyncio.create_task(produce())
            try:
                yield encode(
                    "accepted", {"request_id": row.id, "config": row.config_version, "replay": replay}
                )
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    event, data, acknowledgment = item
                    if event == "text" and data.get("delta", "").strip():
                        started.first_text()
                    yield encode(event, data)
                    acknowledgment.set()
            finally:
                with anyio.CancelScope(shield=True):
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/requests/{request_id}")
    async def get_request(request: Request, request_id: str) -> dict:
        identity = auth.authenticate(request)
        await agent.recover_expired()
        async with db.sessions() as session:
            row = await session.get(Run, request_id)
            if not row or row.owner != identity.user_id or row.namespace != identity.namespace:
                raise HTTPException(404, "Запрос не найден")
            return {
                "request_id": row.id,
                "state": row.state,
                "response": row.response,
                "error": row.error,
                "config": row.config_version,
                "manifest": row.manifest,
                "trace": row.trace,
                "measurements": row.measurements,
            }

    @app.put("/memories/{key}")
    async def put_memory(request: Request, key: str, content: MemoryArgs) -> dict:
        identity = auth.authenticate(request)
        if not re.fullmatch(r"[\w-]{1,80}", key):
            raise HTTPException(400, "Некорректный ключ памяти")
        return await memories.put(identity, key, content.value)

    @app.delete("/memories/{key}")
    async def delete_memory(request: Request, key: str) -> dict:
        return await memories.delete(auth.authenticate(request), key)

    @app.get("/memories")
    async def get_memories(request: Request, query: str = "предпочтения пользователя") -> dict:
        if len(query) > 2000:
            raise HTTPException(400, "Слишком длинный поисковый запрос")
        return {"memories": await memories.search(auth.authenticate(request), query, Recorder(uid()))}

    @app.post("/memories/rebuild")
    async def rebuild_memories(request: Request) -> dict:
        return {"rebuilt": await memories.rebuild(auth.authenticate(request))}

    @app.get("/conversations/{conversation_id}/proposals")
    async def get_proposals(request: Request, conversation_id: str) -> dict:
        identity = auth.authenticate(request)
        await agent.conversation(identity, conversation_id)
        async with db.sessions() as session:
            proposals = (
                await session.scalars(select(Proposal).where(Proposal.conversation_id == conversation_id))
            ).all()
            return {"proposals": [tools.describe_proposal(row) for row in proposals]}

    @app.post("/confirm")
    async def confirm(request: Request, content: ConfirmArgs) -> dict:
        identity = auth.authenticate(request)
        recorder = Recorder(uid())
        with trace.get_tracer("nimbusdesk").start_as_current_span("confirmation.request"):
            fault = request.headers.get("x-fault")
            if fault:
                auth.require_experiment(request)
                if identity.namespace == "default":
                    raise HTTPException(403, "Сбой запрещён в основном пространстве")
            try:
                async with db.sessions.begin() as session:
                    proposal = await session.get(Proposal, content.proposal_id, with_for_update=True)
                    if (
                        not proposal
                        or proposal.owner != identity.user_id
                        or proposal.namespace != identity.namespace
                    ):
                        raise HTTPException(404, "Предложение не найдено")
                    if proposal.content_hash != content.content_hash or proposal.state == "superseded":
                        raise HTTPException(409, "Предложение изменено; нужно новое подтверждение")
                    previous = await session.get(
                        Confirmation, (identity.namespace, identity.user_id, content.idempotency_key)
                    )
                    if previous and (
                        previous.proposal_id != proposal.id or previous.content_hash != content.content_hash
                    ):
                        raise HTTPException(409, "Ключ подтверждения уже использован с другим содержимым")
                    if not previous:
                        session.add(
                            Confirmation(
                                namespace=identity.namespace,
                                owner=identity.user_id,
                                key=content.idempotency_key,
                                proposal_id=proposal.id,
                                content_hash=content.content_hash,
                            )
                        )
                    if proposal.state == "done":
                        return {
                            "ticket_id": proposal.ticket_id,
                            "proposal_id": proposal.id,
                            "state": "completed",
                        }
                    conversation = await session.get(
                        Conversation, proposal.conversation_id, with_for_update=True
                    )
                    if conversation.active_request:
                        raise HTTPException(409, "Дождитесь завершения ответа агента")
                    proposal.state = "confirming"
                    ticket_content, proposal_id = proposal.content, proposal.id
            except IntegrityError as error:
                raise HTTPException(409, "Одновременное подтверждение; повторите тот же запрос") from error
            try:
                async with asyncio.timeout(config.request_timeout_seconds):
                    recorder.event("confirmation", proposal_id=proposal_id, content=ticket_content)
                    result = await domain.call(
                        identity,
                        request.headers["authorization"],
                        "POST",
                        "/tickets",
                        recorder,
                        content=ticket_content,
                        key="proposal:" + proposal_id,
                        fault=fault,
                    )
                recorder.finish("completed", config.version)
                async with db.sessions.begin() as session:
                    proposal = await session.get(Proposal, proposal_id, with_for_update=True)
                    proposal.state, proposal.ticket_id = "done", result["ticket_id"]
                    session.add(
                        Run(
                            id=recorder.request_id,
                            namespace=identity.namespace,
                            owner=identity.user_id,
                            conversation_id=proposal.conversation_id,
                            idempotency_key="confirmation:" + recorder.request_id,
                            payload_hash=digest(content.model_dump()),
                            state="completed",
                            config_version=config.version,
                            manifest=agent.manifest,
                            deadline=now(),
                            trace=recorder.events,
                            measurements=recorder.measurements,
                            response=json.dumps(result, ensure_ascii=False),
                        )
                    )
                return {
                    "ticket_id": result["ticket_id"],
                    "proposal_id": proposal_id,
                    "state": "completed",
                    "request_id": recorder.request_id,
                }
            except (httpx.HTTPError, TimeoutError) as error:
                raise HTTPException(
                    503, "Результат записи неизвестен; повторите то же подтверждение"
                ) from error

    @app.post("/admin/seed")
    async def seed(request: Request) -> dict:
        auth.require_experiment(request)
        identity = auth.authenticate(request)
        return await knowledge.seed(identity.namespace)

    return app


def factory() -> FastAPI:
    return create_app(Settings.from_env())
