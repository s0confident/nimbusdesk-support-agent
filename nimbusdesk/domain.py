import asyncio
import hmac
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from nimbusdesk.auth import Auth, Identity
from nimbusdesk.config import Settings
from nimbusdesk.db import Database, DomainRecord, DomainWrite, uid
from nimbusdesk.schemas import TicketContent
from nimbusdesk.telemetry import digest


async def seed_domain(db: Database, namespace: str = "default") -> dict:
    source = json.loads(Path("data/service_state.json").read_text())
    inserted = 0
    async with db.sessions.begin() as session:
        for kind, entries in source.items():
            if not isinstance(entries, list):
                continue
            for item in entries:
                if kind == "identities":
                    key = item["user_id"]
                elif kind == "accounts":
                    key = item["tenant_id"]
                elif kind == "service_statuses":
                    key = item["service_id"] + ":" + item["region"]
                else:
                    key = item["ticket_id"]
                if not await session.get(DomainRecord, (namespace, kind, key)):
                    session.add(DomainRecord(namespace=namespace, kind=kind, key=key, data=item))
                    inserted += 1
    return {"inserted": inserted}


def create_domain(settings: Settings, database: Database | None = None) -> FastAPI:
    db = database or Database(settings.database_url)
    auth = Auth(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await db.initialize()
        yield
        if database is None:
            await db.close()

    app = FastAPI(title="NimbusDesk domain API", lifespan=lifespan)

    async def record(identity: Identity, kind: str, key: str) -> dict:
        async with db.sessions() as session:
            item = await session.get(DomainRecord, (identity.namespace, kind, key))
            if not item:
                raise HTTPException(404, "Запись не найдена")
            return item.data

    @app.get("/health")
    async def health() -> dict:
        async with db.sessions() as session:
            await session.execute(select(1))
        return {"database": "ok"}

    @app.get("/account")
    async def account(request: Request) -> dict:
        identity = auth.authenticate(request)
        return await record(identity, "accounts", identity.tenant_id)

    @app.get("/status/{service_id}")
    async def status(request: Request, service_id: str) -> dict:
        if service_id not in ("auth", "upload", "search"):
            raise HTTPException(400, "Неизвестный сервис")
        identity = auth.authenticate(request)
        account = await record(identity, "accounts", identity.tenant_id)
        return await record(identity, "service_statuses", service_id + ":" + account["region"])

    @app.get("/tickets/{ticket_id}")
    async def ticket(request: Request, ticket_id: str) -> dict:
        identity = auth.authenticate(request)
        data = await record(identity, "tickets", ticket_id)
        if data["tenant_id"] != identity.tenant_id or (
            data["user_id"] != identity.user_id and identity.role != "operator"
        ):
            raise HTTPException(404, "Запись не найдена")
        return data

    @app.post("/tickets")
    async def create_ticket(request: Request, content: TicketContent) -> dict:
        identity = auth.authenticate(request)
        if not settings.domain_key or not hmac.compare_digest(
            request.headers.get("x-domain-key", ""), settings.domain_key
        ):
            raise HTTPException(403, "Запись разрешена только серверу подтверждений")
        fault = request.headers.get("x-fault")
        if fault:
            auth.require_experiment(request)
            if identity.namespace == "default":
                raise HTTPException(403, "Сбой запрещён в основном пространстве")
        key = request.headers.get("idempotency-key", "")
        if not key or len(key) > 150:
            raise HTTPException(400, "Нужен ключ идемпотентности")
        payload_hash = digest(content.model_dump())
        primary_key = (identity.namespace, identity.user_id, key)

        async def previous() -> dict | None:
            async with db.sessions() as session:
                old = await session.get(DomainWrite, primary_key)
                if old and old.payload_hash != payload_hash:
                    raise HTTPException(409, "Ключ уже использован с другим содержимым")
                return old.result if old else None

        old = await previous()
        if old:
            return old
        if content.priority == "P1":
            account = await record(identity, "accounts", identity.tenant_id)
            status = await record(identity, "service_statuses", content.service_id + ":" + account["region"])
            if status["status"] != "outage":
                raise HTTPException(400, "P1 требует подтверждённого состояния outage")
        result = {
            **content.model_dump(),
            "ticket_id": "T" + uid(),
            "status": "open",
            "user_id": identity.user_id,
            "tenant_id": identity.tenant_id,
        }
        try:
            async with db.sessions.begin() as session:
                session.add(
                    DomainRecord(
                        namespace=identity.namespace, kind="tickets", key=result["ticket_id"], data=result
                    )
                )
                session.add(
                    DomainWrite(
                        namespace=identity.namespace,
                        owner=identity.user_id,
                        key=key,
                        payload_hash=payload_hash,
                        result=result,
                    )
                )
        except IntegrityError:
            old = await previous()
            if old:
                return old
            raise
        # Имитируем потерю ответа после commit только в изолированном эксперименте.
        if fault == "lost_write_response_once":
            await asyncio.sleep(10)
        return result

    @app.post("/admin/seed")
    async def seed(request: Request) -> dict:
        auth.require_experiment(request)
        identity = auth.authenticate(request)
        return await seed_domain(db, identity.namespace)

    @app.get("/admin/state")
    async def state(request: Request) -> dict:
        auth.require_experiment(request)
        identity = auth.authenticate(request)
        async with db.sessions() as session:
            rows = (
                await session.scalars(
                    select(DomainRecord).where(DomainRecord.namespace == identity.namespace)
                )
            ).all()
            return {"records": [{"kind": row.kind, "key": row.key, "data": row.data} for row in rows]}

    return app


def factory() -> FastAPI:
    return create_domain(Settings.from_env())
