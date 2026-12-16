from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(Strict):
    query: str = Field(min_length=1, max_length=2000)


class EmptyArgs(Strict):
    pass


class StatusArgs(Strict):
    service_id: Literal["upload", "auth", "search"]


class TicketArgs(Strict):
    ticket_id: str = Field(pattern=r"^T[a-zA-Z0-9-]{1,64}$")


class TicketContent(StatusArgs):
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: Literal["P1", "P2", "P3"] = "P3"


class ConfirmArgs(Strict):
    proposal_id: str = Field(min_length=1, max_length=64)
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    idempotency_key: str = Field(min_length=1, max_length=100)


class MessageArgs(Strict):
    conversation_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=6000)
    idempotency_key: str = Field(min_length=1, max_length=100)


class MemoryArgs(Strict):
    value: str = Field(min_length=1, max_length=2000)


class ToolResult(Strict):
    ok: bool
    data: dict | list | None = None
    error: str | None = None


class AccountResult(Strict):
    tenant_id: str
    name: str
    plan: Literal["Starter", "Team", "Business"]
    region: Literal["eu", "us"]
    storage_used_gib: float
    storage_limit_gib: float


class StatusResult(Strict):
    service_id: Literal["upload", "auth", "search"]
    region: Literal["eu", "us"]
    status: Literal["operational", "degraded", "outage"]
    incident_id: str | None
    description: str


class TicketResult(TicketContent):
    ticket_id: str
    user_id: str
    tenant_id: str
    status: Literal["open", "in_progress", "closed"]


class ChunkResult(Strict):
    document_id: str
    version: int
    chunk_id: str
    offset: int
    text: str
    title: str
    scope: Literal["public", "tenant", "operator"]
    source_kind: str
    score: float
    dense_score: float
    bm25_score: float


class ProposalResult(Strict):
    proposal_id: str
    content: TicketContent
    content_hash: str
    state: Literal["pending", "confirming", "done", "superseded"]
    ticket_id: str | None
    confirmation: str


RESULT_SCHEMAS = {
    "get_account": AccountResult,
    "get_service_status": StatusResult,
    "get_ticket": TicketResult,
    "propose_ticket": ProposalResult,
}


TOOL_SCHEMAS = {
    "search_knowledge": (SearchArgs, "Найти действующие доступные документы и правила организации."),
    "get_account": (EmptyArgs, "Получить фактический тариф, регион и квоту своей организации."),
    "get_service_status": (
        StatusArgs,
        "Получить текущий статус сервиса. Сначала обязательно вызови get_account в текущем запросе для актуального региона.",
    ),
    "get_ticket": (TicketArgs, "Прочитать доступное пользователю обращение."),
    "propose_ticket": (
        TicketContent,
        "Подготовить новое предложение обращения или заменить прежнее. Не отправляет.",
    ),
}


def llm_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": description, "parameters": schema.model_json_schema()},
        }
        for name, (schema, description) in TOOL_SCHEMAS.items()
    ]
