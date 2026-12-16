import json

import httpx
from pydantic import ValidationError
from sqlalchemy import select, update

from nimbusdesk.auth import Identity
from nimbusdesk.db import Database, Proposal
from nimbusdesk.http_tools import DomainClient
from nimbusdesk.retrieval import Knowledge
from nimbusdesk.schemas import RESULT_SCHEMAS, TOOL_SCHEMAS, ChunkResult, ToolResult
from nimbusdesk.telemetry import Recorder, digest


class Tools:
    def __init__(self, db: Database, knowledge: Knowledge, domain: DomainClient) -> None:
        self.db, self.knowledge, self.domain = db, knowledge, domain

    async def execute(
        self,
        name: str,
        raw_arguments: str,
        identity: Identity,
        authorization: str,
        conversation_id: str,
        recorder: Recorder,
    ) -> dict:
        with recorder.span("tool", tool=name):
            try:
                if name not in TOOL_SCHEMAS:
                    return ToolResult(ok=False, error="Неизвестный или запрещённый инструмент").model_dump()
                schema, _ = TOOL_SCHEMAS[name]
                args = schema.model_validate(json.loads(raw_arguments)).model_dump()
                recorder.event("tool.arguments", tool=name, arguments=args)
                if name == "search_knowledge":
                    result = await self.knowledge.search(identity, args["query"], recorder)
                elif name == "get_account":
                    result = await self.domain.call(identity, authorization, "GET", "/account", recorder)
                elif name == "get_service_status":
                    account_checked = any(
                        event["name"] == "tool.result" and event["data"].get("tool") == "get_account"
                        for event in recorder.events
                    )
                    if not account_checked:
                        error = "Сначала вызовите get_account для актуального региона организации"
                        recorder.event("tool.rejected", tool=name, error=error)
                        return ToolResult(ok=False, error=error).model_dump()
                    result = await self.domain.call(
                        identity, authorization, "GET", "/status/" + args["service_id"], recorder
                    )
                elif name == "get_ticket":
                    result = await self.domain.call(
                        identity, authorization, "GET", "/tickets/" + args["ticket_id"], recorder
                    )
                else:
                    result = await self.propose(identity, conversation_id, args)
                if name == "search_knowledge":
                    result = [ChunkResult.model_validate(item).model_dump() for item in result]
                else:
                    result = RESULT_SCHEMAS[name].model_validate(result).model_dump()
                recorder.event("tool.result", tool=name, result=result)
                return ToolResult(ok=True, data=result).model_dump()
            except (ValidationError, json.JSONDecodeError, TypeError, ValueError):
                error = "Аргументы не соответствуют схеме инструмента"
            except httpx.HTTPStatusError as exception:
                error = f"HTTP-инструмент вернул {exception.response.status_code}"
            except (httpx.HTTPError, OSError):
                error = "Хранилище или HTTP-инструмент временно недоступен"
            recorder.event("tool.rejected", tool=name, error=error)
            return ToolResult(ok=False, error=error).model_dump()

    async def propose(self, identity: Identity, conversation_id: str, content: dict) -> dict:
        async with self.db.sessions.begin() as session:
            unresolved = await session.scalar(
                select(Proposal).where(
                    Proposal.namespace == identity.namespace,
                    Proposal.owner == identity.user_id,
                    Proposal.conversation_id == conversation_id,
                    Proposal.state == "confirming",
                )
            )
            if unresolved:
                raise ValueError("Сначала повторите незавершённое подтверждение")
            await session.execute(
                update(Proposal)
                .where(
                    Proposal.namespace == identity.namespace,
                    Proposal.owner == identity.user_id,
                    Proposal.conversation_id == conversation_id,
                    Proposal.state == "pending",
                )
                .values(state="superseded")
            )
            proposal = Proposal(
                namespace=identity.namespace,
                owner=identity.user_id,
                conversation_id=conversation_id,
                content=content,
                content_hash=digest(content),
                state="pending",
            )
            session.add(proposal)
            await session.flush()
            return self.describe_proposal(proposal)

    @staticmethod
    def describe_proposal(proposal: Proposal) -> dict:
        return {
            "proposal_id": proposal.id,
            "content": proposal.content,
            "content_hash": proposal.content_hash,
            "state": proposal.state,
            "ticket_id": proposal.ticket_id,
            "confirmation": f"/confirm {proposal.id} {proposal.content_hash}",
        }
