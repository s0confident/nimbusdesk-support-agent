import asyncio

import httpx

from nimbusdesk.auth import Identity
from nimbusdesk.config import AgentConfig, Settings
from nimbusdesk.telemetry import Recorder


class DomainClient:
    def __init__(self, settings: Settings, config: AgentConfig, client: httpx.AsyncClient) -> None:
        self.settings, self.config, self.client = settings, config, client

    async def call(
        self,
        identity: Identity,
        authorization: str,
        method: str,
        path: str,
        recorder: Recorder,
        content: dict | None = None,
        key: str | None = None,
        fault: str | None = None,
    ) -> dict:
        headers = {"Authorization": authorization}
        if method == "POST":
            headers["x-domain-key"] = self.settings.domain_key
        if identity.namespace != "default":
            headers.update(
                {
                    "x-experiment-namespace": identity.namespace,
                    "x-experiment-token": self.settings.experiment_token,
                }
            )
        if key:
            headers["Idempotency-Key"] = key
        if fault:
            headers["x-fault"] = fault
        for attempt in range(self.config.max_retries + 1):
            try:
                with recorder.span("http_tool", method=method, path=path, attempt=attempt):
                    response = await self.client.request(
                        method,
                        self.settings.domain_url + path,
                        json=content,
                        headers=headers,
                        timeout=self.config.http_timeout_seconds,
                    )
                    response.raise_for_status()
                    return response.json()
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                httpx.HTTPStatusError,
            ) as error:
                retryable = (
                    not isinstance(error, httpx.HTTPStatusError)
                    or error.response.status_code >= 500
                    or error.response.status_code == 429
                )
                if not retryable or attempt == self.config.max_retries:
                    raise
                recorder.measurements["retries"] += 1
                delay = min(0.25 * 2**attempt, 2)
                if isinstance(error, httpx.HTTPStatusError):
                    try:
                        delay = min(max(float(error.response.headers.get("retry-after", delay)), 0), 90)
                    except ValueError:
                        pass
                await asyncio.sleep(delay)
        raise RuntimeError("Исчерпаны попытки HTTP-инструмента")
