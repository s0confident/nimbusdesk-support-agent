import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import httpx

from nimbusdesk.config import AgentConfig, Settings
from nimbusdesk.schemas import llm_tools
from nimbusdesk.telemetry import Recorder


class LimitReached(Exception):
    """Запрос достиг заданного бюджета."""


class StreamInterrupted(Exception):
    """Поток модели завершился без подтверждения результата."""


class LLM:
    def __init__(self, settings: Settings, config: AgentConfig, client: httpx.AsyncClient) -> None:
        self.settings, self.config, self.client = settings, config, client
        self.phase_prompts = {"plan": config.planning_prompt, "answer": config.answer_prompt}
        self.phase_instructions = {
            phase: Path(f"prompts/{name}.txt").read_text().strip()
            for phase, name in self.phase_prompts.items()
        }

    async def stream(
        self, messages: list[dict], recorder: Recorder, phase: Literal["plan", "answer"] = "answer"
    ) -> AsyncIterator[dict]:
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = "Bearer " + self.settings.llm_api_key
        phase_instruction = self.phase_instructions[phase]
        body = {
            "model": self.config.model,
            "messages": messages + [{"role": "system", "content": phase_instruction}],
            "tools": llm_tools(),
            "parallel_tool_calls": False,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": min(self.config.max_output_tokens, self.config.max_planning_tokens)
            if phase == "plan"
            else self.config.max_output_tokens,
            "tool_choice": "auto" if phase == "plan" else "none",
            "temperature": self.config.temperature,
            "seed": self.config.seed,
        }
        if self.settings.llm_flavor == "vllm":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if (
            len(json.dumps(body["messages"], ensure_ascii=False)) + len(json.dumps(body["tools"]))
            > self.config.max_input_characters
        ):
            raise LimitReached("Контекст с инструкцией фазы превышает заданный бюджет")
        for attempt in range(self.config.max_retries + 1):
            if recorder.measurements["llm_calls"] >= self.config.max_llm_calls:
                raise LimitReached("Достигнут лимит обращений к LLM")
            recorder.measurements["llm_calls"] += 1
            sent_text = False
            has_content = False
            draft = ""
            calls: dict[int, dict] = {}
            usage = None
            first_chunk = None
            started = time.perf_counter()
            accounted = False
            try:
                with recorder.span(
                    "llm",
                    model=self.config.model,
                    prompt=self.config.prompt,
                    attempt=attempt,
                    phase=phase,
                    phase_prompt=self.phase_prompts[phase],
                    parameters={key: value for key, value in body.items() if key != "messages"},
                    messages=body["messages"],
                ):
                    async with self.client.stream(
                        "POST",
                        self.settings.llm_url + "/chat/completions",
                        json=body,
                        headers=headers,
                        timeout=self.config.llm_timeout_seconds,
                    ) as response:
                        response.raise_for_status()
                        ended = False
                        output_characters = 0
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                ended = True
                                break
                            event = json.loads(payload)
                            if event.get("error"):
                                raise StreamInterrupted("Провайдер сообщил об ошибке потока")
                            if event.get("usage"):
                                usage = event["usage"]
                            for choice in event.get("choices", []):
                                delta = choice.get("delta", {})
                                if (delta.get("content") or delta.get("tool_calls")) and first_chunk is None:
                                    first_chunk = time.perf_counter() - started
                                if choice.get("finish_reason") == "length":
                                    raise LimitReached("Достигнут лимит вывода LLM")
                                for call in delta.get("tool_calls", []):
                                    if phase == "answer":
                                        raise StreamInterrupted(
                                            "LLM вызвала инструмент в фазе финального ответа"
                                        )
                                    if sent_text:
                                        raise StreamInterrupted(
                                            "LLM смешала финальный текст и вызов инструмента"
                                        )
                                    target = calls.setdefault(
                                        call["index"],
                                        {
                                            "id": "",
                                            "type": "function",
                                            "function": {"name": "", "arguments": ""},
                                        },
                                    )
                                    target["id"] += call.get("id", "")
                                    for key in ("name", "arguments"):
                                        fragment = call.get("function", {}).get(key, "")
                                        output_characters += len(fragment)
                                        if output_characters > self.config.max_output_tokens * 16:
                                            raise LimitReached("Провайдер превысил допустимый размер вызова")
                                        target["function"][key] += fragment
                                content = delta.get("content")
                                if content and not calls:
                                    has_content = True
                                    output_characters += len(content)
                                    if output_characters > self.config.max_output_tokens * 16:
                                        raise LimitReached("Провайдер превысил допустимый размер вывода")
                                    if phase == "answer":
                                        sent_text = True
                                        yield {"text": content}
                                    else:
                                        draft += content
                        if not ended:
                            raise StreamInterrupted("Поток LLM оборвался до [DONE]")
                    if len(calls) > 1:
                        raise StreamInterrupted("LLM вернула несколько параллельных инструментов")
                    if not has_content and not calls:
                        raise StreamInterrupted("LLM вернула пустой ответ")
                    cost = self.record_usage(recorder, usage)
                    accounted = True
                    recorder.event(
                        "llm.result",
                        first_chunk_seconds=first_chunk,
                        usage=usage,
                        duration_seconds=time.perf_counter() - started,
                        retry=attempt,
                        calls=list(calls.values()),
                        state="completed",
                        cost=cost,
                        planning_text=draft if phase == "plan" else None,
                    )
                    yield {"calls": list(calls.values())}
                    return
            except (httpx.HTTPError, StreamInterrupted, json.JSONDecodeError) as error:
                recorder.event(
                    "llm.failure",
                    error_type=type(error).__name__,
                    partial=sent_text,
                    first_chunk_seconds=first_chunk,
                    retry=attempt,
                    http_status=error.response.status_code
                    if isinstance(error, httpx.HTTPStatusError)
                    else None,
                )
                # После первого текста не начинаем новую генерацию под тем же ответом.
                retryable = isinstance(
                    error,
                    httpx.TimeoutException
                    | httpx.NetworkError
                    | httpx.RemoteProtocolError
                    | StreamInterrupted,
                )
                if isinstance(error, httpx.HTTPStatusError):
                    retryable = error.response.status_code == 429 or error.response.status_code >= 500
                if sent_text or not retryable or attempt == self.config.max_retries:
                    raise
                recorder.measurements["retries"] += 1
                delay = min(0.25 * 2**attempt, 2)
                if isinstance(error, httpx.HTTPStatusError):
                    try:
                        delay = min(max(float(error.response.headers.get("retry-after", delay)), 0), 90)
                    except ValueError:
                        pass
                await asyncio.sleep(delay)
            finally:
                if not accounted:
                    cost = self.record_usage(recorder, usage)
                    recorder.event("llm.unfinished_usage", usage=usage, cost=cost, retry=attempt)

    def record_usage(self, recorder: Recorder, usage: dict | None) -> dict:
        if not usage or "prompt_tokens" not in usage or "completion_tokens" not in usage:
            recorder.measurements["tokens_unknown_calls"] += 1
            recorder.measurements["cost_usd"] = None
            recorder.measurements["cost_unavailable_reason"] = "Провайдер не вернул usage"
            return {"cost_usd": None, "reason": "Провайдер не вернул usage"}
        recorder.measurements["input_tokens"] += usage["prompt_tokens"]
        recorder.measurements["output_tokens"] += usage["completion_tokens"]
        if (
            self.config.input_usd_per_million is not None
            and self.config.output_usd_per_million is not None
            and self.config.price_source
            and self.config.price_date
        ):
            cost = (
                usage["prompt_tokens"] * self.config.input_usd_per_million
                + usage["completion_tokens"] * self.config.output_usd_per_million
            ) / 1_000_000
            if recorder.measurements["tokens_unknown_calls"] == 0:
                recorder.measurements["cost_usd"] = (recorder.measurements["cost_usd"] or 0) + cost
                recorder.measurements["cost_unavailable_reason"] = None
            return {"cost_usd": cost, "reason": None}
        return {"cost_usd": None, "reason": "Тариф не задан"}
