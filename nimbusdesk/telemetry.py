import hashlib
import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Histogram

REQUESTS = Counter("nimbusdesk_requests_total", "Завершённые запросы", ["state", "config"])
DURATION = Histogram(
    "nimbusdesk_request_seconds", "Полная длительность", buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 40, 60, 90)
)
TTFT = Histogram(
    "nimbusdesk_first_text_seconds",
    "Время до первого текста",
    buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 40, 60, 90),
)


def configure_tracing(endpoint: str) -> None:
    if endpoint:
        provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk-agent"}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=5)))
        trace.set_tracer_provider(provider)


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def safe(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: "[скрыто]"
            if re.search(
                r"^(token|password|authorization|secret|api_key|access_token|refresh_token)$", key, re.I
            )
            else safe(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [safe(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"(?i)(Bearer\s+|sk-)[A-Za-z0-9_.-]+", "[скрыто]", value)
    return value


def manifest(config: dict, prompt: str, tool_schema: list) -> dict:
    corpus = Path("data/knowledge.jsonl").read_bytes()
    source_hashes = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ("nimbusdesk", "scripts", "configs", "prompts")
        for path in sorted(Path(folder).rglob("*"))
        if path.suffix in (".py", ".yaml", ".txt")
    }
    return {
        "code_sha256": digest(source_hashes),
        "files_sha256": source_hashes,
        "config": config,
        "config_hash": digest(config),
        "prompt_hash": digest(prompt),
        "tool_schema_hash": digest(tool_schema),
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "schema_version": 1,
        "source_revision": Path("SOURCE_REVISION").read_text().strip(),
        "index_version": digest(
            {
                "corpus": hashlib.sha256(corpus).hexdigest(),
                "embedding": config["embedding_model"],
                "embedding_revision": config["embedding_revision"],
                "chunk": config["chunk_characters"],
                "overlap": config["chunk_overlap"],
            }
        ),
    }


@dataclass
class Recorder:
    request_id: str
    started: float = field(default_factory=time.perf_counter)
    events: list = field(default_factory=list)
    measurements: dict = field(
        default_factory=lambda: {
            "ttft_seconds": None,
            "llm_calls": 0,
            "tool_calls": 0,
            "retries": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "tokens_unknown_calls": 0,
            "cost_usd": None,
            "cost_unavailable_reason": "Тариф не задан",
        }
    )

    def event(self, name: str, **data: object) -> None:
        cleaned = safe(data)
        trace.get_current_span().add_event(name, {"data.json": json.dumps(cleaned, ensure_ascii=False)})
        self.events.append(
            {"name": name, "offset_seconds": time.perf_counter() - self.started, "data": cleaned}
        )

    @contextmanager
    def span(self, name: str, **data: object) -> Iterator[None]:
        started = time.perf_counter()
        with trace.get_tracer("nimbusdesk").start_as_current_span(name) as span:
            span.set_attribute("request.id", self.request_id)
            for key, value in data.items():
                if isinstance(value, str | int | float | bool):
                    span.set_attribute(key, value)
            self.event(name + ".start", **data)
            try:
                yield
            except BaseException as error:
                self.event(name + ".error", error_type=type(error).__name__)
                raise
            finally:
                self.event(name + ".end", duration_seconds=time.perf_counter() - started)

    def first_text(self) -> None:
        if self.measurements["ttft_seconds"] is None:
            self.measurements["ttft_seconds"] = time.perf_counter() - self.started

    def finish(self, state: str, config: str) -> None:
        elapsed = time.perf_counter() - self.started
        self.measurements["duration_seconds"] = elapsed
        REQUESTS.labels(state=state, config=config).inc()
        DURATION.observe(elapsed)
        if self.measurements["ttft_seconds"] is not None:
            TTFT.observe(self.measurements["ttft_seconds"])
        self.event("request.finish", state=state, measurements=self.measurements)
