import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str
    prompt: str
    planning_prompt: str = "plan-v1"
    answer_prompt: str = "answer-v1"
    max_planning_tokens: int = Field(default=400, ge=32)
    model: str
    model_revision: str | None = None
    embedding_model: str
    embedding_revision: str
    embedding_dimensions: int = Field(ge=1)
    retrieval: str = Field(pattern="^(vector|hybrid)$")
    top_k: int = Field(ge=1, le=20)
    chunk_characters: int = Field(ge=200)
    chunk_overlap: int = Field(ge=0)
    max_input_characters: int = Field(ge=4000)
    max_output_tokens: int = Field(ge=32)
    max_llm_calls: int = Field(ge=1)
    max_tool_calls: int = Field(ge=1)
    max_repeated_calls: int = Field(ge=1)
    request_timeout_seconds: float = Field(gt=0)
    llm_timeout_seconds: float = Field(gt=0)
    http_timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0, le=5)
    max_concurrency: int = Field(ge=1)
    temperature: float = Field(ge=0)
    seed: int
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    price_source: str | None = None
    price_date: str | None = None


@dataclass(frozen=True)
class Settings:
    database_url: str
    llm_url: str
    llm_api_key: str
    domain_url: str
    auth_tokens: str
    config_path: str
    experiment_token: str = ""
    otel_url: str = ""
    embedding_path: str | None = None
    domain_key: str = ""
    llm_flavor: str = "vllm"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=os.environ["ND_DATABASE_URL"],
            llm_url=os.getenv("ND_LLM_URL", "http://host.docker.internal:8080/v1"),
            llm_api_key=os.getenv("ND_LLM_API_KEY", ""),
            domain_url=os.getenv("ND_DOMAIN_URL", "http://domain:8001"),
            auth_tokens=os.environ["ND_AUTH_TOKENS"],
            config_path=os.getenv("ND_CONFIG", "configs/baseline.yaml"),
            experiment_token=os.getenv("ND_EXPERIMENT_TOKEN", ""),
            otel_url=os.getenv("ND_OTEL_URL", ""),
            embedding_path=os.getenv("ND_EMBEDDING_PATH"),
            domain_key=os.getenv("ND_DOMAIN_API_KEY", ""),
            llm_flavor=os.getenv("ND_LLM_FLAVOR", "vllm"),
        )


def load_config(path: str) -> AgentConfig:
    values = yaml.safe_load(Path(path).read_text())
    if os.getenv("ND_MODEL"):
        if values["model"] != os.environ["ND_MODEL"]:
            values["model_revision"] = None
        values["model"] = os.environ["ND_MODEL"]
    return AgentConfig.model_validate(values)
