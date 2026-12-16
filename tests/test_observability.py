import httpx
import pytest

from nimbusdesk.config import load_config
from nimbusdesk.db import uid
from nimbusdesk.llm import LLM
from nimbusdesk.telemetry import Recorder, safe


def test_redaction_keeps_token_measurements():
    value = safe(
        {
            "authorization": "sensitive",
            "usage": {"prompt_tokens": 100, "completion_tokens": 30},
            "text": "Bearer confidential-value",
        }
    )
    assert value["authorization"] == "[скрыто]"
    assert value["usage"]["prompt_tokens"] == 100
    assert "confidential-value" not in value["text"]


async def test_unknown_usage_prevents_false_total_cost(system):
    config = load_config("configs/baseline.yaml").model_copy(
        update={
            "input_usd_per_million": 1,
            "output_usd_per_million": 2,
            "price_source": "Учебный тариф для проверки арифметики",
            "price_date": "2026-12-14",
        }
    )
    async with httpx.AsyncClient() as client:
        llm = LLM(system["settings"], config, client)
        recorder = Recorder(uid())
        llm.record_usage(recorder, {"prompt_tokens": 100, "completion_tokens": 50})
        assert recorder.measurements["cost_usd"] == pytest.approx(0.0002)
        llm.record_usage(recorder, None)
        per_call = llm.record_usage(recorder, {"prompt_tokens": 100, "completion_tokens": 50})
        assert per_call["cost_usd"] == pytest.approx(0.0002)
        assert recorder.measurements["cost_usd"] is None
        assert recorder.measurements["tokens_unknown_calls"] == 1
