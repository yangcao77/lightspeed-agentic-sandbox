"""Per-run model settings across the step and provider boundaries."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import ValidationError

from lightspeed_agentic.providers.claude import ClaudeProvider
from lightspeed_agentic.providers.gemini import GeminiProvider
from lightspeed_agentic.providers.openai import OpenAIProvider
from lightspeed_agentic.routes.models import StepRequest
from lightspeed_agentic.run import RunOutcome, execute_run
from lightspeed_agentic.types import AgentProvider


@pytest.fixture(autouse=True)
def isolate_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIGHTSPEED_MCP_SERVERS", raising=False)


async def run_step(provider: AgentProvider, payload: dict[str, Any], cwd: Path) -> RunOutcome:
    request = StepRequest.model_validate(
        {"stepId": "ask", "runDir": str(cwd), "query": "Hello", **payload}
    )
    return await execute_run(
        request,
        provider=provider,
        model="test-model",
        skills_dir=str(cwd),
        max_turns=1,
        default_timeout_ms=30000,
        audit_enabled=False,
        traceparent=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, {}),
        ({"modelConfig": {}}, {}),
        ({"modelConfig": {"temperature": 0}}, {"temperature": 0}),
        ({"modelConfig": {"maxTokens": 64}}, {"max_output_tokens": 64}),
        (
            {"modelConfig": {"temperature": 0.25, "maxTokens": 256}},
            {"temperature": 0.25, "max_output_tokens": 256},
        ),
    ],
)
async def test_openai_responses_body(
    tmp_path: Path, payload: dict[str, Any], expected: dict[str, Any]
) -> None:
    requests = []

    def capture(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        # Stop at the HTTP boundary without generating any output or retrying.
        return httpx.Response(400, json={"error": {"message": "test endpoint"}})

    provider = OpenAIProvider()
    async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as client:
        provider._client = AsyncOpenAI(
            api_key="test", base_url="https://example.invalid/v1", http_client=client, max_retries=0
        )
        await run_step(provider, payload, tmp_path)
    (request,) = requests
    assert request.url.path == "/v1/responses"
    body = json.loads(request.content)
    assert body["model"] == "test-model"
    assert {k: body[k] for k in ("temperature", "max_output_tokens") if k in body} == expected


@pytest.mark.asyncio
async def test_gemini_generation_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from google.adk.runners import Runner

    configs = []

    async def capture(runner: Runner, **_kwargs: Any) -> AsyncIterator[Any]:
        configs.append(runner.agent.generate_content_config)
        for event in ():
            yield event

    monkeypatch.setattr(Runner, "run_async", capture)
    await run_step(GeminiProvider(), {"modelConfig": {"temperature": 0, "maxTokens": 64}}, tmp_path)
    (config,) = configs
    assert config.temperature == 0
    assert config.max_output_tokens == 64


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", [{"temperature": 0}, {"maxTokens": 64}])
async def test_claude_rejects_unsupported_model_settings(
    tmp_path: Path, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_query(**_kwargs: Any) -> None:
        pytest.fail("Unsupported settings must be rejected before calling Claude")

    monkeypatch.setattr("claude_agent_sdk.query", unexpected_query)
    outcome = await run_step(ClaudeProvider(), {"modelConfig": settings}, tmp_path)
    assert outcome.body["success"] is False
    assert "does not support" in outcome.body["summary"]
    assert "modelConfig" in outcome.body["summary"]


@pytest.mark.parametrize(
    "settings", [{"temperature": -1}, {"maxTokens": -1}, {"maxTokens": True}, {"other": 1}]
)
def test_step_rejects_invalid_model_settings(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError) as exc:
        StepRequest.model_validate(
            {"stepId": "ask", "runDir": "/var/run", "query": "Hello", "modelConfig": settings}
        )
    assert exc.value.errors()[0]["loc"] == ("modelConfig", next(iter(settings)))
