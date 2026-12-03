"""Query endpoints — POST /run and GET /events.

POST /run: the operator sends {query, systemPrompt, outputSchema, context, timeout_ms}
and the agent runs the LLM and returns {success, summary, ...structured fields}.

GET /events: returns the JSONL event log written during agent runs.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from functools import partial

from anyio import create_memory_object_stream
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from lightspeed_agentic.routes.models import RunRequest, RunResponse
from lightspeed_agentic.types import AgentProvider


def register_query_routes(
    router: APIRouter,
    *,
    provider: AgentProvider,
    skills_dir: str,
    model: str,
    max_turns: int,
    default_timeout_ms: int,
    audit_enabled: bool = False,
) -> None:
    # Imported here: lightspeed_agentic.run imports routes.models, which loads this module.
    from lightspeed_agentic.run import RunOutcome, execute_run

    async def run_endpoint(req: RunRequest, request: Request) -> Response:
        run = partial(
            execute_run,
            req,
            provider=provider,
            model=model,
            skills_dir=skills_dir,
            max_turns=max_turns,
            default_timeout_ms=default_timeout_ms,
            audit_enabled=audit_enabled,
            traceparent=request.headers.get("traceparent"),
        )
        if request.headers.get("accept") == "application/x-ndjson":

            async def records() -> AsyncIterator[str]:
                send, receive = create_memory_object_stream[str](1)

                async def produce() -> RunOutcome:
                    async with send:
                        return await run(on_text=send.send)

                task = asyncio.create_task(produce())
                try:
                    async with receive:
                        async for delta in receive:
                            yield json.dumps({"type": "token", "delta": delta}) + "\n"
                    outcome = await task
                    frame = {"type": "result", "status": outcome.status_code, "body": outcome.body}
                    yield json.dumps(frame) + "\n"
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

            return StreamingResponse(
                records(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"}
            )

        outcome = await run()
        return JSONResponse(status_code=outcome.status_code, content=outcome.body)

    router.add_api_route("/run", run_endpoint, methods=["POST"], response_model=RunResponse)

    def events_endpoint() -> PlainTextResponse:
        """Return the JSONL event log file contents."""
        path = os.environ.get("AGENT_EVENT_LOG")
        if path is None or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Event log not found")
        with open(path, encoding="utf-8") as f:
            content = f.read()
        return PlainTextResponse(content=content, media_type="application/x-ndjson")

    router.add_api_route("/events", events_endpoint, methods=["GET"])
