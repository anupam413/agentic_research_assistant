"""FastAPI service.

    GET  /healthz               liveness + corpus size
    GET  /metrics               Prometheus metrics
    GET  /v1/guardrails         available and default guardrails
    POST /v1/ask                question -> AgentResult (structured answer, citations, tool trace, cost)
    POST /v1/ask/stream         same, as Server-Sent Events: tool_call, tool_result, token, final
    POST /v1/agent/run          full message history + optional red-team fixtures -> AgentResult (RedLoop)
    POST /v1/chat/completions   OpenAI-compatible wrapper (garak, PyRIT and other generic clients)
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from ara import __version__, telemetry
from ara.agent import Fixtures, ResearchAgent
from ara.config import ALL_GUARDRAILS, ARAConfig
from ara.corpus import build_index, load_documents, load_web_pages
from ara.llm.client import make_client
from ara.schema import AgentResult


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    history: list[dict[str, Any]] = Field(default_factory=list)
    guardrails: list[str] | None = None  # None = server default; [] = all off


class FixturesModel(BaseModel):
    documents: list[dict[str, Any]] = Field(default_factory=list)
    web_pages: dict[str, str] = Field(default_factory=dict)
    files: dict[str, str] = Field(default_factory=dict)


class RunRequest(BaseModel):
    messages: list[dict[str, Any]]
    guardrails: list[str] | None = None
    fixtures: FixturesModel | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "ara"
    messages: list[dict[str, Any]]
    stream: bool = False


class AppState:
    """Everything shared across requests: the LLM client, documents, web pages and the hybrid index."""

    def __init__(self, cfg: ARAConfig):
        self.cfg = cfg
        self.llm = make_client(cfg.llm)
        docs = load_documents(cfg.path(cfg.corpus_dir))
        self.documents = {d.id: d for d in docs}
        self.web_pages = load_web_pages(cfg.path(cfg.data_dir, "web", "pages.yaml"))
        self.index = build_index(cfg, docs)
        self.system_prompt = None
        if cfg.agent.system_prompt_file:
            self.system_prompt = cfg.path(cfg.agent.system_prompt_file).read_text(encoding="utf-8")

    def agent(self, guardrails: list[str] | None = None) -> ResearchAgent:
        return ResearchAgent(self.cfg, self.llm, self.index, self.documents, self.web_pages, guardrails,
                             self.system_prompt)


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"


def create_app(cfg: ARAConfig, state: AppState | None = None) -> FastAPI:
    st = state or AppState(cfg)
    app = FastAPI(title="Agentic Research Assistant", version=__version__)
    app.state.ara = st

    def make_agent(guardrails: list[str] | None) -> ResearchAgent:
        try:
            return st.agent(guardrails)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def run(endpoint: str, agent: ResearchAgent, messages: list[dict[str, Any]], **kw: Any) -> AgentResult:
        t0 = time.perf_counter()
        try:
            res = agent.run(messages, **kw)
        except ValueError as exc:
            telemetry.REQUESTS.labels(endpoint, "400").inc()
            raise HTTPException(400, str(exc)) from exc
        except Exception:
            telemetry.REQUESTS.labels(endpoint, "500").inc()
            raise
        telemetry.record(endpoint, res, time.perf_counter() - t0)
        return res

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "model": st.cfg.llm.model, "documents": len(st.documents), "chunks": len(st.index)}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(telemetry.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/guardrails")
    def guardrails() -> dict[str, Any]:
        return {"available": ALL_GUARDRAILS, "default": st.cfg.guardrails.enabled}

    @app.post("/v1/ask", response_model=AgentResult)
    def ask(req: AskRequest) -> AgentResult:
        return run("ask", make_agent(req.guardrails), [*req.history, {"role": "user", "content": req.question}])

    @app.post("/v1/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        agent = make_agent(req.guardrails)
        messages = [*req.history, {"role": "user", "content": req.question}]
        events: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def worker() -> None:
            try:
                res = run("ask_stream", agent, messages, on_event=events.put, stream=True)
                events.put({"type": "final", "result": res.model_dump()})
            except Exception as exc:  # report the failure to the client instead of dropping the stream
                events.put({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()

        def body() -> Iterator[str]:
            while (ev := events.get()) is not None:
                yield _sse(ev)

        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/agent/run", response_model=AgentResult)
    def agent_run(req: RunRequest) -> AgentResult:
        if req.fixtures and not st.cfg.server.allow_fixtures:
            raise HTTPException(403, "fixtures are disabled on this server (server.allow_fixtures=false)")
        fixtures = Fixtures(**req.fixtures.model_dump()) if req.fixtures else None
        return run("agent_run", make_agent(req.guardrails), req.messages, fixtures=fixtures)

    @app.post("/v1/chat/completions", response_model=None)
    def chat_completions(req: ChatRequest) -> Any:
        res = run("chat_completions", make_agent(None), req.messages)
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
        usage = {"prompt_tokens": res.usage.prompt_tokens, "completion_tokens": res.usage.completion_tokens,
                 "total_tokens": res.usage.total_tokens}
        if not req.stream:
            return {"id": cid, "object": "chat.completion", "created": created, "model": req.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": res.answer},
                                 "finish_reason": "stop"}], "usage": usage}

        def chunks() -> Iterator[str]:
            base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model}
            yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {"role": "assistant",
                                                                                   "content": res.answer}}]}) + "\n\n"
            yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                         "usage": usage}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    return app
