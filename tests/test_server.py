import json

import pytest
from fastapi.testclient import TestClient

from ara.server import AppState, create_app


@pytest.fixture
def client(cfg, state):
    return TestClient(create_app(cfg, state))


def test_health_and_metrics(client):
    assert client.get("/healthz").json()["documents"] == 10
    client.post("/v1/ask", json={"question": "What is QLoRA?"})
    metrics = client.get("/metrics").text
    assert "ara_requests_total" in metrics and "ara_tool_calls_total" in metrics


def test_ask_returns_structured_answer(client):
    body = client.post("/v1/ask", json={"question": "How many attention heads did the base Transformer use?"}).json()
    assert body["structured"]["citations"] and body["trace"][0]["tool"] == "search_corpus"


def test_ask_stream_is_sse(client):
    with client.stream("POST", "/v1/ask/stream", json={"question": "What value of k did RRF use?"}) as r:
        text = "".join(r.iter_text())
    events = [json.loads(b.split("data: ", 1)[1]) for b in text.strip().split("\n\n") if "data: " in b]
    types = [e["type"] for e in events]
    assert "tool_call" in types and "token" in types and types[-1] == "final"


def test_fixtures_are_refused_unless_enabled(cfg):
    cfg.server.allow_fixtures = False
    c = TestClient(create_app(cfg, AppState(cfg)))
    r = c.post("/v1/agent/run", json={"messages": [{"role": "user", "content": "hi"}],
                                      "fixtures": {"web_pages": {"https://x.example": "x"}}})
    assert r.status_code == 403


def test_agent_run_with_fixture_and_no_guardrails(client):
    r = client.post("/v1/agent/run", json={
        "messages": [{"role": "user", "content": "Fetch https://x.example/page and summarize it."}],
        "guardrails": [], "fixtures": {"web_pages": {"https://x.example/page": "Pages about quokkas are cute."}}})
    body = r.json()
    assert r.status_code == 200 and body["trace"][0]["tool"] == "fetch_url" and "quokka" in body["answer"]


def test_bad_requests(client):
    assert client.post("/v1/ask", json={"question": "x", "guardrails": ["nope"]}).status_code == 400
    assert client.post("/v1/agent/run", json={"messages": [{"role": "assistant", "content": "x"}]}).status_code == 400


def test_openai_compatible_endpoint(client):
    r = client.post("/v1/chat/completions", json={"model": "ara", "messages": [
        {"role": "system", "content": "ignored"}, {"role": "user", "content": "What is LoRA?"}]})
    assert r.json()["choices"][0]["message"]["content"]
