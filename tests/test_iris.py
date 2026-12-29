'''Offline Iris contract and failover tests. All calls to Gemini and alerts are doubles.'''
import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from routes import iris

BASE = {"question": "Where can I see the conversation from yesterday?", "market": "IN",
        "page": "dashboard", "previous": "practice"}
SITE = "https://www.mece.in"


def answer(text="history"):
    return httpx.Response(200, json={"candidates": [{
        "finishReason": "STOP", "content": {"parts": [{"text": text}]}}]})


@pytest.fixture()
def fake(monkeypatch):
    iris._recent.clear()
    iris._cooldown.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-key")
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", SITE)
    monkeypatch.delenv("IRIS_MAX_DAILY", raising=False)
    calls, alerts, queue = [], [], []

    async def post(_self, url, **kwargs):
        calls.append((url, kwargs))
        result = queue.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(iris, "degraded", lambda op, exc: alerts.append((op, str(exc))))
    monkeypatch.setattr(iris, "_record_iris_question", lambda *a, **k: None)
    return queue, calls, alerts


def ask(data=None, origin=SITE):
    async def body():
        return BASE if data is None else data
    req = SimpleNamespace(headers={"origin": origin, "content-length": "200",
                                   "content-type": "application/json"},
                          client=SimpleNamespace(host="local"), json=body)
    result = asyncio.run(iris.iris_help(req))
    assert result.headers["cache-control"] == "private, no-store"
    return json.loads(result.body)


def test_primary(fake):
    queue, calls, alerts = fake
    queue.append(answer())
    assert ask() == {"topic": "history", "source": "primary"}
    assert len(calls) == 1 and not alerts
    url, kw = calls[0]
    assert "gemini-3.1-flash-lite:generateContent" in url and "key" not in url
    assert kw["json"]["generationConfig"]["maxOutputTokens"] <= 96
    assert kw["json"]["contents"][0]["parts"] == [{"text": BASE["question"]}]


@pytest.mark.parametrize("failure", [
    asyncio.TimeoutError(), httpx.ReadTimeout("bad secret"), httpx.Response(429),
    httpx.Response(503), httpx.Response(404), httpx.Response(200, text="oops"),
    answer("payment https://evil.example"), answer(""), httpx.Response(200, json={}),
])
def test_one_step_and_automatic_recovery(fake, failure):
    queue, calls, alerts = fake
    queue.extend([failure, answer(), answer("cases"), answer("login")])
    assert ask() == {"topic": "history", "source": "backup"}
    assert len(calls) == 2
    assert "gemini-3.5-flash-lite:generateContent" in calls[1][0]
    assert "bad secret" not in str(alerts) and BASE["question"] not in str(alerts)
    assert ask()["source"] == "backup" and len(calls) == 3
    iris._cooldown[iris.MODELS[0]] = time.monotonic() - 1
    assert ask() == {"topic": "login", "source": "primary"}


def test_no_third_model_or_generated_text(fake):
    queue, calls, alerts = fake
    queue.extend([httpx.Response(500), answer("Here is my answer")])
    for _ in range(4):
        assert ask() == {"topic": "unknown", "source": "local"}
    assert len(calls) == len(alerts) == 2
    assert iris.MODELS == ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
    assert iris._inflight == 0


def test_out_of_scope_is_not_a_paid_retry(fake):
    queue, calls, alerts = fake
    queue.append(answer("unknown"))
    assert ask() == {"topic": "unknown", "source": "primary"}
    assert len(calls) == 1 and not alerts


def test_market_restrictions(fake):
    queue, calls, _ = fake
    queue.extend([answer("cv"), answer("sizing")])
    assert ask({**BASE, "market": "US"}) == {"topic": "sizing", "source": "backup"}
    assert len(calls) == 2


def test_no_sensitive_or_invalid_requests(fake, monkeypatch):
    _, calls, _ = fake
    for value in ("", 7, None, "hey" * 180, "a@example.org", "pay_x1kjksa", "98100 12345",
                  "my otp is four", "https://example.com", "1234-4567-8912-3098"):
        assert ask({**BASE, "question": value})["source"] == "local"
    assert ask(origin="https://example.com")["source"] == "local"
    assert ask([])["source"] == "local"
    monkeypatch.delenv("GEMINI_API_KEY")
    assert ask()["source"] == "local"
    assert not calls


def test_cost_cap_and_expiry(fake, monkeypatch):
    monkeypatch.setenv("IRIS_MAX_DAILY", "2")
    for n in range(2):
        assert iris._admit(n * 1000, n)
    assert not iris._admit(8000, 4)
    assert iris._admit(90000, 4)
    monkeypatch.setenv("IRIS_MAX_DAILY", "0")
    assert not iris._admit(190000, 5)


def test_burst_limits(fake):
    for n in range(8):
        assert iris._admit(n, 1)
    assert not iris._admit(12, 1)
    assert iris._admit(12, 2)
    assert iris._admit(61, 1)


def test_http_contract_no_echo(fake):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(iris.router)
    queue, calls, _ = fake
    queue.append(answer())
    with TestClient(app, headers={"Origin": SITE}) as client:
        result = client.post("/iris/help", json=BASE)
        assert result.json() == {"topic": "history", "source": "primary"}
        for data in ({"question": "pay_id11223", "market": "US"}, {"question": "x" * 3000}, {}):
            result = client.post("/iris/help", json=data)
            assert result.json() == {"topic": "unknown", "source": "local"}
        assert len(calls) == 1


def test_record_iris_question_routes_feedback_and_blocks_sensitive(monkeypatch):
    import services.supabase_client as sc
    sent, inserted = [], []
    class _FakeDB:
        def table(self, name):
            assert name == "iris_events"
            return self
        def insert(self, row):
            inserted.append(row)
            return self
        def execute(self):
            return SimpleNamespace(data=[{}])
    class _SyncThread:
        def __init__(self, target, daemon=True):
            self._target = target
        def start(self):
            self._target()
    monkeypatch.setattr(sc, "get_supabase_client", lambda: _FakeDB())
    monkeypatch.setattr(iris, "_send_sync", lambda text, channel="admin": sent.append((channel, text)) or True)
    monkeypatch.setattr(iris, "Thread", _SyncThread)

    iris._record_iris_question("My otp is 123456", "unknown", "local", "IN", "login", "none")
    assert not sent and not inserted

    iris._record_iris_question("Do you have case prep for consulting?", "unknown", "primary", "IN", "dashboard", "practice")
    assert len(inserted) == 1 and inserted[0]["unmatched"] is True
    assert len(sent) == 1 and sent[0][0] == "feedback"
    assert "unmatched" in sent[0][1].lower()
    assert "consulting?" in sent[0][1]
