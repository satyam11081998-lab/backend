import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from services import incidents, telegram_notify

secret = "insufficient_quota person@example.invalid key-sample"

@pytest.fixture
def alerts(monkeypatch):
    incidents._recent.clear()
    sent = []
    monkeypatch.setattr(incidents, "_send_sync", lambda text, channel="admin": (channel == "errors") and (sent.append(text) or True))
    return sent

@pytest.fixture
def client():
    app = FastAPI()
    app.add_exception_handler(HTTPException, incidents.remember_http_error)
    app.add_middleware(incidents.IncidentMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=["https://www.mece.in"], expose_headers=["X-MECE-Reported"])

    @app.get("/attempts/{case_id}")
    def route(case_id: str):
        if case_id == "crash":
            raise RuntimeError(secret)
        if case_id == "ok":
            return {"ok": True}
        if case_id == "upstream":
            raise HTTPException(429, "credit_balance_exhausted " + secret)
        if case_id == "student":
            raise HTTPException(429, "Daily practice limit reached")
        if case_id == "validation":
            raise HTTPException(422, "Please select a file.")
        raise HTTPException(502, secret, headers={"unsafe": secret})

    return TestClient(app)

def test_exception_and_http_error_are_redacted(client, alerts):
    for case, status in (("crash", 500), ("private-case", 502), ("private-case", 502)):
        r = client.get("/attempts/" + case, headers={"Origin":"https://www.mece.in"})
        assert r.status_code == status
        assert r.headers["X-MECE-Reported"] == "1"
        assert "X-MECE-Reported" in r.headers["access-control-expose-headers"]
        assert r.json()["detail"] == incidents.ACK
        assert "unsafe" not in r.headers
        assert "quota" not in r.text
    assert len(alerts) == 2
    for status, text in zip((500, 502), alerts):
        assert f"GET /attempts/{{case_id}} | {status}" in text
        assert "provider quota" in text and "insufficient_quota" in text
        assert "tests/test_incidents.py:" in text and "route" in text
        assert not any(v in text for v in ("private-case", "key-sample", "@example", "crash"))
        assert len(text) <= 3900

def test_success_and_validation_unchanged(client, alerts):
    assert client.get("/attempts/ok").json() == {"ok": True}
    assert client.get("/attempts/validation").json()["detail"] == "Please select a file."
    assert not alerts

def test_stream_and_failed_notification(client, alerts, monkeypatch):
    assert incidents.stream_failure(Exception(secret)) == "event: error\ndata: " + incidents.ACK + "\n\n"
    assert len(alerts) == 1 and "stream" in alerts[0] and "provider quota" in alerts[0]
    monkeypatch.setattr(incidents, "_send_sync", lambda text, channel="admin": False)
    r = client.get("/attempts/crash")
    assert r.headers["X-MECE-Reported"] == "0"
    assert r.json()["detail"] == incidents.RETRY

@pytest.mark.parametrize("status,body,expected", [(200,True,True),(200,False,False),(500,True,False)])
def test_telegram_checks_ack(monkeypatch,status,body,expected):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN","dummy")
    monkeypatch.setenv("TELEGRAM_ADMIN_CHAT_ID","dummy")
    monkeypatch.delenv("TELEGRAM_ERRORS_CHAT_ID", raising=False)
    monkeypatch.setattr(httpx,"post",lambda *a,**k: httpx.Response(status,json={"ok":body}))
    assert telegram_notify._send_sync("offline") is expected


def test_telegram_channel_routing(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy")
    monkeypatch.setenv("TELEGRAM_ADMIN_CHAT_ID", "admin-id")
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setenv("TELEGRAM_ERRORS_CHAT_ID", "err-id")
    monkeypatch.setenv("TELEGRAM_FEEDBACK_CHAT_ID", "fb-id")
    monkeypatch.delenv("TELEGRAM_SIGNUPS_CHAT_ID", raising=False)
    assert telegram_notify.resolve_chat_id("errors") == "err-id"
    assert telegram_notify.resolve_chat_id("feedback") == "fb-id"
    assert telegram_notify.resolve_chat_id("signups") == "admin-id"
    assert telegram_notify.resolve_chat_id("admin") == "admin-id"
    seen = []
    def fake_post(url, json, timeout):
        seen.append(json["chat_id"])
        return httpx.Response(200, json={"ok": True})
    monkeypatch.setattr(httpx, "post", fake_post)
    assert telegram_notify._send_sync("fb", channel="feedback") is True
    assert telegram_notify._send_sync("err", channel="errors") is True
    assert seen == ["fb-id", "err-id"]

def test_chained_provider_failure_and_cooldown(alerts, monkeypatch):
    class ProviderError(Exception):
        status_code = 429
        _mece_provider = "openai"
        _mece_model = "gpt-4o"
    try:
        try:
            raise ProviderError("credit_balance_exhausted sensitive answer XYZ")
        except Exception as inner:
            raise RuntimeError("Authorization abcXYZ") from inner
    except RuntimeError as exc:
        for _ in range(3):
            assert incidents._alert_sync("/submit", 503, exc)
        assert len(alerts) == 1
        t = alerts[0]
        assert all(v in t for v in ("openai", "gpt-4o", "HTTP 429", "credit_balance_exhausted", "ProviderError", "CRITICAL"))
        assert "XYZ" not in t
        now = incidents.time.monotonic()
        monkeypatch.setattr(incidents.time, "monotonic", lambda: now + 31)
        assert incidents._alert_sync("/submit", 503, exc)
        assert "4 occurrence" in alerts[-1]


def test_partial_schema_problem(alerts):
    incidents._alert_sync("/internal", "partial", Exception("PGRST205 secret"), operation="user_skill_profile", severity="MEDIUM")
    assert all(x in alerts[0] for x in ("PGRST205", "missing table", "user_skill_profile", "MEDIUM"))
    assert "secret" not in alerts[0]


def test_quota_vs_normal_limits(client, alerts):
    assert client.get("/attempts/student").json()["detail"] == "Daily practice limit reached"
    assert not alerts
    response = client.get("/attempts/upstream")
    assert response.status_code == 429 and response.json()["detail"] == incidents.ACK
    assert "credit_balance_exhausted" in alerts[0] and "key-sample" not in alerts[0]
