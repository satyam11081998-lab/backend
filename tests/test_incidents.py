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
    monkeypatch.setattr(incidents, "_send_sync", lambda text: sent.append(text) or True)
    return sent

@pytest.fixture
def client():
    app = FastAPI()
    app.add_middleware(incidents.IncidentMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=["https://www.mece.in"], expose_headers=["X-MECE-Reported"])

    @app.get("/attempts/{case_id}")
    def route(case_id: str):
        if case_id == "crash":
            raise RuntimeError(secret)
        if case_id == "ok":
            return {"ok": True}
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
    assert alerts == [f"MECE incident | case interview | {s} | provider quota" for s in (500, 502)]

def test_success_and_validation_unchanged(client, alerts):
    assert client.get("/attempts/ok").json() == {"ok": True}
    assert client.get("/attempts/validation").json()["detail"] == "Please select a file."
    assert not alerts

def test_stream_and_failed_notification(client, alerts, monkeypatch):
    assert incidents.stream_failure(Exception(secret)) == "event: error\ndata: " + incidents.ACK + "\n\n"
    assert alerts == ["MECE incident | case interview | stream | provider quota"]
    monkeypatch.setattr(incidents, "_send_sync", lambda text: False)
    r = client.get("/attempts/crash")
    assert r.headers["X-MECE-Reported"] == "0"
    assert r.json()["detail"] == incidents.RETRY

@pytest.mark.parametrize("status,body,expected", [(200,True,True),(200,False,False),(500,True,False)])
def test_telegram_checks_ack(monkeypatch,status,body,expected):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN","dummy")
    monkeypatch.setenv("TELEGRAM_ADMIN_CHAT_ID","dummy")
    monkeypatch.setattr(httpx,"post",lambda *a,**k: httpx.Response(status,json={"ok":body}))
    assert telegram_notify._send_sync("offline") is expected
