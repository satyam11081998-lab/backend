"""Fixed-vocabulary operational alerts. Never forward exception text or request data."""
import asyncio
import re
import time
from threading import Lock

from starlette.responses import JSONResponse

from services.telegram_notify import _send_sync

_AREAS = {
    "attempts": "case interview", "submit": "scoring", "ii": "Interview Intelligence",
    "resume": "CV", "decks": "decks", "news": "briefs", "coach": "coach",
    "realtime": "voice", "realtime-gemini": "voice", "speak": "voice", "transcribe": "voice",
}
_lock = Lock()
_recent = {}
RETRY = "Something went wrong. Please try again in a moment."
ACK = "Something went wrong. We've notified the team. Please try again in a moment."


def _category(detail):
    text = str(detail)[:4096].lower()
    if re.search(r"insufficient_quota|billing_hard_limit|exceeded.{0,40}quota|credit balance|out of credits", text):
        return "provider quota"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "rate_limit" in text or "rate limit" in text:
        return "provider rate limit"
    if "postgres" in text or "supabase" in text:
        return "database"
    return "service failure"


def _alert_sync(path, status, detail):
    area = _AREAS.get(path.strip("/").split("/")[0], "API")
    key = (area, status, _category(detail))
    with _lock:
        now = time.monotonic()
        last, confirmed = _recent.get(key, (-100, False))
        if now - last < 30:
            return confirmed
        _recent[key] = (now, False)
    try:
        ok = _send_sync("MECE incident | %s | %s | %s" % key)
    except Exception:
        ok = False
    with _lock:
        _recent[key] = (now, ok)
    return ok


async def alert(path, status, detail):
    try:
        return await asyncio.wait_for(asyncio.to_thread(_alert_sync, path, status, detail), timeout=4)
    except Exception:
        return False


def stream_failure(exc):
    # FastAPI runs the synchronous interview generator in a worker thread.
    confirmed = _alert_sync("/attempts", "stream", exc)
    return "event: error\ndata: " + (ACK if confirmed else RETRY) + "\n\n"


class IncidentMiddleware:
    """Cover mounted apps and FastAPI exception responses without buffering successful streams."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False
        failed = None
        path = scope["path"]

        async def fail(status, detail):
            nonlocal started
            ok = await alert(path, status, detail)
            message = ACK if ok else RETRY
            response = JSONResponse(
                {"detail": message, "error": {"code": "service_unavailable", "message": message}},
                status_code=status,
                headers={"X-MECE-Reported": "1" if ok else "0", "Cache-Control": "no-store"},
            )
            started = True
            await response(scope, receive, send)

        async def forward(message):
            nonlocal started, failed
            if message["type"] == "http.response.start":
                if message["status"] >= 500:
                    failed = message["status"]
                    return
                started = True
            if failed is not None:
                if not started and message["type"] == "http.response.body":
                    await fail(failed, message.get("body", b"")[:4096])
                return
            await send(message)

        try:
            await self.app(scope, receive, forward)
        except Exception as exc:
            if started:
                if failed is None:
                    await alert(path, "interrupted", exc)
                raise
            await fail(failed or 500, exc)
