"""Server-owned diagnostics only. Neither request contents nor exception messages leave the service."""
import asyncio
import logging
import os
import re
import time
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread, BoundedSemaphore
from uuid import uuid4

from fastapi.exception_handlers import http_exception_handler
from starlette.responses import JSONResponse

from services.telegram_notify import _send_sync

_log = logging.getLogger("mece.incidents")
_scope = ContextVar("incident_request", default=None)
_ROOT = Path(__file__).resolve().parents[1]
_lock = Lock()
_recent = {}
RETRY = "Something went wrong. Please try again in a moment."
ACK = "Something went wrong. We've notified the team. Please try again in a moment."

# Match upstream codes locally. Do not forward provider payloads, trace source lines, or locals.
_CAUSES = (
    (r"daily spend cap", "daily AI spend cap", "Check the configured daily budget and usage reset time."),
    (r"credit_balance_exhausted|insufficient_quota|billing_hard_limit|exceeded.{0,40}quota|credit balance|out of credits",
     "provider quota", "Check provider billing, remaining credits and fallback capacity."),
    (r"pgrst205|42p01|relation .{0,80} does not exist", "missing table", "Check applied Supabase migrations and schema cache."),
    (r"pgrst204|42703", "missing column", "Check schema version and column names."),
    (r"invalid_api_key|invalid api key|authenticationerror", "provider authentication", "Check the active deployment's provider credentials."),
    (r"rate_limit|rate limit|ratelimiterror|too many requests", "provider rate limit", "Check provider limits, retries and fallback availability."),
    (r"timeout|timed out", "timeout", "Check upstream latency and request deadlines."),
    (r"23505|duplicate key", "duplicate write", "Check idempotency and concurrent submissions."),
    (r"42501|row.level security", "database permission", "Check the service role and policy on this operation."),
    (r"postgres|supabase|pgrst|postgrest", "database", "Check API and database logs for this operation."),
    (r"jsondecode|truncated output|empty response", "malformed response", "Check model output length and parser."),
)
_CODES = re.compile(r"\b(credit_balance_exhausted|insufficient_quota|billing_hard_limit_reached|rate_limit_exceeded|invalid_api_key|resource_exhausted|pgrst\d{3}|42p01|42703|23505|23503|42501)\b", re.I)


def _atom(value, default="unknown"):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._/-]{1,85}", value) and not re.search(r"sk[-_]|eyJ", value) else default


def _diagnose(detail):
    chain, seen = [], set()
    while isinstance(detail, BaseException) and id(detail) not in seen and len(chain) < 6:
        seen.add(id(detail))
        chain.append(detail)
        detail = detail.__cause__ or detail.__context__
    texts = [str(e)[:4096] + " " + str(getattr(e, "code", "")) + " " + type(e).__name__ for e in chain]
    text = " ".join(texts) if texts else str(detail)[:4096]
    category, hint = next(((c, h) for rx, c, h in _CAUSES if re.search(rx, text, re.I)),
                          ("service failure", "Find this reference in the service logs and check the failing frame."))
    code = _CODES.search(text)
    upstream, provider, model, frames = None, None, None, []
    for exc in chain:
        status = getattr(exc, "status_code", None)
        if type(status) is int and 400 <= status < 600 and type(exc).__name__ != "HTTPException":
            upstream = status
        module = type(exc).__module__.split(".")[0]
        if module in ("openai", "groq", "postgrest", "supabase", "anthropic"):
            provider = provider or module
        if hasattr(exc, "_mece_provider"):
            provider = _atom(exc._mece_provider)
            model = _atom(getattr(exc, "_mece_model", ""))
        for frame in traceback.extract_tb(exc.__traceback__):
            try:
                path = Path(frame.filename).resolve().relative_to(_ROOT).as_posix()
            except (OSError, ValueError):
                continue
            if path.startswith(("routes/", "services/", "tests/", "interview-intelligence/")) and path != "services/incidents.py":
                frames.append(f"{path}:{frame.lineno} {_atom(frame.name)}")
    return category, hint, code.group(1) if code else None, upstream, provider, model, frames, chain


def _alert_sync(path, status, detail, *, operation=None, scope=None, severity=None):
    try:
        scope = scope or _scope.get() or {}
        route = getattr(scope.get("route"), "path", None) or path
        if scope.get("root_path") == "/ii" and not route.startswith("/ii/"):
            route = "/ii" + route
        method = _atom(scope.get("method"), "TASK")
        category, hint, code, upstream, provider, model, frames, chain = _diagnose(detail)
        operation = operation or _atom(getattr(scope.get("endpoint"), "__name__", None), "request")
        location = frames[-1] if frames else operation
        error_type = " -> ".join(_atom(type(e).__name__) for e in chain) or "HTTP response"
        level = severity or ("CRITICAL" if category == "provider quota" or "/submit" in route else "HIGH")
        key = (method, route, status, category, location, operation, code, provider)
        with _lock:
            now = time.monotonic()
            if len(_recent) >= 512 and key not in _recent:
                _recent.pop(next(iter(_recent)))
            first, last, count, confirmed, ref = _recent.get(key, (now, -1000, 0, False, uuid4().hex[:12]))
            if now - first >= 300:
                first, count, ref, last = now, 0, uuid4().hex[:12], -1000
            count += 1
            quiet = now - last < (300 if level == "MEDIUM" else 30)
            _recent[key] = (first, last if quiet else now, count, confirmed if quiet else False, ref)
        _log.error("Incident %s %s %s %s %s %s x%d", ref, route, operation, location, category, code or "-", count)
        if quiet:
            return confirmed
        release = _atom(os.getenv("RENDER_GIT_COMMIT"), "unknown")[:10]
        env = "Render" if os.getenv("RENDER") else "backend"
        lines = [
            f"[{level}] MECE | {env} | {release} | {ref}",
            datetime.now(timezone.utc).isoformat(timespec="seconds") + f" | {count} occurrence(s) in 5 min",
            f"{method} {route} | {status} | {operation}",
            f"{error_type} | {category}",
        ]
        if provider or model or code or upstream:
            lines.append(" | ".join(str(x) for x in (provider, model, ("upstream HTTP " + str(upstream)) if upstream else None, code) if x))
        for k in ("case_id", "attempt_id", "submission_id"):
            v = str(scope.get("path_params", {}).get(k, ""))
            if re.fullmatch(r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", v):
                lines.append(f"{k}={v}")
        lines.extend(frames[-6:] or [location])
        lines.append(hint)
        ok = _send_sync("\n".join(lines)[:3900], channel="errors")
        with _lock:
            row = _recent.get(key)
            if row and row[1] == now:
                _recent[key] = (*row[:3], ok, ref)
        return ok
    except Exception:
        _log.error("Incident dispatch unavailable")
        return False


# Optional steps must not add Telegram round-trips to a student's answer time.
_workers = BoundedSemaphore(3)


def degraded(operation, exc):
    if not _workers.acquire(blocking=False):
        _log.warning("Incident worker busy at %s", operation)
        return
    scope = _scope.get()

    def dispatch():
        try:
            _alert_sync("/internal", "partial", exc, operation=operation, scope=scope, severity="MEDIUM")
        finally:
            _workers.release()
    try:
        Thread(target=dispatch, daemon=True).start()
    except Exception:
        _workers.release()
        _log.error("Unable to schedule incident")


async def alert(path, status, detail, **kwargs):
    try:
        return await asyncio.wait_for(asyncio.to_thread(_alert_sync, path, status, detail, **kwargs), timeout=4)
    except Exception:
        return False


def stream_failure(exc):
    confirmed = _alert_sync("/attempts", "stream", exc, operation="interview stream")
    return "event: error\ndata: " + (ACK if confirmed else RETRY) + "\n\n"


async def remember_http_error(request, exc):
    # Save the original chained exception before FastAPI turns it into a response.
    if exc.status_code >= 500 or (exc.status_code == 429 and _diagnose(exc)[0] in ("provider quota", "provider rate limit")):
        request.scope["_mece_error"] = exc
    return await http_exception_handler(request, exc)


class IncidentMiddleware:
    """Cover mounted apps and FastAPI exception responses without buffering successful streams."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False
        failed = None
        path = "/unmatched"
        token = _scope.set(scope)

        async def fail(status, detail):
            nonlocal started
            ok = await alert(path, status, scope.pop("_mece_error", None) or detail, scope=scope)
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
                if message["status"] >= 500 or (message["status"] == 429 and "_mece_error" in scope):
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
        finally:
            _scope.reset(token)
