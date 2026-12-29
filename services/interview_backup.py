"""Bounded failover before interview output, independent of OpenAI credits."""
import itertools
import threading
import time

from services import ai_providers as providers
from services.ai_usage import log_ai_usage

LITE = "gemini-3.1-flash-lite"
_lock = threading.Lock()
_resume_at = 0.0


def cooling():
    with _lock:
        return time.monotonic() < _resume_at


def _failure(exc):
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        body = {}
    error = body.get("error") or body
    code = getattr(exc, "code", None) or (error.get("code") if isinstance(error, dict) else None)
    if code in ("insufficient_quota", "billing_hard_limit_reached", "billing_not_active"):
        return "quota"
    if status in (401, 403, 404, 408, 409, 429) or (isinstance(status, int) and status >= 500):
        return "availability"
    if isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in (
        "APIConnectionError", "APITimeoutError", "ReadTimeout", "RemoteProtocolError"
    ):
        return "transport"
    return None


def _backup(provider):
    if providers.provider_family(provider) == "openai":
        if providers._client_for("gemini") is not None:
            return providers._client_for("gemini"), LITE, "gemini"
        if providers._client_for("groq") is not None:
            return providers._client_for("groq"), providers.FEATURES["interviewer"]["models"]["groq"], "groq"
    elif not cooling() and providers.openai_client() is not None:
        return providers.openai_client(), "gpt-4o-mini", "openai"
    return None


def _ready(stream):
    # Some SDKs establish a stream successfully, then report the 429 on read.
    # Buffer metadata only. After the first text, a second model must never
    # restart the answer. Preserve original chunks for the usage/guard pipeline.
    prefix = []
    try:
        iterator = iter(stream)
        for chunk in iterator:
            prefix.append(chunk)
            choices = getattr(chunk, "choices", None)
            if choices and getattr(choices[0].delta, "content", None):
                return itertools.chain(prefix, iterator)
            if len(prefix) >= 32:
                break
        raise ConnectionError("Empty interview stream")
    except Exception:
        if hasattr(stream, "close"):
            stream.close()
        raise


def run(call, primary, *, user_id=None, endpoint="/attempts/messages", stream=False, pinned=False):
    """Return (response, client, model, provider). At most one other provider."""
    global _resume_at
    if pinned:
        return (call(*primary), *primary)
    alt = _backup(primary[2])
    skip = cooling() and providers.provider_family(primary[2]) == "openai" and alt is not None
    choices = [alt] if skip else [primary] + ([alt] if alt else [])
    for idx, (client, model, provider) in enumerate(choices):
        start = time.monotonic()
        try:
            if hasattr(client, "with_options"):
                client = client.with_options(max_retries=0, timeout=22.0)
            response = call(client, model, provider)
            if stream:
                response = _ready(response)
            return response, client, model, provider
        except Exception as exc:
            reason = _failure(exc)
            if reason == "quota" and providers.provider_family(provider) == "openai":
                with _lock:
                    _resume_at = time.monotonic() + 300
            log_ai_usage(user_id=user_id, endpoint=endpoint, model=model, success=False,
                         latency_ms=int((time.monotonic() - start) * 1000),
                         meta={"provider": provider, "reason": reason or "error"})
            if not reason or idx + 1 == len(choices):
                raise
            from services.incidents import degraded
            try:
                exc._mece_provider = provider
                exc._mece_model = model
                degraded("interview provider fallback", exc)
            except Exception:
                # An incident transport failure must not cancel the backup.
                pass
