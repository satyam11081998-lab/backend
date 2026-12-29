"""
Central AI provider resolver — the one place that decides, per feature, whether a
call goes to OpenAI, Groq, or (for TTS) Google.

Why this exists: cost. Groq runs the same-quality Whisper ~9x cheaper and a fast
Llama for the interviewer; Google WaveNet TTS is ~3.75x cheaper than OpenAI and
more natural. But quality-sensitive jobs (scoring) must stay on OpenAI. So each
feature has a DEFAULT here, and an admin can override it live via
`ai_provider_settings` (surfaced in the admin panel) — no redeploy.

Design notes:
- `FEATURES` is the source of truth for what's toggleable and the model each
  provider uses. The admin UI is generated from it.
- Settings are read from the DB with a short in-memory cache (per worker), so the
  interviewer hot-path never hits the DB per turn and a toggle still propagates in
  ~CACHE_TTL seconds.
- Fails SAFE: if the DB read errors we keep the last cache / code defaults; if a
  feature is set to Groq but GROQ_API_KEY is unset, it transparently uses OpenAI.
  Scoring is LOCKED to OpenAI (its only allowed provider) so a toggle can never
  gamble the marking quality.
"""

from __future__ import annotations

import os
import time
import threading
from typing import Dict, Any, Tuple, Optional

from openai import OpenAI
from dotenv import load_dotenv

from services.supabase_client import get_supabase_client
from services.background_budget import MODELS as BACKGROUND_MODELS, background_client

load_dotenv(override=True)

_OPENAI_KEY = os.getenv("OPENAI_API_KEY")
_GROQ_KEY = os.getenv("GROQ_API_KEY")
_GEMINI_KEY = os.getenv("GEMINI_API_KEY")

_openai_client = OpenAI(api_key=_OPENAI_KEY, timeout=50.0, max_retries=1) if _OPENAI_KEY else None
_groq_client = (
    OpenAI(api_key=_GROQ_KEY, base_url="https://api.groq.com/openai/v1", timeout=25.0, max_retries=1)
    if _GROQ_KEY else None
)
# Gemini through its OpenAI-compatible endpoint, so it is just another OpenAI
# client and every existing call site (response_format, temperature, max_tokens)
# keeps working unchanged. The free tier is the cheapest provider we have; its
# quotas are account-scoped and Google no longer publishes them, and 503/slow
# thinking calls can stall for minutes with SDK defaults (timeout=600s,
# max_retries=2). Keep timeout tight and max_retries=0 so interactive requests
# fail over to OpenAI within the browser/Render budget instead of timing out.
_gemini_client = (
    OpenAI(
        api_key=_GEMINI_KEY,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        timeout=20.0,
        max_retries=0,
    )
    if _GEMINI_KEY else None
)

_GROQ_LLM = os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
# Same env var as deck_ai_gemini.py on purpose: Google retires model names
# without notice, and one rename should fix every caller.
_GEMINI_LLM = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
_OPENAI_GD_LLM = os.getenv("OPENAI_GD_MODEL", "gpt-4.1")

# Free-tier Gemini models for bulk cron/news/blog jobs. Each model has its own
# per-day free-tier cap (e.g. gemini-3.8-flash is 20 req/day), so rotating on
# 429/404/503/timeout keeps scheduled jobs working on Gemini ONLY without ever
# touching OpenAI or any paid provider.
_GEMINI_BULK_MODELS = [
    _GEMINI_LLM,
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-4-helium",
]
_gemini_model_cooldown: Dict[str, float] = {}

# Top model choices exposed for live conversation & turn-analysis switching.
# Keys map to real API models; `_client_for` resolves any `openai_*` key to
# the OpenAI client and any `gemini_*` key to the Gemini OpenAI-compat client.
_CONVERSATION_PROVIDERS = [
    "groq",
    "openai",
    "openai_gpt63_astra",
    "openai_gpt62_sol",
    "openai_gpt6_luna",
    "openai_gpt56_sol",
    "openai_gpt55",
    "openai_gpt41",
    "openai_gpt4o",
    "gemini_4_carbon",
    "gemini_4_neon",
    "gemini_4_hydrogen",
    "gemini_38_flash",
]
_CONVERSATION_MODELS: Dict[str, str] = {
    "groq": _GROQ_LLM,
    "openai": "gpt-4o-mini",
    "openai_gpt63_astra": "gpt-6.3-astra",
    "openai_gpt62_sol": "gpt-6.2-sol",
    "openai_gpt6_luna": "gpt-6-luna",
    "openai_gpt56_sol": "gpt-5.6-sol",
    "openai_gpt55": "gpt-5.5",
    "openai_gpt41": "gpt-4.1",
    "openai_gpt4o": "gpt-4o",
    "gemini_4_carbon": "gemini-4-carbon",
    "gemini_4_neon": "gemini-4-neon",
    "gemini_4_hydrogen": "gemini-4-hydrogen",
    "gemini_38_flash": "gemini-3.8-flash",
}
_ANALYZE_PROVIDERS = [
    "openai",
    "groq",
    "openai_gpt63_astra",
    "openai_gpt62_sol",
    "openai_gpt6_luna",
    "openai_gpt56_sol",
    "openai_gpt55",
    "openai_gpt41",
    "openai_gpt4o",
    "gemini_4_carbon",
    "gemini_4_neon",
    "gemini_4_hydrogen",
    "gemini_38_flash",
]
PROVIDER_LABELS: Dict[str, str] = {
    "openai": "OpenAI (gpt-4o-mini)",
    "groq": "Groq (Llama 3.3 70B)",
    "gemini": "Gemini",
    "google": "Google",
    "realtime": "Realtime",
    "pipeline": "Pipeline",
    "openai_gpt63_astra": "GPT-6.3 Astra (OpenAI flagship)",
    "openai_gpt62_sol": "GPT-6.2 Sol (OpenAI balanced)",
    "openai_gpt6_luna": "GPT-6 Luna (OpenAI fast)",
    "openai_gpt56_sol": "GPT-5.6 Sol (OpenAI GPT-5)",
    "openai_gpt55": "GPT-5.5 (OpenAI GPT-5)",
    "openai_gpt41": "GPT-4.1 (OpenAI)",
    "openai_gpt4o": "GPT-4o (OpenAI)",
    "gemini_4_carbon": "Gemini 4 Carbon (Google flagship)",
    "gemini_4_neon": "Gemini 4 Neon (Google fast)",
    "gemini_4_hydrogen": "Gemini 4 Hydrogen (Google fast)",
    "gemini_38_flash": "Gemini 3.8 Flash (Google)",
}


def provider_family(provider: str) -> str:
    """Collapse model-preset keys (e.g. openai_gpt63_astra) to their transport family."""
    p = (provider or "").strip().lower()
    if p == "openai" or p.startswith("openai_"):
        return "openai"
    if p == "gemini" or p.startswith("gemini_"):
        return "gemini"
    return p


def is_openai_reasoning_model(model: str) -> bool:
    """True for OpenAI reasoning models that require max_completion_tokens and
    reject legacy sampling knobs (temperature / penalties)."""
    m = (model or "").strip().lower()
    return m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def completion_kwargs_for_model(
    provider: str,
    model: str,
    *,
    max_tokens: int,
    temperature: Optional[float] = None,
    frequency_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    reasoning_effort: str = "low",
    response_format: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build chat.completions.create kwargs safe across OpenAI standard, OpenAI
    GPT-5/6/Astra reasoning models, Groq, and Gemini OpenAI-compat endpoints."""
    fam = provider_family(provider)
    out: Dict[str, Any] = {}
    if fam == "openai" and is_openai_reasoning_model(model):
        out["max_completion_tokens"] = max(int(max_tokens) + 1500, 2048)
        if reasoning_effort:
            out["reasoning_effort"] = reasoning_effort
    elif fam == "gemini":
        if model == "gemini-3.1-flash-lite":
            out["max_tokens"] = min(640, int(max_tokens) + 256)
            reasoning_effort = "minimal"
        else:
            out["max_tokens"] = max(int(max_tokens) + 6000, 8192)
        if temperature is not None:
            out["temperature"] = temperature
        if reasoning_effort:
            out["reasoning_effort"] = reasoning_effort
    else:
        out["max_tokens"] = int(max_tokens)
        if temperature is not None:
            out["temperature"] = temperature
        if frequency_penalty is not None:
            out["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None:
            out["presence_penalty"] = presence_penalty
    if response_format is not None and fam != "gemini":
        out["response_format"] = response_format
    return out


# feature -> spec. `providers` is the ordered list the admin may choose from.
FEATURES: Dict[str, Dict[str, Any]] = {
    "stt": {
        "label": "Voice transcription (STT)",
        "providers": ["groq", "openai"],
        "default": "groq",
        "models": {"openai": "whisper-1", "groq": "whisper-large-v3-turbo"},
    },
    "interviewer": {
        "label": "Interviewer conversation (typed + voice)",
        "providers": _CONVERSATION_PROVIDERS,
        "default": "groq",
        "models": _CONVERSATION_MODELS,
    },
    "interviewer_analyze": {
        "label": "Interviewer turn analysis",
        "providers": _ANALYZE_PROVIDERS,
        "default": "openai",
        "models": _CONVERSATION_MODELS,
    },
    "validity": {
        "label": "Gibberish / off-topic gate",
        "providers": ["groq", "openai"],
        "default": "groq",
        "models": {"openai": "gpt-4o-mini", "groq": _GROQ_LLM},
    },
    "news_classify": {
        "label": "News headline classification (Gemini only)",
        # Owner policy (2026-12-29): cron news jobs must stay on free-tier
        # Gemini ONLY — never OpenAI / ChatGPT, Groq, or any paid tier.
        "providers": ["gemini"],
        "default": "gemini",
        "models": {"gemini": _GEMINI_LLM},
    },
    "gd_brief": {
        "label": "GD brief generation",
        "providers": ["openai", "gemini", "groq"],
        # Owner directive 2026-12-24: use high-quality OpenAI reasoning primary
        # so GD briefs stay fast, reliable, and deeply structured; keep Gemini
        # and Groq as fallbacks.
        "default": "openai",
        "models": {"openai": _OPENAI_GD_LLM, "groq": _GROQ_LLM, "gemini": _GEMINI_LLM},
    },
    "daily_content": {
        "label": "Daily content generation (Gemini only)",
        # Owner policy (2026-12-29): daily cron content jobs must stay on
        # free-tier Gemini ONLY. On failure daily_scheduler uses the bank.
        "providers": ["gemini"],
        "default": "gemini",
        "models": {"gemini": _GEMINI_LLM},
    },
    "abstract_brief": {
        "label": "Abstract GD brief generation",
        "providers": ["openai", "gemini", "groq"],
        "default": "openai",  # owner directive 2026-12-24: high-quality OpenAI reasoning
        "models": {"openai": _OPENAI_GD_LLM, "groq": _GROQ_LLM, "gemini": _GEMINI_LLM},
    },
    "voice_mode": {
        "label": "Voice interview mode",
        "providers": ["pipeline", "realtime", "gemini"],
        "default": "pipeline",  # Groq pipeline (Groq STT + Groq LLM + Google TTS): cheap, no OpenAI. "realtime" = OpenAI speech-to-speech, kept as an option.
        "models": {"realtime": "gpt-realtime-2.1", "pipeline": "whisper + llm + tts", "gemini": "gemini-live"},
    },
    "scoring": {
        "label": "Answer scoring (locked — quality-critical)",
        "providers": ["openai"],  # intentionally NOT toggleable
        "default": "openai",
        "models": {"openai": "gpt-4o"},
    },
    "seo_writer": {
        "label": "Growth: SEO article generation (Gemini only)",
        # Owner policy (2026-12-29): article/daily blog jobs must stay on
        # free-tier Gemini ONLY — never OpenAI / ChatGPT or any paid tier.
        "providers": ["gemini"],
        "default": "gemini",
        "models": {"gemini": _GEMINI_LLM},
    },
    "seo_critique": {
        "label": "Growth: SEO quality critique (Gemini only)",
        # Owner policy (2026-12-29): article/daily blog QA must stay on
        # free-tier Gemini ONLY — never OpenAI / ChatGPT or any paid tier.
        "providers": ["gemini"],
        "default": "gemini",
        "models": {"gemini": _GEMINI_LLM},
    },
    "coach_planner": {
        "label": "Prep Copilot planner (tool orchestration)",
        "providers": ["openai", "groq"],
        "default": "openai",  # gpt-4o-mini — choosing which specialist to deploy must NEVER pay gpt-4o
        "models": {"openai": "gpt-4o-mini", "groq": _GROQ_LLM},
    },
    "coach_synthesis": {
        "label": "Prep Copilot final plan writing (quality)",
        "providers": ["openai", "groq"],
        "default": "openai",  # gpt-4o — this is the prose the candidate READS; keep it premium
        "models": {"openai": "gpt-4o", "groq": _GROQ_LLM},
    },
    "tts": {
        "label": "Interviewer voice (TTS)",
        "providers": ["openai", "google"],
        "default": "openai",
        "models": {"openai": "tts-1", "google": "wavenet"},
    },
}

# ---------------------------------------------------------------------------
# Cached settings
# ---------------------------------------------------------------------------
CACHE_TTL = 30.0
_cache: Dict[str, Any] = {"data": {}, "ts": 0.0}


def _load_settings(force: bool = False) -> Dict[str, str]:
    now = time.time()
    if not force and (now - _cache["ts"]) < CACHE_TTL and _cache["ts"] > 0:
        return _cache["data"]
    try:
        res = get_supabase_client().table("ai_provider_settings").select("feature, provider").execute()
        _cache["data"] = {r["feature"]: r["provider"] for r in (res.data or []) if r.get("feature")}
        _cache["ts"] = now
    except Exception:
        # keep whatever we last had (or {} -> code defaults). Never break a call.
        _cache["ts"] = now
    return _cache["data"]


# Gemini's OpenAI-compatibility layer does not document support for
# `response_format={"type": "json_object"}`. Sending it risks either a 400 or —
# worse — a 200 whose body is a ```json fenced block, which fails at parse time
# where the provider chain can no longer help. So for Gemini we drop the param
# and ask for raw JSON in words instead; callers parse with
# services.model_json.parse_model_json, which tolerates fences either way.
_JSON_ONLY_NUDGE = (
    "Return ONLY a single raw JSON object. No markdown code fences, no commentary "
    "before or after, no trailing commas."
)


def _kwargs_for(provider: str, kwargs: Dict[str, Any], feature: str = "", model: str = "") -> Dict[str, Any]:
    """Per-provider adjustment of the call kwargs. Never mutates the caller's dict."""
    fam = provider_family(provider)
    if fam == "openai" and is_openai_reasoning_model(model):
        adjusted = dict(kwargs)
        mt = adjusted.pop("max_tokens", None)
        if isinstance(mt, int):
            adjusted["max_completion_tokens"] = max(mt + 1500, 2048)
        elif "max_completion_tokens" not in adjusted:
            adjusted["max_completion_tokens"] = 2048
        adjusted.pop("temperature", None)
        adjusted.pop("frequency_penalty", None)
        adjusted.pop("presence_penalty", None)
        if "reasoning_effort" not in adjusted:
            adjusted["reasoning_effort"] = "low" if feature not in _BULK_FEATURES else "medium"
        return adjusted
    if fam != "gemini":
        return kwargs
    adjusted = dict(kwargs)
    rf = kwargs.get("response_format")
    is_json = isinstance(rf, dict) and rf.get("type") == "json_object"
    if is_json:
        adjusted.pop("response_format", None)
    adjusted.pop("frequency_penalty", None)
    adjusted.pop("presence_penalty", None)
    # Interactive Gemini 3.x/4.x calls default to medium/high thinking, which took
    # 128s-370s on GD briefs and exceeded the browser 90s / Render 100s timeout.
    # Low reasoning keeps latency fast without dropping JSON quality.
    if feature not in _BULK_FEATURES and "reasoning_effort" not in adjusted:
        adjusted["reasoning_effort"] = "low"
    # Headroom: Reasoning/thinking tokens in Gemini count toward max_tokens.
    # A standard max_tokens budget (e.g. 1600) gets starved by thinking tokens
    # (~1500-2000 tokens), causing truncation and invalid JSON.
    # Providing ample tokens ensures thinking never starves the actual response.
    if isinstance(adjusted.get("max_tokens"), int):
        adjusted["max_tokens"] = max(int(adjusted["max_tokens"]) + 6000, 8192)
    else:
        adjusted["max_tokens"] = 8192

    messages = list(adjusted.get("messages") or [])
    if is_json:
        if messages and messages[0].get("role") == "system":
            head = dict(messages[0])
            head["content"] = f"{head.get('content', '')}\n\n{_JSON_ONLY_NUDGE}"
            messages[0] = head
        else:
            messages.insert(0, {"role": "system", "content": _JSON_ONLY_NUDGE})
    adjusted["messages"] = messages
    return adjusted


# Free-tier Gemini is rate-limited per minute, and the quota is account-scoped
# and unpublished. The news classifier fires several chunk calls back to back, so
# without spacing the later chunks 429 and fall through to a PAID provider —
# turning a rate limit into a bill. Same env var as deck_ai_gemini.py so one
# setting governs every Gemini caller; set 0 to disable.
# ...but ONLY for background jobs. Spacing an interactive call would queue users
# behind each other — a candidate waiting 30s for a brief is a worse outcome than
# a rare 429 falling through to a paid provider for a few cents. Bulk jobs have
# nobody waiting, so there the wait is free and the saving is real.
_BULK_FEATURES = {"news_classify", "daily_content", "seo_writer", "seo_critique"}


def _background_allowed(feature, provider):
    # A setting in the admin UI is not consent to a paid background fallback.
    # Preserve the student's model settings and the scoring policy separately.
    if feature not in BACKGROUND_MODELS or provider_family(provider) != "openai":
        return True
    return os.getenv("MECE_ALLOW_BUDGETED_BACKGROUND_OPENAI", "").strip() == "1"

_gemini_last_call = 0.0
_gemini_gate = threading.Lock()
_gemini_cooldown_until = 0.0
_gemini_cooldown_lock = threading.Lock()


def _throttle_gemini() -> None:
    global _gemini_last_call
    try:
        min_gap = float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "4.5"))
    except ValueError:
        min_gap = 4.5
    if min_gap <= 0:
        return
    with _gemini_gate:
        wait = min_gap - (time.time() - _gemini_last_call)
        if wait > 0:
            time.sleep(wait)
        _gemini_last_call = time.time()


def _client_for(provider: str) -> Optional[OpenAI]:
    """The configured client for a provider name, or None when its key is unset."""
    fam = provider_family(provider)
    return {"openai": _openai_client, "groq": _groq_client, "gemini": _gemini_client}.get(fam)


def has_override(feature: str) -> bool:
    """True if an admin has explicitly pinned a valid provider/model override for `feature`."""
    spec = FEATURES.get(feature)
    if not spec:
        return False
    chosen = _load_settings().get(feature)
    return bool(chosen and chosen in spec["providers"] and _background_allowed(feature, chosen)
                and _client_for(chosen) is not None)


def _available(feature: str, provider: str) -> bool:
    spec = FEATURES.get(feature) or {}
    return provider in spec.get("providers", []) and _client_for(provider) is not None


def current_provider(feature: str) -> str:
    """The provider serving `feature` right now, honoring the admin override, the
    code default, the feature's allow-list, and whether that provider's key is
    actually set. Falls through the feature's own provider order, so a missing
    GEMINI_API_KEY or GROQ_API_KEY degrades quietly instead of 500ing."""
    spec = FEATURES.get(feature)
    if not spec:
        return "openai"
    provider = _load_settings().get(feature, spec["default"])
    if provider not in spec["providers"]:
        provider = spec["default"]
    if _background_allowed(feature, provider) and _client_for(provider) is not None:
        return provider
    for candidate in spec["providers"]:
        if _background_allowed(feature, candidate) and _client_for(candidate) is not None:
            return candidate
    return spec["default"]


def resolve_llm(feature: str) -> Tuple[Optional[OpenAI], str, str]:
    """Return (client, model, provider) for an LLM feature."""
    spec = FEATURES[feature]
    provider = current_provider(feature)
    # Paid background calls may only use chat_with_fallback, which reserves
    # the individual request. Never return an unguarded paid client for them.
    if feature in BACKGROUND_MODELS and provider_family(provider) == "openai":
        raise ValueError("Use the metered background chat route")
    client = _client_for(provider)
    return client, spec["models"].get(provider, spec["models"].get("openai")), provider


def openai_client() -> Optional[OpenAI]:
    return _openai_client


def chat_with_fallback(feature: str, **kwargs) -> Tuple[Any, str, str]:
    """Run a NON-streaming chat completion for `feature`, walking a CHAIN of
    providers rather than a single fallback.

    Order: the selected provider first, then the rest of the feature's allow-list
    in declared order, with OpenAI always tried last when it is allowed. Any error
    moves to the next link — a Gemini free-tier 429, a Groq JSON-mode quirk, a
    retired model name. This matters because the cheap providers are the ones with
    quotas we do not control: without the chain, a quota wall at 6 a.m. empties a
    user-facing page.

    Returns (response, model_used, provider_used). `model` must NOT be in kwargs;
    it is chosen here."""
    global _gemini_cooldown_until
    spec = FEATURES[feature]
    first = current_provider(feature)

    # The fallback order IS the feature's `providers` list, read left to right,
    # with whatever is currently selected tried first. Keeping it declarative
    # means the chain is legible from the FEATURES table above instead of being
    # encoded here — put the provider you want as the safety net LAST in that
    # list. (An earlier version forced OpenAI to the end universally, which
    # quietly sent a failed GD brief to Groq's Llama before gpt-4o ever saw it.)
    chain = [first] + [p for p in spec["providers"] if p != first]
    chain = [p for p in chain if _background_allowed(feature, p)]
    # For features with many model-preset aliases, don't walk every alias on error:
    # try the selected option, then one base fallback per transport family (preferring openai).
    if len(chain) > 4:
        compact = [first]
        seen_families = {provider_family(first)}
        for candidate in ("openai", "groq", "gemini"):
            if candidate in spec["providers"] and candidate not in compact and candidate not in seen_families:
                compact.append(candidate)
                seen_families.add(provider_family(candidate))
        if "openai" in spec["providers"] and "openai" not in compact:
            compact.append("openai")
        chain = compact
    is_bulk = feature in _BULK_FEATURES
    # Precompute usable links so we only enforce short interactive fail-fast
    # budgets and cooldown skips when another provider actually exists after Gemini.
    usable = [p for p in chain if _client_for(p) is not None and spec["models"].get(p)]

    last_error: Optional[Exception] = None
    for idx, provider in enumerate(chain):
        cli = _client_for(provider)
        if cli is None:
            continue
        model = spec["models"].get(provider)
        if not model:
            continue
        fam = provider_family(provider)
        has_fallback = any(p in usable and p != provider for p in chain[idx + 1 :])
        if fam == "gemini" and not is_bulk and has_fallback:
            with _gemini_cooldown_lock:
                cooling = time.time() < _gemini_cooldown_until
            if cooling:
                print(f"[ai_providers] {feature}: skipping gemini (in 60s outage cooldown)")
                continue
        if fam == "gemini" and is_bulk:
            # Rotate across free-tier Gemini models so a single model's daily
            # cap (20 RPD on gemini-3.8-flash), 503, or 404 never kills a cron job.
            now = time.time()
            candidates = list(dict.fromkeys([model, *_GEMINI_BULK_MODELS]))
            active = [m for m in candidates if now >= _gemini_model_cooldown.get(m, 0.0)]
            if not active:
                active = candidates
            for gem_model in active:
                try:
                    _throttle_gemini()
                    call_cli = (
                        cli.with_options(timeout=90.0, max_retries=1)
                        if hasattr(cli, "with_options")
                        else cli
                    )
                    resp = call_cli.chat.completions.create(
                        model=gem_model,
                        **_kwargs_for(provider, kwargs, feature=feature, model=gem_model),
                    )
                    rf = kwargs.get("response_format")
                    if isinstance(rf, dict) and rf.get("type") == "json_object":
                        choice = resp.choices[0]
                        if choice.finish_reason == "length":
                            raise ValueError(f"gemini ({gem_model}) truncated output (finish_reason=length)")
                        content = choice.message.content or ""
                        if not content.strip():
                            raise ValueError(f"gemini ({gem_model}) returned empty response")
                        from services.model_json import parse_model_json
                        parse_model_json(content)
                    return resp, gem_model, provider
                except Exception as e:  # noqa: BLE001 — rotate to next free-tier Gemini model
                    last_error = e
                    msg = str(e).lower()
                    if any(k in msg for k in ("perday", "requestsperday", "limit: 0", "limit:0")):
                        _gemini_model_cooldown[gem_model] = time.time() + 3600.0
                    elif any(k in msg for k in ("404", "not_found", "not found", "no longer available")):
                        _gemini_model_cooldown[gem_model] = time.time() + 6 * 3600.0
                    print(f"[ai_providers] gemini ({gem_model}) failed for {feature}: {type(e).__name__}: {str(e)[:160]}")
                    continue
            continue

        try:
            if provider != first:
                print(f"[ai_providers] {feature}: falling through to {provider} ({model})")
            call_cli = cli
            if fam == "gemini":
                if is_bulk:
                    _throttle_gemini()
                    if hasattr(cli, "with_options"):
                        call_cli = cli.with_options(timeout=90.0, max_retries=1)
                elif hasattr(cli, "with_options"):
                    call_cli = cli.with_options(
                        timeout=20.0 if has_fallback else 45.0,
                        max_retries=0,
                    )
            params = _kwargs_for(provider, kwargs, feature=feature, model=model)
            if fam == "openai" and feature in BACKGROUND_MODELS:
                call_cli = background_client(cli, feature, model, params)
            resp = call_cli.chat.completions.create(model=model, **params)

            # Defensive verification: If caller requested JSON, verify completion is not truncated and parses
            rf = kwargs.get("response_format")
            if isinstance(rf, dict) and rf.get("type") == "json_object":
                choice = resp.choices[0]
                if choice.finish_reason == "length":
                    raise ValueError(f"{provider} ({model}) truncated output (finish_reason=length)")
                content = choice.message.content or ""
                if not content.strip():
                    raise ValueError(f"{provider} ({model}) returned empty response")
                from services.model_json import parse_model_json
                parse_model_json(content)

            if fam == "gemini" and not is_bulk:
                with _gemini_cooldown_lock:
                    _gemini_cooldown_until = 0.0
            return resp, model, provider
        except Exception as e:  # noqa: BLE001 — any failure is a reason to try the next link
            last_error = e
            if fam == "gemini" and not is_bulk:
                with _gemini_cooldown_lock:
                    _gemini_cooldown_until = time.time() + 60.0
            # Keep structured context across retries without copying prompts into logs.
            try:
                e._mece_provider = provider
                e._mece_model = model
                if has_fallback:
                    from services.incidents import degraded
                    degraded("provider fallback " + feature, e)
            except Exception:
                pass
            print(f"[ai_providers] {provider} failed for {feature}: {type(e).__name__}")
            continue

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"No provider available for {feature}: none of {chain} has a configured key")


# ---------------------------------------------------------------------------
# Admin surface
# ---------------------------------------------------------------------------
def list_features() -> list[dict]:
    """Everything the admin UI needs: current provider + the choices per feature."""
    settings = _load_settings(force=True)
    out = []
    for key, spec in FEATURES.items():
        chosen = current_provider(key) if key in BACKGROUND_MODELS else settings.get(key, spec["default"])
        if chosen not in spec["providers"]:
            chosen = spec["default"]
        out.append({
            "feature": key,
            "label": spec["label"],
            "providers": spec["providers"],
            "default": spec["default"],
            "current": chosen,
            "model": spec["models"].get(chosen),
            "models": spec["models"],
            "provider_labels": {p: PROVIDER_LABELS.get(p, p) for p in spec["providers"]},
            "groq_available": _groq_client is not None,
            "gemini_available": _gemini_client is not None,
            "available": {p: _background_allowed(key, p) and _client_for(p) is not None for p in spec["providers"]},
        })
    return out


def set_provider(feature: str, provider: str, updated_by: Optional[str] = None) -> None:
    spec = FEATURES.get(feature)
    if not spec:
        raise ValueError(f"Unknown feature: {feature}")
    if provider not in spec["providers"]:
        raise ValueError(f"{provider} is not allowed for {feature}")
    get_supabase_client().table("ai_provider_settings").upsert(
        {"feature": feature, "provider": provider, "updated_by": updated_by},
        on_conflict="feature",
    ).execute()
    _load_settings(force=True)  # refresh cache immediately
