"""Model routing: named routes -> ordered (provider, model) chains (spec §73, §95).

Routes: fast | strong | grounded | stt | tts. Per-prompt overrides are allowed:
  II_MODEL_ROUTES='{"strong":[{"provider":"anthropic","model":"claude-sonnet-4-5"},
                              {"provider":"openai","model":"gpt-4o"}],
                    "interviewer":[{"provider":"groq","model":"llama-3.3-70b-versatile"}]}'
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..config import get_settings
from ..errors import Unavailable
from .provider import AnthropicProvider, InterviewAIProvider, OpenAICompatibleProvider


@dataclass(frozen=True)
class Target:
    provider: str
    model: str


_providers: Dict[str, InterviewAIProvider] = {}
_overrides: Dict[str, InterviewAIProvider] = {}
_lock = threading.Lock()


def simulation_allowed() -> bool:
    s = get_settings()
    if s.is_production:
        return False  # never, whatever the flags say
    return s.env in {"test", "dev"} or os.environ.get("II_ALLOW_SIMULATION", "").lower() in {"1", "true", "yes"}


def _build(name: str) -> Optional[InterviewAIProvider]:
    s = get_settings()
    if name == "openai" and s.openai_api_key:
        return OpenAICompatibleProvider("openai", s.openai_api_key, s.openai_base_url)
    if name == "groq" and s.groq_api_key:
        return OpenAICompatibleProvider("groq", s.groq_api_key, "https://api.groq.com/openai/v1")
    if name == "gemini" and s.gemini_api_key:
        return OpenAICompatibleProvider("gemini", s.gemini_api_key,
                                        "https://generativelanguage.googleapis.com/v1beta/openai",
                                        supports_json_mode=False)
    if name == "anthropic" and s.anthropic_api_key:
        return AnthropicProvider(s.anthropic_api_key)
    if name == "simulated" and simulation_allowed():
        from .simulated import SimulatedProvider
        return SimulatedProvider()
    return None


def get_provider(name: str) -> Optional[InterviewAIProvider]:
    if name in _overrides:
        return _overrides[name]
    with _lock:
        if name not in _providers:
            p = _build(name)
            if p is None:
                return None
            _providers[name] = p
        return _providers[name]


def set_provider_override(name: str, provider: Optional[InterviewAIProvider]) -> None:
    """Tests: force a provider (e.g. a failing one) under a name."""
    if provider is None:
        _overrides.pop(name, None)
    else:
        _overrides[name] = provider


def reset_for_tests() -> None:
    with _lock:
        _providers.clear()
    _overrides.clear()


def _defaults() -> Dict[str, List[Target]]:
    s = get_settings()
    fast = [Target(s.provider_fast, s.model_fast)]
    strong = [Target(s.provider_strong, s.model_strong)]
    if s.provider_fast != "openai":
        fast.append(Target("openai", "gpt-4o-mini"))
    if s.provider_strong != "openai":
        strong.append(Target("openai", "gpt-4o"))
    else:
        strong.append(Target("openai", "gpt-4o-mini"))  # degrade, don't die
    return {
        "fast": fast,
        "strong": strong,
        "grounded": [Target("gemini", "gemini-2.5-flash")],
        "stt": [Target("openai", "whisper-1"), Target("groq", "whisper-large-v3-turbo")],
        "tts": [Target("openai", "tts-1")],
    }


# ---- per-stage routing (owner decision 2026-10-02) ---------------------------------------
# Light work (reading documents, classifying, checking a plan) goes to Gemini's free tier with
# OpenAI as the automatic fallback (a 429 or an outage is never fatal). Anything that needs
# real judgement — analysing answers, the live interviewer, evidence, scoring, feedback — goes
# to OpenAI. Admins change any stage in Admin -> Interview Intelligence -> AI routing
# (system_config `ai.routes`); II_MODEL_ROUTES (env) still wins over everything.
PRESET_LABELS = {
    "gemini": "Gemini (free tier), OpenAI if busy",
    "openai_fast": "OpenAI fast (gpt-4o-mini)",
    "openai_strong": "OpenAI strong (gpt-4o)",
    "groq": "Groq (Llama 3.3 70B), OpenAI if busy",
    # Top frontier models (switchable live; all fall back to OpenAI on error/missing key)
    "gpt_6_3_astra": "GPT-6.3 Astra — OpenAI flagship ($8/$40)",
    "gpt_6_2_sol": "GPT-6.2 Sol — OpenAI balanced ($2/$10)",
    "gpt_6_luna": "GPT-6 Luna — OpenAI fast ($0.10/$0.50)",
    "gpt_5_6_sol": "GPT-5.6 Sol — OpenAI GPT-5 ($4/$20)",
    "gpt_5_5": "GPT-5.5 — OpenAI GPT-5 ($5/$30)",
    "gpt_4_1": "GPT-4.1 — OpenAI ($2/$8)",
    "claude_fable_5_2": "Claude Fable 5.2 — Anthropic flagship ($8/$40)",
    "claude_opus_5_6": "Claude Opus 5.6 — Anthropic ($4/$20)",
    "claude_sonnet_5_6": "Claude Sonnet 5.6 — Anthropic ($2/$10)",
    "claude_haiku_5_5": "Claude Haiku 5.5 — Anthropic fast ($0.50/$0.50)",
    "gemini_4_carbon": "Gemini 4 Carbon — Google flagship ($4/$20)",
    "gemini_4_neon": "Gemini 4 Neon — Google fast ($3/$15)",
    "gemini_4_hydrogen": "Gemini 4 Hydrogen — Google fast ($1.50/$7.50)",
    "gemini_3_8_flash": "Gemini 3.8 Flash — Google ($0.75/$3.75)",
}

# Fixed model presets: preset id -> (primary provider, primary model, fallback_to_strong)
FIXED_PRESETS: Dict[str, Tuple[str, str, bool]] = {
    "gpt_6_3_astra": ("openai", "gpt-6.3-astra", True),
    "gpt_6_2_sol": ("openai", "gpt-6.2-sol", True),
    "gpt_6_luna": ("openai", "gpt-6-luna", False),
    "gpt_5_6_sol": ("openai", "gpt-5.6-sol", True),
    "gpt_5_5": ("openai", "gpt-5.5", True),
    "gpt_4_1": ("openai", "gpt-4.1", True),
    "claude_fable_5_2": ("anthropic", "claude-fable-5-2", True),
    "claude_opus_5_6": ("anthropic", "claude-opus-5-6", True),
    "claude_sonnet_5_6": ("anthropic", "claude-sonnet-5-6", True),
    "claude_haiku_5_5": ("anthropic", "claude-haiku-5-5", False),
    "gemini_4_carbon": ("gemini", "gemini-4-carbon", True),
    "gemini_4_neon": ("gemini", "gemini-4-neon", True),
    "gemini_4_hydrogen": ("gemini", "gemini-4-hydrogen", False),
    "gemini_3_8_flash": ("gemini", "gemini-3.8-flash", False),
}

STAGES: Dict[str, Tuple[str, str]] = {  # prompt id -> (label, default preset)
    "cv_parser": ("Read and parse the resume", "gemini"),
    "jd_parser": ("Read and parse the job description", "gemini"),
    "role_classifier": ("Identify the role family", "gemini"),
    "blueprint_qa": ("Check the interview plan", "gemini"),
    "competency_mapper": ("Decide which competencies to test", "openai_strong"),
    "rubric_builder": ("Write the scoring rubrics", "openai_strong"),
    "question_generator": ("Write tailored questions", "openai_strong"),
    "turn_analyzer": ("Analyse each answer during the interview", "openai_fast"),
    "interviewer": ("Phrase the interviewer's next line", "openai_fast"),
    "evidence_extractor": ("Pull evidence out of the answers", "openai_strong"),
    "competency_evaluator": ("Score each competency", "openai_strong"),
    "assessment_qa": ("Double-check the scoring", "openai_fast"),
    "feedback_writer": ("Write the feedback and report", "openai_strong"),
    "feedback_qa": ("Double-check the feedback", "openai_fast"),
}


def preset_chain(name: str) -> List[Target]:
    s = get_settings()
    if name in FIXED_PRESETS:
        prov, model, strong_fb = FIXED_PRESETS[name]
        chain = [Target(prov, model)]
        if strong_fb and (prov != "openai" or model != s.model_strong):
            chain.append(Target("openai", s.model_strong))
        if prov != "openai" or model != s.model_fast:
            chain.append(Target("openai", s.model_fast))
        return chain
    if name == "gemini":
        return [Target("gemini", s.gemini_model), Target("openai", s.model_fast)]
    if name == "groq":
        return [Target("groq", "llama-3.3-70b-versatile"), Target("openai", s.model_fast)]
    if name == "openai_fast":
        return [Target(s.provider_fast, s.model_fast)] + (
            [Target("openai", s.model_fast)] if s.provider_fast != "openai" else [])
    if name == "openai_strong":
        return [Target(s.provider_strong, s.model_strong), Target("openai", s.model_fast)]
    return []


def stage_preset(prompt_id: str) -> Optional[str]:
    """The preset a stage runs on now: the admin's choice, else the built-in default."""
    if prompt_id not in STAGES:
        return None
    try:
        from ..access import flags
        chosen = (flags.peek("ai.routes") or {}).get(prompt_id)
    except Exception:  # noqa: BLE001 - routing must never fail over a settings read
        chosen = None
    return chosen if chosen in PRESET_LABELS else STAGES[prompt_id][1]


def _overrides_from_env() -> Dict[str, List[Target]]:
    raw = get_settings().model_routes_json
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return {k: [Target(str(t["provider"]), str(t["model"])) for t in v] for k, v in data.items()}
    except (ValueError, KeyError, TypeError):
        return {}


def chain_for(prompt_id: str, route: str) -> List[Target]:
    env = _overrides_from_env()
    if env.get(prompt_id) or env.get(route):
        return env.get(prompt_id) or env.get(route) or []
    preset = stage_preset(prompt_id)
    if preset:
        return preset_chain(preset)
    return _defaults().get(route, [])


def resolve(prompt_id: str, route: str) -> List[Tuple[InterviewAIProvider, str]]:
    chain = chain_for(prompt_id, route)
    out: List[Tuple[InterviewAIProvider, str]] = []
    for t in chain:
        p = get_provider(t.provider)
        if p is not None:
            out.append((p, t.model))
    if not out:
        sim = get_provider("simulated")
        if sim is not None:
            out.append((sim, "simulated"))
    if not out:
        raise Unavailable("The AI service is not configured. Please try again later.", code="ai_unconfigured")
    return out
