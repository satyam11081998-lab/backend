"""
Resume Lab AI — original MECE bullet engine for Indian B-school resumes.

Three functions, all returning strict JSON:
  - refine_bullet(text, domain, max_chars): 3 stronger one-line options
  - generate_bullets(role, task, result, domain, count, max_chars): new bullets
  - fit_bullet(text, max_chars): trim to the line limit, keep the impact

Standards (industry-standard B-school resume conventions, not proprietary):
single line, strong action verb or number in the first few words, quantified
impact, no weak verbs (helped/supported/participated), no fabricated metrics
under any circumstances. Uses GPT-4o. Generated on demand.
"""

import os
import json
from services.bullet_evidence import safe_options, point_options
import time
from typing import List, TypedDict, Optional
from openai import OpenAI

from services.ai_usage import log_ai_usage


class BulletOption(TypedDict):
    text: str
    chars: int
    rationale: str


class ResumeAIError(Exception):
    pass


_SHARED_RULES = """You are MECE Resume Lab's bullet coach for elite Indian MBA/PGDM placement resumes
(IIM / IMI / XLRI / SPJIMR style one-pagers; recruiters: consulting, IB, FMCG, product).

Hard rules for every bullet:
- Only the supplied achievement is evidence. Style notes cannot add facts.
- Preserve actions, exact names, scope, numbers, qualifiers and units.
- Keep each number beside the same subject. Never upgrade a supporting role to leadership.
- When a metric is missing, keep it qualitative. No placeholders. No invented facts.
- Remove filler to fit the character ceiling. A short, accurate line is acceptable.
- Indian English. Keep content words from the original.
"""


def _client() -> OpenAI:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise ResumeAIError("OPENAI_API_KEY not set")
    return OpenAI(api_key=key, timeout=45.0, max_retries=1)


def _chat(endpoint: str, user_id: Optional[str], *, model: str, **kwargs):
    """Single place every Resume Lab OpenAI call goes through, so all of them are
    logged to ai_usage_log (cost dashboard + daily-budget backstop)."""
    t0 = time.time()
    resp = _client().chat.completions.create(model=model, **kwargs)
    log_ai_usage(
        user_id=user_id, endpoint=endpoint, model=model, response=resp,
        latency_ms=int((time.time() - t0) * 1000),
    )
    return resp


def _parse_options(raw: Optional[str], max_chars: int, source: str) -> List[BulletOption]:
    if not raw:
        raise ResumeAIError("OpenAI returned empty response")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ResumeAIError(f"Invalid JSON: {e}")
    arr = parsed.get("options", [])
    if not isinstance(arr, list) or not arr:
        raise ResumeAIError("No options returned")
    out = safe_options(arr, source, max_chars)
    if not out:
        raise ResumeAIError("Could not verify the edit. Please give a shorter factual description.")
    return out


def refine_bullet(text: str, domain: str, max_chars: int, user_id: Optional[str] = None) -> List[BulletOption]:
    text = (text or "").strip()
    if not text:
        raise ResumeAIError("Empty bullet")
    sys = _SHARED_RULES + (
        f"\nTASK: Rewrite the user's bullet into EXACTLY 3 stronger options, each <= {max_chars} characters.\n"
        f"Domain flavour: {domain or 'general management'}.\n"
        'OUTPUT JSON: {"options":[{"text":"...","rationale":"one short why"}, ... x3]}'
    )
    resp = _chat(
        "/resume/refine-bullet", user_id, model="gpt-4o",
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": f"Bullet: {text}"}],
        response_format={"type": "json_object"},
        temperature=0.6,
        max_tokens=500,
    )
    return _parse_options(resp.choices[0].message.content, max_chars, text)


def generate_bullets(role: str, task: str, result: str, domain: str, count: int, max_chars: int, user_id: Optional[str] = None) -> List[BulletOption]:
    role = (role or "").strip()
    if not role and not task and not result:
        raise ResumeAIError("Provide at least a role, task, or result")
    count = max(1, min(int(count or 3), 3))
    sys = _SHARED_RULES + (
        f"\nTASK: Generate {count} distinct bullet options from the context, each <= {max_chars} characters.\n"
        f"Domain flavour: {domain or 'general management'}.\n"
        'OUTPUT JSON: {"options":[{"text":"...","rationale":"one short why"}, ...]}'
    )
    user = f"Role: {role}\nTask: {task}\nResult: {result}"
    resp = _chat(
        "/resume/generate-bullets", user_id, model="gpt-4o",
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
        temperature=0.7,
        max_tokens=600,
    )
    return _parse_options(resp.choices[0].message.content, max_chars, " ".join([role, task or "", result or ""]))


def fit_bullet(text: str, max_chars: int, user_id: Optional[str] = None) -> List[BulletOption]:
    text = (text or "").strip()
    if not text:
        raise ResumeAIError("Empty bullet")
    sys = _SHARED_RULES + (
        f"\nTASK: Tighten the user's bullet to <= {max_chars} characters WITHOUT losing the impact or the numbers.\n"
        'Return 1 option. OUTPUT JSON: {"options":[{"text":"...","rationale":"what you trimmed"}]}'
    )
    # Tightening is a compress task — mini handles it well at a fraction of the cost.
    resp = _chat(
        "/resume/fit-bullet", user_id, model="gpt-4o-mini",
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": f"Bullet: {text}"}],
        response_format={"type": "json_object"},
        temperature=0.3,
        max_tokens=220,
    )
    return _parse_options(resp.choices[0].message.content, max_chars, text)


# ── Full-resume rebuild ──────────────────────────────────────────────────

_REBUILD_SYSTEM = _SHARED_RULES + """
TASK: The user pastes their existing résumé as raw text. Parse it and RESTRUCTURE the whole
thing into the MECE one-page B-school format, rewriting every bullet to the rules above
(one line, strong verb / number first, quantified, <= 120 chars). Keep the person's real facts
(names, companies, roles, dates, numbers) — do NOT invent employers, degrees, or fake metrics;
if a metric is missing leave the achievement without a fabricated number. Improve weak wording.

Map content into THIS exact JSON shape (use empty arrays / "" when a section is absent):
{
  "header": {"name":"","program":"","email":"","phone":"","linkedin":"","extra":""},
  "education": [{"degree":"","institute":"","board":"","score":"","year":""}],
  "academicAchievements": ["..."],
  "workExperience": [{"org":"","role":"","dates":"","meta":"","bullets":["..."]}],
  "internships": [{"org":"","role":"","dates":"","meta":"","bullets":["..."]}],
  "projects": [{"org":"","role":"","dates":"","meta":"","bullets":["..."]}],
  "positionsOfResponsibility": [{"org":"","role":"","year":"","bullets":["..."]}],
  "awards": ["..."],
  "certifications": [{"provider":"","title":"","year":""}],
  "extracurricular": [{"category":"","bullets":["..."]}],
  "additionalInfo": {"examScores":["..."], "skills":["..."], "hobbies":["..."]}
}
Return ONLY this JSON object. "program" = the MBA/PGDM line if present. "meta" = duration like "13 months".
"""


def _norm_str(v) -> str:
    return str(v).strip() if v is not None else ""


def _norm_bullets(v, cap: int = 8):
    if not isinstance(v, list):
        return []
    return [_norm_str(x).rstrip(".") for x in v if _norm_str(x)][:cap]


def _norm_exp(v):
    out = []
    if not isinstance(v, list):
        return out
    for it in v:
        if not isinstance(it, dict):
            continue
        out.append({
            "org": _norm_str(it.get("org")),
            "role": _norm_str(it.get("role")),
            "dates": _norm_str(it.get("dates")),
            "meta": _norm_str(it.get("meta")),
            "bullets": _norm_bullets(it.get("bullets")),
        })
    return out[:8]


def rebuild_resume(text: str, user_id: Optional[str] = None) -> dict:
    """Parse a raw résumé into the full MECE ResumeData JSON. Raises ResumeAIError."""
    text = (text or "").strip()
    if len(text) < 40:
        raise ResumeAIError("Paste your full résumé text (it looks too short).")
    if len(text) > 16000:
        text = text[:16000]

    resp = _chat(
        "/resume/rebuild", user_id, model="gpt-4o",
        messages=[
            {"role": "system", "content": _REBUILD_SYSTEM},
            {"role": "user", "content": text},
        ],
        response_format={"type": "json_object"},
        temperature=0.4,
        max_tokens=4000,  # a densely-packed CV rebuilds into a large JSON; avoid mid-object truncation
    )
    raw = resp.choices[0].message.content
    if not raw:
        raise ResumeAIError("OpenAI returned empty response")
    try:
        p = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ResumeAIError(f"Invalid JSON: {e}")

    h = p.get("header") or {}
    ai = p.get("additionalInfo") or {}
    edu = []
    for e in (p.get("education") or []):
        if isinstance(e, dict):
            edu.append({
                "degree": _norm_str(e.get("degree")), "institute": _norm_str(e.get("institute")),
                "board": _norm_str(e.get("board")), "score": _norm_str(e.get("score")),
                "year": _norm_str(e.get("year")),
            })
    certs = []
    for c in (p.get("certifications") or []):
        if isinstance(c, dict):
            certs.append({"provider": _norm_str(c.get("provider")), "title": _norm_str(c.get("title")), "year": _norm_str(c.get("year"))})
    extra = []
    for g in (p.get("extracurricular") or []):
        if isinstance(g, dict):
            extra.append({"category": _norm_str(g.get("category")), "bullets": _norm_bullets(g.get("bullets"))})

    def _list_str(v, cap=10):
        return [_norm_str(x) for x in v if _norm_str(x)][:cap] if isinstance(v, list) else []

    return {
        "header": {
            "name": _norm_str(h.get("name")), "program": _norm_str(h.get("program")),
            "email": _norm_str(h.get("email")), "phone": _norm_str(h.get("phone")),
            "linkedin": _norm_str(h.get("linkedin")), "extra": _norm_str(h.get("extra")),
        },
        "education": edu[:6],
        "academicAchievements": _norm_bullets(p.get("academicAchievements")),
        "workExperience": _norm_exp(p.get("workExperience")),
        "internships": _norm_exp(p.get("internships")),
        "projects": _norm_exp(p.get("projects")),
        "positionsOfResponsibility": [
            {"org": _norm_str(x.get("org")), "role": _norm_str(x.get("role")), "year": _norm_str(x.get("year")), "bullets": _norm_bullets(x.get("bullets"))}
            for x in (p.get("positionsOfResponsibility") or []) if isinstance(x, dict)
        ][:8],
        "awards": _norm_bullets(p.get("awards"), 12),
        "certifications": certs[:12],
        "extracurricular": extra[:8],
        "additionalInfo": {
            "examScores": _norm_bullets(ai.get("examScores"), 6),
            "skills": _list_str(ai.get("skills")),
            "hobbies": _list_str(ai.get("hobbies")),
        },
    }


# CV Pointer Lab. A maximum is a ceiling, never a target.

def generate_points(achievement: str, domain: str, max_chars: int, count: int = 3, instructions: str = "", user_id: Optional[str] = None) -> dict:
    """Return up to three source-checked edits, or ask for a missing fact."""
    achievement = (achievement or "").strip()
    if len(achievement) < 3:
        raise ResumeAIError("Describe your achievement in a few words first.")
    count = max(1, min(int(count or 3), 3))
    sys = _SHARED_RULES.replace(
        "When a metric is missing, keep it qualitative. No placeholders.",
        "Where scope is missing, suggest plausible example figures on existing nouns in the first two drafts. "
        "Wrap each suggested number alone in double brackets, e.g. coordinated [[5]] speakers and [[30]] volunteers. "
        "Never bracket, change or omit numbers the user supplied. Keep the last draft qualitative if no figures were supplied. "
        "Removing bracketed numbers must leave a complete, true line. Never invent a new outcome or responsibility."
    ) + (
        f"Return up to {count} concise one-line options, each at most {max_chars} characters. "
        "When the action is unclear request clarification. "
        'Output JSON {"options":[{"text":"..."}]} or {"clarify":true}.'
    )
    user = json.dumps({"achievement": achievement, "domain": domain,
                       "style_only": (instructions or "")[:800]}, ensure_ascii=False)
    resp = _chat(
        "/resume/point", user_id, model="gpt-4o",
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
        temperature=0.7,
        max_tokens=600,
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ResumeAIError(f"Invalid JSON: {e}")
    if not isinstance(parsed, dict):
        raise ResumeAIError("Could not read the rewrite. Please try again.")
    options = point_options(parsed.get("options"), achievement, max_chars, count)
    if not options and not parsed.get("clarify") and len(achievement.split()) >= 4:
        options = safe_options([{"text": achievement}], achievement, max_chars, 1)
        if options:
            options[0]["rationale"] = "Original wording retained. I couldn’t verify the proposed changes."
    if not options:
        return {"options": [], "clarify": "What did you personally do? Give one short action and its context. A result is optional."}
    return {"options": options, "clarify": None}
