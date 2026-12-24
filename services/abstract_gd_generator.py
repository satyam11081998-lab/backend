"""
Abstract GD brief generator.

Unlike news briefs (fact-driven), abstract GD topics ("Black or White",
"The glass is half full", "Zero") are NOT about facts — they test lateral,
critical thinking. This generator produces a brief that TEACHES the candidate
how to crack THIS abstract topic AND, by repetition, how to crack any abstract
topic: multiple interpretations, a divergent idea-pool, structured lenses,
balanced positions, analogies to cite, a model structure, and pitfalls.

Uses GPT-4o (user-facing). Generated on demand; the caller may cache.
"""

import os
import json
import time
from typing import TypedDict, List, Optional
from openai import OpenAI

from services.ai_usage import log_ai_usage
from services.ai_providers import chat_with_fallback
from services.model_json import parse_model_json
from services.gd_research import fetch_topic_dossier


class AbstractFramework(TypedDict):
    name: str
    when_to_use: str
    dimensions: List[str]


class TimelineBlock(TypedDict):
    past: str
    present: str
    future: str


class NotableVoice(TypedDict):
    speaker: str
    context: str
    take: str


class ReadingLink(TypedDict):
    title: str
    url: str
    source: str
    takeaway: str


class GeneratedAbstractBrief(TypedDict):
    topic: str
    timeline: TimelineBlock
    notable_voices: List[NotableVoice]
    further_reading: List[ReadingLink]
    related_topics: List[str]
    interpretations: List[str]    # 2-3 ways to read the abstract phrase
    frameworks: List[AbstractFramework]  # 3-4 ready-to-use multi-stakeholder / time / ethics frameworks
    entry_tactics: List[str]      # 3-5 exact ways to enter the GD smoothly without stopping
    idea_pool: List[str]          # 6-8 divergent associations to seed discussion
    lenses: List[str]             # structured perspectives applied to THIS topic
    balanced_for: List[str]       # points on one side
    balanced_against: List[str]   # points on the other side
    analogies: List[str]          # examples / stories / analogies to cite
    sample_structure: List[str]   # a model open -> build -> conclude flow
    pitfalls: List[str]           # what weak candidates do
    opening_lines: List[str]
    closing_lines: List[str]


class AbstractBriefError(Exception):
    pass


ABSTRACT_SYSTEM_PROMPT = """You are an elite Group Discussion coach for top Indian MBA/PGDM placements
(targets: McKinsey, BCG, Bain, IB, FMCG strategy, and internal campus/company GD shortlists).

You are given ANY GD topic — it may be:
- An ABSTRACT prompt (e.g. "Black or White", "The glass is half full", "Zero")
- A BUSINESS, ECONOMY, HR, TECH, POLICY, or INTERNAL company/campus GD topic not in daily news
  (e.g. "Is GST helping or hurting small businesses?", "Should AI replace recruiters?",
  "Company growth vs employee ethics").

Your job is to give the candidate a HIGH-REASONING, ROOM-READY GD PLAYBOOK for this exact topic —
never generic textbook filler. Everything must be sharp, concrete, Indian-business-literate where
relevant, and immediately speakable in a 10-minute competitive GD room.

Produce strict JSON with these EXACT keys:

1. interpretations (2-3 strings):
   Genuinely distinct ways to decode/frame the topic (for abstract prompts: literal, metaphorical,
   contrarian; for domain/internal topics: the 2-3 real underlying strategic questions hidden inside
   the prompt).

2. frameworks (3-4 objects — the 3 to 4 mental frameworks the candidate should carry into the room):
   Choose ANY 3–4 analytical frameworks that give the highest insight for THIS specific topic
   (do NOT repeat the same canned list — dynamically pick from consulting, strategy, policy,
   and first-principles lenses such as: S-V-B-E-F + Time (Stakeholders, Value, Business, Ethics,
   Feasibility, Short vs Long Term), PESTLE, Unit Economics & Margin, Competitive Moats,
   Incentives & Second-Order Effects, Macro vs Micro, Formal vs Informal / Tier-1 vs Tier-2 India,
   or Literal / Metaphorical / Contrarian):
   Each framework object MUST have:
   - "name": crisp title (e.g. "Unit Economics & Market Structure" or "Incentives & Second-Order Effects")
   - "when_to_use": 1 sentence telling the candidate when to pull this framework out in the GD
   - "dimensions": 3-4 concrete bullets formatted as "Dimension: crisp, topic-specific argument with mechanism or real example"
     (15–28 words each, zero fluff).

3. entry_tactics (5 strings — WHAT TO SAY IF SOMEONE HAS ALREADY STARTED THE GD):
   Give 5 exact, natural spoken bridges for entering a live room without interrupting awkwardly:
   - "Build on a speaker: <1-2 sentence spoken bridge adding a new dimension to an early point>"
   - "Add a missing perspective: <1-2 sentence shift to an overlooked stakeholder or lens>"
   - "Disagree respectfully: <1-2 sentence nuanced distinction without confrontation>"
   - "Connect two opposing sides: <1-2 sentence reconciliation of both camps>"
   - "Steer back on track: <1-2 sentence reset bringing a drifting GD back to the core question>"

4. opening_lines (3 strings — WHAT TO SAY AS YOUR OPENING):
   3 distinct, adaptable 2-3 sentence opening pitches (1. Balanced/Multi-Perspective Open,
   2. Definition/Framing Open, 3. Business/Stakeholder Open) tailored specifically to this topic.

5. closing_lines (3 strings — HOW TO CLOSE WITH SYNTHESIS):
   3 adaptable 2-3 sentence synthesis closings (1. Balanced Verdict, 2. Solution/Implementation Path,
   3. Future/Stakeholder Sustainability) that unify the room without repeating the opening.

6. lenses (4-6 strings):
   Concise single-line perspective prompts ("Lens: specific point") complementing the frameworks.

7. idea_pool (6-8 strings):
   Divergent angles across business, economy, technology, society, psychology, governance, ethics.

8. balanced_for (3-4 strings) and balanced_against (3-4 strings):
   Steelman BOTH sides with concrete mechanisms (never straw-men).

9. analogies (3-4 strings):
   Concrete real-world Indian/global business cases, policy shifts, or vivid analogies to cite.

10. sample_structure (4-6 strings):
    Step-by-step flow from Opening Frame -> Multi-Framework Build -> Counter-Integration -> Closing Synthesis.

11. pitfalls (3-4 strings):
    Specific mistakes weak candidates make on THIS topic.

12. timeline (object with keys "past", "present", "future"):
    Make the candidate deeply informed on the trajectory of the topic:
    - "past": origins, historical turning points, or philosophical/policy roots (1-2 crisp sentences).
    - "present": latest real-world developments, numbers, or live debate today (1-2 crisp sentences).
    - "future": expected trajectory over the next 2-5 years and what will decide it (1-2 crisp sentences).

13. notable_voices (3-4 objects — what smart thinkers, philosophers, economists, leaders, or editorials said):
    Each object: {"speaker": "Name / Publication", "context": "Philosopher / Economist / Editorial / Industry leader", "take": "Crisp 1-2 sentence insight or quote-accurate paraphrase."}
    - For abstract topics: cite classic/modern thinkers & philosophers (e.g. Aristotle, Seneca, Kahneman, Tagore, Taleb, Drucker, Amartya Sen) where genuinely relevant.
    - For business/policy/tech topics: cite credible economists, regulators, founders, or respected editorials. Never invent fake quotes.

14. related_topics (4-5 strings):
    Broader or adjacent GD topics that naturally expand from this prompt (so the candidate can explore connected debates and not stay narrow).

STYLE: Punchy, scannable, well-read, and room-ready — NEVER write walls of text.
- Keep every dimension, idea_pool item, lens, balanced point, analogy, and pitfall crisp (15–28 words max, one sharp sentence).
- Keep opening_lines, closing_lines, and entry_tactics natural and speakable in 10–15 seconds (1–2 crisp sentences each).
- Use Indian English where natural. Stay balanced — never preach a single verdict.

OUTPUT: strictly a valid JSON object with EXACTLY these keys:
{
  "timeline": {"past": "...", "present": "...", "future": "..."},
  "notable_voices": [
    {"speaker": "...", "context": "...", "take": "..."}
  ],
  "related_topics": ["...", "...", "...", "..."],
  "interpretations": [...],
  "frameworks": [
    {
      "name": "...",
      "when_to_use": "...",
      "dimensions": ["...", "...", "..."]
    }
  ],
  "entry_tactics": [...],
  "idea_pool": [...],
  "lenses": [...],
  "balanced_for": [...],
  "balanced_against": [...],
  "analogies": [...],
  "sample_structure": [...],
  "pitfalls": [...],
  "opening_lines": [...],
  "closing_lines": [...]
}
"""


def generate_abstract_brief(topic: str, supabase=None) -> GeneratedAbstractBrief:
    # A provider-agnostic gate. Gating on OPENAI_API_KEY specifically would break
    # this the moment that key is removed to stop OpenAI spend — even though the
    # chain would have served the call on Gemini. chat_with_fallback() decides
    # which key is actually needed.
    if not any(os.environ.get(k, "").strip() for k in ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY")):
        raise AbstractBriefError("No AI provider key is configured")
    topic = (topic or "").strip()
    if not topic:
        raise AbstractBriefError("Empty topic")
    if len(topic) > 160:
        raise AbstractBriefError("Topic too long")

    dossier = fetch_topic_dossier(topic, supabase=supabase)
    research_block = ""
    if dossier.get("briefing"):
        research_block = (
            "\n\nLIVE WEB & EDITORIAL RESEARCH DOSSIER (ground your facts, timeline, voices, and present context here):\n"
            + dossier["briefing"]
        )

    user_message = (
        f'GD TOPIC: "{topic}"{research_block}\n\n'
        "Generate a complete, well-read, high-reasoning GD playbook for an MBA/placement candidate "
        "preparing to discuss this topic in a competitive Group Discussion. Include Past/Present/Expected Future, "
        "notable thinkers/philosophers/editorials, related GD topics, 3-4 frameworks, entry tactics, openings, and closings."
    )

    try:
        t0 = time.time()
        response, used_model, _prov = chat_with_fallback(
            "abstract_brief",
            messages=[
                {"role": "system", "content": ABSTRACT_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            temperature=0.5,
            max_tokens=3800,  # richer timeline + notable voices + related topics + frameworks without truncation
        )
        log_ai_usage(endpoint="/news/abstract-brief", model=used_model, response=response,
                     latency_ms=int((time.time() - t0) * 1000))
    except Exception as e:
        raise AbstractBriefError(f"Abstract brief call failed: {type(e).__name__}: {e}")

    raw = response.choices[0].message.content
    if not raw:
        raise AbstractBriefError("AI returned empty response")
    try:
        parsed = parse_model_json(raw)
    except (json.JSONDecodeError, ValueError) as e:
        raise AbstractBriefError(f"Model returned invalid JSON: {e}")

    def _list(key: str, cap: int) -> List[str]:
        vals = parsed.get(key, [])
        if not isinstance(vals, list):
            return []
        return [str(v).strip() for v in vals if str(v).strip()][:cap]

    frameworks: List[AbstractFramework] = []
    raw_fw = parsed.get("frameworks", [])
    if isinstance(raw_fw, list):
        for item in raw_fw[:4]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            when = str(item.get("when_to_use") or "").strip()
            dims_raw = item.get("dimensions", [])
            dims = (
                [str(d).strip() for d in dims_raw if str(d).strip()][:5]
                if isinstance(dims_raw, list)
                else []
            )
            if name and dims:
                frameworks.append({"name": name, "when_to_use": when, "dimensions": dims})

    raw_tl = parsed.get("timeline")
    timeline: TimelineBlock = {
        "past": str(raw_tl.get("past") or "").strip() if isinstance(raw_tl, dict) else "",
        "present": str(raw_tl.get("present") or "").strip() if isinstance(raw_tl, dict) else "",
        "future": str(raw_tl.get("future") or "").strip() if isinstance(raw_tl, dict) else "",
    }

    notable_voices: List[NotableVoice] = []
    raw_voices = parsed.get("notable_voices", [])
    if isinstance(raw_voices, list):
        for item in raw_voices[:4]:
            if not isinstance(item, dict):
                continue
            speaker = str(item.get("speaker") or "").strip()
            context = str(item.get("context") or "").strip()
            take = str(item.get("take") or "").strip()
            if speaker and take:
                notable_voices.append({"speaker": speaker, "context": context, "take": take})

    further_reading: List[ReadingLink] = [
        {
            "title": str(link.get("title") or "").strip(),
            "url": str(link.get("url") or "").strip(),
            "source": str(link.get("source") or "").strip(),
            "takeaway": str(link.get("takeaway") or "").strip(),
        }
        for link in (dossier.get("verified_links") or [])[:6]
        if str(link.get("url") or "").startswith("http") and str(link.get("title") or "").strip()
    ]

    result: GeneratedAbstractBrief = {
        "topic": topic,
        "timeline": timeline,
        "notable_voices": notable_voices,
        "further_reading": further_reading,
        "related_topics": _list("related_topics", 5),
        "interpretations": _list("interpretations", 3),
        "frameworks": frameworks,
        "entry_tactics": _list("entry_tactics", 5),
        "idea_pool": _list("idea_pool", 8),
        "lenses": _list("lenses", 6),
        "balanced_for": _list("balanced_for", 4),
        "balanced_against": _list("balanced_against", 4),
        "analogies": _list("analogies", 4),
        "sample_structure": _list("sample_structure", 6),
        "pitfalls": _list("pitfalls", 4),
        "opening_lines": _list("opening_lines", 3),
        "closing_lines": _list("closing_lines", 3),
    }

    # Minimal validity: must have at least interpretations + (frameworks or idea_pool).
    if not result["interpretations"] or (not result["idea_pool"] and not result["frameworks"]):
        raise AbstractBriefError("Brief missing core fields (interpretations/frameworks)")
    return result
