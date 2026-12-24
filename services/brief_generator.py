"""
GD Brief generator service.
Takes a classified news headline and generates a full Group Discussion brief
using OpenAI GPT-4o (premium model — this is user-facing output).

The brief includes:
- GD type classification (Abstract / Case-based / Opinion / Trend-analytical)
- 2-3 likely question framings
- 4-5 smart angles (non-obvious perspectives)
- 4-5 concrete data points (numbers + sources)
- 2-3 opening lines (how to start the discussion)
- 3-4 counter-arguments (what the other side would say)
- 2-3 closing lines (how to wrap)
- Neutral context summary (a substantive 5-7 sentence paragraph)

Designed for Indian MBA / PGDM students preparing for placement GDs at
top consulting, IB, and FMCG firms.
"""

import os
import json
import time
from typing import TypedDict, List, Optional, Dict, Any
from openai import OpenAI

from services.ai_usage import log_ai_usage
from services.ai_providers import chat_with_fallback
from services.model_json import parse_model_json


class GeneratedBrief(TypedDict):
    """The structured brief returned to the frontend."""
    summary: str
    gd_type: str                    # "Abstract" | "Case-based" | "Opinion" | "Trend-analytical"
    likely_questions: List[str]     # 2-3 question framings
    smart_angles: List[str]         # 4-5 non-obvious perspectives
    data_points: List[str]          # 4-5 concrete numbers with attribution
    opening_lines: List[str]        # 2-3 ways to start
    counter_arguments: List[str]    # 3-4 opposing views
    closing_lines: List[str]        # 2-3 ways to wrap
    timeline: Dict[str, str]
    notable_voices: List[Dict[str, str]]
    further_reading: List[Dict[str, str]]
    related_topics: List[str]


class BriefGenerationError(Exception):
    """Raised when OpenAI fails to produce a valid brief."""
    pass


BRIEF_SYSTEM_PROMPT = """You are an elite GD coach for top Indian MBA/PGDM placement preparation.
Your students target McKinsey, BCG, Bain, top investment banks, and FMCG strategy roles.

Given a news headline, you generate a complete GD brief that helps a candidate walk into
a 10-minute Group Discussion with:
- A clear understanding of how this topic might be framed as a GD question
- Non-obvious perspectives that make them stand out
- Concrete data they can cite with confidence  
- Strong opening and closing lines
- Counter-arguments so they aren't blindsided

QUALITY STANDARDS — read carefully:

1. SMART ANGLES must use multi-perspective frameworks (pick the 4–5 strongest angles across:
   Customer/User impact, Company/Business economics, Industry/Competitor shifts,
   Short-term friction vs. Long-term structural value, and Ethical integrity/Governance).
   Label each angle clearly by its lens, e.g. "[Customer vs. Company] ...", "[Short vs. Long-term] ...",
   "[Ethical / Governance] ...", "[Mid-GD Entry Pivot] How to jump in when the room stalls: ...".
   Never write obvious fluff like "this is good for the economy."

2. DATA POINTS must be REAL and CITED. If unsure of exact figure, give a defensible
   ballpark with the source. Example: "India's fintech market reached ~$84B in 2024
   (per BCG-Matrix report)." NEVER fabricate specific numbers — if you don't know
   precise figures, use phrases like "industry estimates suggest" with a reasonable
   range.

3. COUNTER-ARGUMENTS must be the STRONGEST possible version of opposition. Don't
   make straw men. Steelman the other side.

4. OPENING LINES must be ready-to-speak 2–3 sentence scripts that set a winning frame
   or stakeholder split immediately (including how to enter smoothly without hesitating).
   Examples: "[Framing Open] Let me start by separating two questions here..." or
   "[Stakeholder Open] Three forces are converging across customers, firms, and regulators...".

5. CLOSING LINES must SYNTHESIZE, not summarize. Pull together threads, name the
   central tension, and leave the panel with a decisive, balanced takeaway.

6. SUMMARY — this is the candidate's context anchor. It must be a substantive,
   NEUTRAL paragraph (about 5-7 sentences, 120-180 words), not a one-liner. Give:
   (a) what actually happened, (b) the essential background needed to understand it,
   (c) why it is GD-relevant, and (d) the central tension. Represent the issue
   FAIRLY — state the genuine positions on each side at a factual level; do NOT take
   a side, editorialise, pre-judge the "right" answer, or flatten the debate into a
   single viewpoint. A candidate reading only the summary must come away with an
   accurate, balanced picture of the topic — never a distorted or mis-framed one.

GD TYPE CLASSIFICATION:
- "Abstract" — topic is broad/philosophical (e.g., "Is regulation always bad?")
- "Case-based" — topic requires applying frameworks (e.g., "Should Reliance enter X?")
- "Opinion" — explicit ban/should/allow framing (e.g., "Should crypto be banned in India?")
- "Trend-analytical" — about predicting/explaining a shift (e.g., "Where is Indian retail going?")

LANGUAGE: Confident, sharp, formal. Indian English (lakh/crore where appropriate).
Avoid corporate clichés. No "synergies", "leverage", "unlock value" without specificity.

OUTPUT FORMAT: valid JSON object with these exact keys:
{
  "summary": "A substantive, neutral context paragraph (about 5-7 sentences / 120-180 words): what happened, the essential background, why it matters for the GD, and the central tension — fairly stated, without taking a side or omitting the opposing position",
  "gd_type": "Abstract" | "Case-based" | "Opinion" | "Trend-analytical",
  "timeline": {
    "past": "1-2 sentences on historical roots / prior policy or market shifts leading up to this.",
    "present": "1-2 sentences on current numbers, facts, and live stakes today.",
    "future": "1-2 sentences on expected 2-5 year trajectory and next triggers."
  },
  "notable_voices": [
    {"speaker": "Economist / Regulator / Editorial / Leader", "context": "Role or publication", "take": "1-2 sentence synthesis of their argument or quote."}
  ],
  "related_topics": ["broader GD topic 1", "broader GD topic 2", "broader GD topic 3", "broader GD topic 4"],
  "likely_questions": ["question 1", "question 2", "question 3"],
  "smart_angles": ["angle 1", "angle 2", "angle 3", "angle 4"],
  "data_points": ["data point 1 with source", "data point 2 with source", ...],
  "opening_lines": ["opening 1", "opening 2"],
  "counter_arguments": ["counter 1", "counter 2", "counter 3"],
  "closing_lines": ["closing 1", "closing 2"]
}
"""


def generate_brief(
    headline_title: str,
    headline_description: Optional[str],
    headline_source: str,
    headline_keywords: List[str],
    headline_category: str,
    dossier: Optional[Dict[str, Any]] = None,
) -> GeneratedBrief:
    """
    Generate a full GD brief for a specific news headline.
    
    Uses GPT-4o (premium model) because output is shown directly to the user.
    Typical cost: ₹2-4 per brief.
    
    Raises BriefGenerationError on any failure. Caller should handle gracefully.
    """
    # A provider-agnostic gate. Gating on OPENAI_API_KEY specifically would break
    # this the moment that key is removed to stop OpenAI spend — even though the
    # chain would have served the call on Gemini. chat_with_fallback() decides
    # which key is actually needed.
    if not any(os.environ.get(k, "").strip() for k in ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY")):
        raise BriefGenerationError("No AI provider key is configured")
    
    if not headline_title or not headline_title.strip():
        raise BriefGenerationError("Empty headline title")
    
    # Build user message with all context the AI needs
    context_parts = [
        f"HEADLINE: {headline_title}",
    ]
    if headline_description:
        context_parts.append(f"DESCRIPTION: {headline_description}")
    if headline_source:
        context_parts.append(f"SOURCE: {headline_source}")
    if headline_keywords:
        context_parts.append(f"TOPIC TAGS: {', '.join(headline_keywords)}")
    if headline_category:
        context_parts.append(f"CATEGORY: {headline_category}")
    if dossier and dossier.get("briefing"):
        context_parts.append(
            "\nLIVE WEB & EDITORIAL RESEARCH DOSSIER (use to ground Past/Present/Future, credible voices/editorials, and numbers):\n"
            + str(dossier["briefing"])
        )

    context_parts.append(
        "\nGenerate a complete, deeply informed GD brief for an MBA candidate preparing to discuss "
        "this topic in a 10-minute placement Group Discussion."
    )
    
    user_message = "\n".join(context_parts)

    try:
        t0 = time.time()
        # User-facing brief -> defaults to OpenAI gpt-4o for quality ("gd_brief"),
        # but the admin can toggle it to Groq to A/B cost. Any Groq/JSON error falls
        # back to OpenAI automatically, so a toggle can never break brief generation.
        response, used_model, _prov = chat_with_fallback(
            "gd_brief",
            messages=[
                {"role": "system", "content": BRIEF_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            temperature=0.4,
            max_tokens=2800,  # timeline + voices + related topics + framework angles without truncation
        )
        log_ai_usage(endpoint="/news/briefs", model=used_model, response=response,
                     latency_ms=int((time.time() - t0) * 1000))
    except Exception as e:
        raise BriefGenerationError(f"Brief generation call failed: {type(e).__name__}: {e}")
    
    raw_content = response.choices[0].message.content
    if not raw_content:
        raise BriefGenerationError("OpenAI returned empty response")
    
    try:
        # Tolerant parse: Gemini may fence or wrap the object (see model_json).
        parsed = parse_model_json(raw_content)
    except (json.JSONDecodeError, ValueError) as e:
        raise BriefGenerationError(f"Model returned invalid JSON: {e}")
    
    summary = str(parsed.get("summary") or headline_title).strip()
    if not summary:
        raise BriefGenerationError("Brief missing summary")

    allowed_types = {"Abstract", "Case-based", "Opinion", "Trend-analytical"}
    gd_type_raw = str(parsed.get("gd_type") or "Case-based").strip()
    gd_type_lower = gd_type_raw.lower()
    if "abstract" in gd_type_lower:
        gd_type = "Abstract"
    elif "case" in gd_type_lower:
        gd_type = "Case-based"
    elif "opinion" in gd_type_lower or "ban" in gd_type_lower:
        gd_type = "Opinion"
    elif "trend" in gd_type_lower or "predict" in gd_type_lower:
        gd_type = "Trend-analytical"
    else:
        gd_type = "Case-based"

    def _get_list(key_names: List[str], max_items: int) -> List[str]:
        for k in key_names:
            v = parsed.get(k)
            if isinstance(v, list) and v:
                return [str(x).strip() for x in v if str(x).strip()][:max_items]
            elif isinstance(v, str) and v.strip():
                return [v.strip()]
        return []

    raw_tl = parsed.get("timeline")
    timeline = {
        "past": str(raw_tl.get("past") or "").strip() if isinstance(raw_tl, dict) else "",
        "present": str(raw_tl.get("present") or "").strip() if isinstance(raw_tl, dict) else "",
        "future": str(raw_tl.get("future") or "").strip() if isinstance(raw_tl, dict) else "",
    }
    notable_voices: List[Dict[str, str]] = []
    for item in (parsed.get("notable_voices") or [])[:4]:
        if not isinstance(item, dict):
            continue
        speaker = str(item.get("speaker") or "").strip()
        context = str(item.get("context") or "").strip()
        take = str(item.get("take") or "").strip()
        if speaker and take:
            notable_voices.append({"speaker": speaker, "context": context, "take": take})

    further_reading: List[Dict[str, str]] = [
        {
            "title": str(link.get("title") or "").strip(),
            "url": str(link.get("url") or "").strip(),
            "source": str(link.get("source") or "").strip(),
            "takeaway": str(link.get("takeaway") or "").strip(),
        }
        for link in ((dossier or {}).get("verified_links") or [])[:6]
        if str(link.get("url") or "").startswith("http") and str(link.get("title") or "").strip()
    ]

    return {
        "summary": summary,
        "gd_type": gd_type,
        "likely_questions": _get_list(["likely_questions", "questions"], 3),
        "smart_angles": _get_list(["smart_angles", "angles", "points_for"], 5),
        "data_points": _get_list(["data_points", "data", "facts"], 5),
        "opening_lines": _get_list(["opening_lines", "openings", "how_to_open"], 3),
        "counter_arguments": _get_list(["counter_arguments", "counterarguments", "counters", "points_against"], 4),
        "closing_lines": _get_list(["closing_lines", "closings", "how_to_close"], 3),
        "timeline": timeline,
        "notable_voices": notable_voices,
        "further_reading": further_reading,
        "related_topics": _get_list(["related_topics", "related"], 5),
    }