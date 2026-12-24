"""
Live GD topic research — grounds briefs in verified web articles, editorials,
blogs, historical context, and real quotes/thinkers without fabricating URLs.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from services.ai_providers import openai_client
from services.ai_usage import log_ai_usage

_LINK_RE = re.compile(r"\(?\[([^\]]*)\]\((https?://[^)\s]+)\)\)?")
_STOPWORDS = {
    "about", "after", "against", "among", "between", "could", "doing", "every",
    "from", "have", "helping", "hurting", "india", "into", "more", "most",
    "should", "some", "that", "their", "them", "there", "these", "this",
    "those", "through", "versus", "what", "when", "where", "which", "while",
    "will", "with", "would", "your",
}


def _clean_url(url: str) -> str:
    cleaned = re.sub(
        r"([?&])utm_source=openai(&|$)",
        lambda m: m.group(1) if m.group(2) else "",
        (url or "").strip(),
    ).rstrip("?&")
    return cleaned


def _domain(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").replace("www.", "")
    except Exception:
        return ""


def _strip_links(s: str) -> str:
    return re.sub(r"\s{2,}", " ", _LINK_RE.sub("", s or "")).strip()


def _topic_keywords(topic: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]{3,}", (topic or "").lower())
    return [w for w in words if w not in _STOPWORDS][:8]


def fetch_matching_headlines(supabase, topic: str, exclude_id: Optional[str] = None, limit: int = 4) -> List[Dict[str, str]]:
    """Find recent real headlines in Supabase related to the topic (zero model cost)."""
    if supabase is None:
        return []
    kws = _topic_keywords(topic)
    if not kws:
        return []
    try:
        res = (
            supabase.table("news_headlines")
            .select("id,title,source_name,source_url,published_at")
            .order("published_at", desc=True)
            .limit(80)
            .execute()
        )
        rows = res.data or []
    except Exception:
        return []

    scored = []
    kw_set = set(kws)
    for row in rows:
        if exclude_id and row.get("id") == exclude_id:
            continue
        url = (row.get("source_url") or "").strip()
        title = (row.get("title") or "").strip()
        if not url or not title:
            continue
        title_words = set(re.findall(r"[a-zA-Z0-9]{3,}", title.lower()))
        overlap = len(kw_set & title_words)
        if overlap > 0:
            scored.append((overlap, row))

    scored.sort(key=lambda item: item[0], reverse=True)
    out: List[Dict[str, str]] = []
    for _, r in scored[:limit]:
        out.append({
            "headline_id": r["id"],
            "title": r["title"],
            "url": r["source_url"],
            "source": r.get("source_name") or _domain(r["source_url"]),
            "takeaway": f"Recent coverage from {r.get('source_name') or 'news'}.",
        })
    return out


def fetch_topic_dossier(
    topic: str,
    description: Optional[str] = None,
    supabase=None,
    exclude_headline_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Gather live web grounding (news, editorials, blogs, past-present-future facts,
    thinker/philosopher viewpoints) + verified citation URLs for any GD topic.

    Never raises: degrades to matching Supabase headlines or empty dossier on timeout/error.
    """
    related_news = fetch_matching_headlines(supabase, topic, exclude_id=exclude_headline_id)
    verified_links: List[Dict[str, str]] = [
        {
            "title": item["title"],
            "url": item["url"],
            "source": item["source"],
            "takeaway": item["takeaway"],
        }
        for item in related_news
    ]
    seen_urls = {item["url"] for item in verified_links}

    cli = openai_client()
    if cli is None or not (topic or "").strip():
        return {"briefing": "", "verified_links": verified_links, "related_news": related_news}

    desc_line = f"\nContext: {description.strip()}" if description and description.strip() else ""
    prompt = (
        f'Research this MBA Group Discussion topic thoroughly: "{topic.strip()}"{desc_line}\n\n'
        "Provide a concise, well-read research dossier covering:\n"
        "1. PAST -> PRESENT -> EXPECTED FUTURE: key historical roots/milestones, latest 2025-2026 facts/numbers/events, "
        "and where experts/policy/industry expect it to move next.\n"
        "2. CREDIBLE VOICES & QUOTES: what respected economists, business leaders, philosophers, thinkers, or major "
        "editorials/blogs have argued on this (include exact source/speaker names).\n"
        "3. KEY READING: rely on reputable news, policy reports, thoughtful blogs/essays, or philosophical/editorial pieces.\n"
        "Keep the summary factual, crisp, and grounded in cited sources."
    )

    search_cli = cli.with_options(timeout=22.0, max_retries=0) if hasattr(cli, "with_options") else cli
    model = (os.getenv("OPENAI_GD_MODEL") or "gpt-4.1").strip()
    texts: List[str] = []

    for tool_type in ("web_search", "web_search_preview"):
        try:
            t0 = time.time()
            resp = search_cli.responses.create(
                model=model,
                tools=[{"type": tool_type}],
                input=prompt,
            )
            log_ai_usage(
                endpoint="/news/gd-research",
                model=model,
                response=resp,
                latency_ms=int((time.time() - t0) * 1000),
            )
            for item in getattr(resp, "output", None) or []:
                if getattr(item, "type", "") != "message":
                    continue
                for part in getattr(item, "content", None) or []:
                    part_text = getattr(part, "text", "") or ""
                    if part_text:
                        texts.append(part_text)
                    spans = []
                    pos = 0
                    for ln in part_text.splitlines(keepends=True):
                        spans.append((pos, pos + len(ln), ln))
                        pos += len(ln)
                    for ann in getattr(part, "annotations", None) or []:
                        if getattr(ann, "type", "") != "url_citation":
                            continue
                        url = _clean_url(getattr(ann, "url", "") or "")
                        if not url.startswith("http") or url in seen_urls:
                            continue
                        seen_urls.add(url)
                        start = getattr(ann, "start_index", 0) or 0
                        line = next((ln for a0, b0, ln in spans if a0 <= start < b0), "")
                        takeaway = _strip_links(line)[:160]
                        title = (getattr(ann, "title", "") or _domain(url)).strip()
                        verified_links.append({
                            "title": title,
                            "url": url,
                            "source": _domain(url) or "Source",
                            "takeaway": takeaway or f"Background reading from {_domain(url) or 'web'}.",
                        })
            if not texts and getattr(resp, "output_text", None):
                texts.append(resp.output_text)
            break
        except Exception as e:
            print(f"[gd_research] {tool_type} failed: {type(e).__name__}: {e}")
            continue

    briefing = _strip_links("\n".join(texts))[:3500]
    return {
        "briefing": briefing,
        "verified_links": verified_links[:6],
        "related_news": related_news,
    }
