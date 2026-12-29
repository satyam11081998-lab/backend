"""
Daily blog (services/growth/daily_blog.py + telegram_review.py). Standard library only:

    python -m tests.test_daily_blog

No network, no keys: research, the writer, the critic and Telegram are fakes, and a FakeSupabase
stands in for PostgREST. Pinned here: which topics are allowed; that research keeps facts however
the model formats them and links them to the pages the search read (supports, publisher, figures on
the page); that an invented number is caught and repaired; that the run keeps going until a topic
works; one post per IST day; and the Telegram review loop (publish / another / reject, admin chat
only, secret token).
"""

import json
import re
import os
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import _sdk_stubs  # noqa: E402

_sdk_stubs.install()
try:  # pragma: no cover - fastapi only for HTTPException in imported modules
    import fastapi  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import types as _t
    _f = _t.ModuleType("fastapi")

    class HTTPException(Exception):
        def __init__(self, status_code: int, detail: str = ""):
            super().__init__(detail)
            self.status_code, self.detail = status_code, detail

    _f.HTTPException = HTTPException
    sys.modules["fastapi"] = _f

from services.growth import daily_blog as db  # noqa: E402
from services.growth import telegram_review as tg  # noqa: E402

NOW = datetime(2026, 10, 6, 1, 30, tzinfo=timezone.utc)  # 07:00 IST


# ---------------------------------------------------------------------------- fakes
class _Q:
    def __init__(self, sb, name):
        self.sb, self.name, self.filters, self._limit, self._insert, self._update = sb, name, [], None, None, None

    def select(self, *_a, **_k):
        return self

    def eq(self, col, val):
        self.filters.append(lambda r: r.get(col) == val)
        return self

    def gte(self, col, val):
        self.filters.append(lambda r: str(r.get(col) or "") >= str(val))
        return self

    def order(self, *_a, **_k):
        return self

    def limit(self, n):
        self._limit = n
        return self

    def insert(self, row):
        self._insert = row
        return self

    def update(self, patch):
        self._update = patch
        return self

    def execute(self):
        rows = self.sb.tables.setdefault(self.name, [])
        if self._insert is not None:
            row = dict(self._insert, id=f"id{len(rows) + 1}", created_at=self.sb.now.isoformat())
            rows.append(row)
            return SimpleNamespace(data=[row])
        out = [r for r in rows if all(f(r) for f in self.filters)]
        if self._update is not None:
            for r in out:
                r.update(json.loads(json.dumps(self._update)))
            return SimpleNamespace(data=out)
        out = sorted(out, key=lambda r: str(r.get("created_at") or ""), reverse=True)
        return SimpleNamespace(data=[dict(r) for r in (out[: self._limit] if self._limit else out)])


class FakeSupabase:
    def __init__(self, tables, now=NOW):
        self.tables, self.now = tables, now

    def table(self, name):
        return _Q(self, name)


def headline(i, title, category="business", gd=7, hours_ago=6, desc="", star=False):
    return {"id": f"h{i}", "title": title, "description": desc, "category": category, "source_name": "Business Daily",
            "source_url": f"https://news.example/{i}", "gd_worthiness_score": gd, "is_star": star,
            "published_at": (NOW - timedelta(hours=hours_ago)).isoformat(), "keywords": []}


# What Gemini really sends back: markdown bullets and bold, a preface line, a fact whose support
# segment is only part of the sentence, one matched only by its publisher, one only by its figure on
# the page, one political, one unsourced.
GEMINI_TEXT = """Here are the facts I found:
* **FACT:** Quick-commerce orders in India grew 74% in FY25, according to the industry body. | SOURCE: Redseer
1. FACT: The three largest quick-commerce apps had about 5,000 dark stores in March 2026. | SOURCE: Economic Times
- FACT - The average order value on quick-commerce apps was ₹520 in 2025. | SOURCE: Mint
FACT: Dark stores typically break even at about 1,300 orders a day, a 2025 brokerage note estimated. | SOURCE: a brokerage
FACT: Prime ministers met to discuss trade. | SOURCE: Reuters
FACT: Quick commerce now accounts for two-thirds of e-grocery orders in metro cities. | SOURCE: an analyst"""


def fake_grounded(_prompt, model="gemini-test"):
    return {"text": GEMINI_TEXT, "model": model,
            "chunks": [{"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc", "title": "redseer.com", "domain": "redseer.com"},
                       {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/def", "title": "economictimes.indiatimes.com", "domain": "economictimes.indiatimes.com"},
                       {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/ghi", "title": "livemint.com", "domain": "livemint.com"},
                       {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/jkl", "title": "broker.example", "domain": "broker.example"}],
            "supports": [{"text": "Quick-commerce orders in India grew 74% in FY25", "chunks": [0]},
                         {"text": "Prime ministers met to discuss trade.", "chunks": [1]}],
            "usage": {"prompt": 100, "completion": 300}}


def fake_resolve(uri):
    return {"abc": "https://redseer.com/report", "def": "https://economictimes.indiatimes.com/q-commerce",
            "ghi": "https://livemint.com/aov", "jkl": "https://broker.example/note"}[uri.rsplit("/", 1)[-1]]


def fake_fetch(url):
    return "Our note: a dark store breaks even at 1,300 orders per day." if "broker" in url else ""


def para(n_words, cite):
    words = ("Quick commerce changed how Indian cities buy groceries because people will pay for speed when the "
             "basket is small and the need is urgent and the store is close").split()
    return " ".join((words * (n_words // len(words) + 1))[:n_words]) + f". {cite}"


def good_article(**over):
    a = {
        "title": "How quick commerce makes money in India",
        "meta_description": "Orders grew 74% in FY25. How dark stores and order values decide who profits.",
        "dek": "The economics of ten-minute delivery, and how it comes up in GDs and interviews.",
        "keywords": ["quick commerce india", "dark stores", "unit economics"],
        "content": {
            "key_points": ["Orders grew 74% in FY25 [F2].", "About 5,000 dark stores run today [F3].",
                           "Average orders reached ₹520 [F4]."],
            "lede": "India's quick-commerce apps grew orders 74% in FY25 [F2], and the race has moved from opening "
                    "stores to filling them, with about 5,000 dark stores now running [F3].",
            "sections": [{"heading": "The race moved from opening stores to filling them",
                          "paragraphs": [para(150, "[F2]"), "The apps keep adding dark stores in the same "
                                         "neighbourhoods, because a store that is close is a store that is fast [F1].",
                                         para(60, "[F2]")]},
                         {"heading": "A dark store is a fixed cost looking for orders",
                          "paragraphs": [para(150, "[F3]"), para(80, "[F3]")]},
                         {"heading": "Bigger baskets carry the same delivery cost",
                          "paragraphs": [para(170, "[F4]"), para(80, "[F4]")]},
                         {"heading": "Why 1,300 orders a day is the number to watch",
                          "paragraphs": [para(150, "[F5]"), para(80, "[F5]")]},
                         {"heading": "Kiranas still own credit and familiarity",
                          "paragraphs": [para(120, "[F2]"), para(70, "[F3]")]}],
            "numbers": [{"figure": "74%", "what": "order growth in FY25", "fact": "F2"},
                        {"figure": "5,000", "what": "dark stores", "fact": "F3"},
                        {"figure": "₹520", "what": "average order value", "fact": "F4"},
                        {"figure": "1,300", "what": "orders a day to break even", "fact": "F5"}],
            "framework": {"name": "Profit tree", "heading": "How to break it down",
                          "steps": ["Revenue per order", "Cost per order", "Orders per store per day"]},
            "what_to_watch": ["Do order values keep rising?", "Do stores reach break-even?", "Does density improve?"],
            "aspirants": {"gd_topic": "Is quick commerce good for kirana stores?",
                          "for": ["Reach", "Jobs"], "against": ["Margins", "Kirana pressure"],
                          "pi_questions": ["How many orders does a dark store need a day to break even?",
                                           "Would you raise basket size or cut delivery cost first?",
                                           "Estimate the market in a city of 50 lakh."],
                          "wat_prompt": "Ten-minute delivery: convenience or a race to the bottom?",
                          "case_question": "A grocery app asks whether to open 40 more stores in a city."},
            "topic": "Operations",
            "pull_quote": "The race has moved from opening stores to filling them [F3].",
            "art": {"hero": {"prompt": "A dark store at night in Bengaluru, shelves lit, a rider waiting outside",
                             "alt": "A lit dark store at night", "caption": "Where ten-minute orders are packed"},
                    "inline": [{"after_section": 1, "prompt": "Crates of vegetables in a warehouse aisle",
                                "alt": "Warehouse aisle", "caption": "Stock close to the customer"}]},
            "faq": [{"q": "Is quick commerce profitable?", "a": para(40, "[F5]")},
                    {"q": "How many dark stores are there?", "a": "About 5,000 across the three largest apps [F3]."},
                    {"q": "What drives profit?", "a": para(40, "[F4]")}],
        },
    }
    a.update(over)
    return a


class Chat:
    """Fake chat_with_fallback: topic editor, writer (scripted drafts), line editor (scripted or unchanged), critic."""

    def __init__(self, drafts, score=86, fail_writes=0, edit=None):
        self.drafts, self.score, self.calls, self.fail_writes, self.edit = list(drafts), score, [], fail_writes, edit

    def __call__(self, feature, messages, **_kw):
        system = messages[0]["content"]
        self.calls.append(feature)
        if "line editor of MECE Insights" in system:
            self.calls[-1] = "line_edit"
            body = self.edit(json.loads(messages[1]["content"].split("DRAFT:\n", 1)[1])) if self.edit else \
                json.loads(messages[1]["content"].split("DRAFT:\n", 1)[1])
        elif "picture editor of MECE Insights" in system:
            body = {"hero": {"subject": "Bombay House, the Tata group headquarters in Mumbai",
                             "search": ["Bombay House Mumbai"], "prompt": "A colonial stone building in Mumbai",
                             "alt": "Bombay House", "caption": "Where the group is run"},
                    "inline": [{"after_section": 2, "subject": "Tata Steel Jamshedpur plant", "search": ["Tata Steel Jamshedpur"],
                                "prompt": "A steel plant at dusk", "alt": "A steel plant", "caption": "The old core"}]}
        elif "editor of MECE Insights" in system:
            body = {"order": [0], "angle": "How quick commerce makes money in India", "why": "broad"}
        elif feature == "seo_writer":
            if self.fail_writes:
                self.fail_writes -= 1
                raise RuntimeError("model overloaded")
            body = self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]
        else:
            body = {"score": self.score, "publishable": self.score >= 80, "notes": "clear and grounded"}
        msg = SimpleNamespace(content=json.dumps(body))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None, id=None), "fake-model", "fake"


class Review:
    def __init__(self):
        self.sent, self.texts = [], []

    def send_for_review(self, _sb, page):
        self.sent.append(page)
        return True

    def send_text(self, text, **_k):
        self.texts.append(text)
        return 1


made_images = []


def fake_images(_sb, slug, art, **_kw):
    made_images.append((slug, art))
    return {"hero": {"url": f"https://cdn.example/{slug}/hero.webp", "og_url": f"https://cdn.example/{slug}/og.jpg",
                     "width": 2000, "height": 1125, "alt": art["hero"]["alt"], "caption": art["hero"]["caption"],
                     "credit": "Image generated with Gemini for MECE Insights"},
            "images": [{"url": f"https://cdn.example/{slug}/inline-1.webp", "after_section": 1, "alt": "a", "caption": "c",
                        "credit": "Image generated with Gemini for MECE Insights"}], "errors": []}


def deps(chat, review=None, grounded=fake_grounded):
    return {"chat": chat, "grounded": grounded, "resolve": fake_resolve, "fetch": fake_fetch,
            "log": lambda **k: None, "review": review, "images": fake_images}


def base_tables():
    return {
        "news_headlines": [
            headline(1, "Quick-commerce apps add dark stores as order values climb",
                     desc="Delivery apps expand their dark-store networks.", gd=8),
            headline(2, "State elections: parties promise free power", category="policy", gd=9),
            headline(3, "XYZ shares jump 12% after results", gd=8),
            headline(4, "Cricket league final draws record viewers", category="other", gd=9),
            headline(5, "Five killed in factory fire in Gujarat", gd=9),
        ],
        "seo_pages": [],
        "cases": [{"id": "c1", "title": "Dark store expansion for a grocery app", "type": "case", "is_active": True, "market": None},
                  {"id": "c2", "title": "US airline pricing", "type": "case", "is_active": True, "market": "US"},
                  {"id": "g1", "title": "Estimate daily orders for a quick commerce dark store", "type": "guesstimate",
                   "is_active": True, "market": "IN"}],
    }


passed = 0


def check(name, cond):
    global passed
    if not cond:
        print("  ✗", name)
        # AssertionError, NOT SystemExit. These checks run at MODULE level, so pytest
        # executes them during collection -- and a SystemExit escaping collection is an
        # INTERNALERROR that kills the entire session. One failing check here used to
        # take all 24 test files down with it, which is how this suite looked "broken"
        # rather than "one assertion is wrong" (2026-11-02).
        raise AssertionError(name)
    passed += 1
    print("  ✓", name)


def env(**kv):
    for k in ("DAILY_BLOG_ENABLED", "DAILY_BLOG_AUTOPUBLISH", "DAILY_BLOG_TARGET_PER_DAY", "DAILY_BLOG_MIN_SCORE",
              "DAILY_BLOG_WRITER_MODEL", "TELEGRAM_BOT_TOKEN", "TELEGRAM_ADMIN_CHAT_ID", "TELEGRAM_CHAT_ID",
              "RENDER_EXTERNAL_URL", "DAILY_BLOG_RESEARCH_MODEL", "GEMINI_MODEL", "DAILY_BLOG_MIN_FACTS",
              "DAILY_BLOG_EDITOR_MODEL", "DAILY_BLOG_CRITIC_MODEL", "DAILY_BLOG_PICTURES", "DAILY_BLOG_IMAGE_MODEL"):
        os.environ.pop(k, None)
    # the fake research finds 5 linked facts; production needs 6 (checked below)
    os.environ["DAILY_BLOG_MIN_FACTS"] = "4"
    for k, v in kv.items():
        os.environ[k] = v


env()
# no real model calls from the tests: the named-model chain (Gemini Pro writer, Gemini critic) is empty here, so
# every call goes to the fake chat
_orig_writer_models = db.writer_models
db.writer_models = lambda: []
db.critic_models = lambda: []
# ---------------------------------------------------------------------------- topics
print("topic selection")
sb = FakeSupabase(base_tables())
cands = db.candidate_topics(sb, NOW)
titles = [c["headline"]["title"] for c in cands]
check("a business story is a candidate", "Quick-commerce apps add dark stores as order values climb" in titles)
check("politics, tragedy and 'other' are never candidates",
      not any(("elections" in t) or ("killed" in t) or ("Cricket" in t) for t in titles))
check("'price war' is business, 'trade war' is not", not db.is_blocked("Telecom price war returns")
      and db.is_blocked("Trade war fears hit exporters"))
check("company names are not caught by the blocklist", not db.is_blocked("Hindustan Unilever raises prices")
      and not db.is_blocked("RBI Governor holds the repo rate"))
check("three evergreen back-ups are always available", len(db.evergreen_topics(FakeSupabase({"seo_pages": []}), NOW, 3)) == 3)
later = NOW + timedelta(hours=2)
check("a later run of the day tries different evergreen topics",
      db.evergreen_topics(FakeSupabase({"seo_pages": []}), NOW, 3)[0]["angle"]
      != db.evergreen_topics(FakeSupabase({"seo_pages": []}), later, 3)[0]["angle"])

# ---------------------------------------------------------------------------- research
print("research")
parsed = db.parse_fact_lines(GEMINI_TEXT)
check("facts are read however the model formats them (bullets, bold, numbering, dashes)", len(parsed) == 6
      and parsed[0]["text"].startswith("Quick-commerce orders") and parsed[0]["source"] == "Redseer")
r = db.research("How quick commerce makes money", headline(1, "Quick-commerce apps add dark stores",
                desc="Delivery apps expand."), grounded=fake_grounded, resolve=fake_resolve, fetch=fake_fetch)
by_how = {}
for f in r["facts"]:
    by_how.setdefault(f["how"], []).append(f)
check("the news article itself is a linked fact", by_how.get("news") and by_how["news"][0]["sources"][0]["url"].startswith("https://news.example"))
check("a fact backed by part of a sentence is linked (search support)", any("74%" in f["text"] for f in by_how.get("support", [])))
check("a fact is linked by the publisher it names (Economic Times, Mint)",
      sum(1 for f in by_how.get("publisher", [])) >= 2)
check("a fact is linked when its figure is printed on a page the search read",
      any("1,300" in f["text"] for f in by_how.get("page", [])))
check("political facts are dropped", not any("Prime ministers" in f["text"] for f in r["facts"]))
check("a fact with only a vague named source is kept as attributed, not linked",
      any((not f["linked"]) and "two-thirds" in f["text"] for f in r["facts"]))
check("enough linked facts to write", r["linked"] >= 5)
check("redirect links are resolved to the real page",
      any(s["url"] == "https://economictimes.indiatimes.com/q-commerce" for f in r["facts"] for s in f["sources"]))
calls = []


def flaky(prompt, model):
    calls.append(model)
    if model != db._gemini_default():
        raise RuntimeError("404 NOT_FOUND. This model is no longer available to new users")
    return fake_grounded(prompt, model)


env(GEMINI_MODEL="gemini-9-pro")
db._dead_models.clear()
r2 = db.research("x", grounded=flaky, resolve=fake_resolve, fetch=fake_fetch)
check("research skips a retired model and uses one that works",
      r2["linked"] >= 3 and calls[:2] == ["gemini-9-pro", db._gemini_default()] and r2["engines"] == [f"gemini:{db._gemini_default()}"])
calls.clear()
db.research("y", grounded=flaky, resolve=fake_resolve, fetch=fake_fetch)
check("a retired model is remembered: it costs one failed call, not one per topic", "gemini-9-pro" not in calls)
env()
db._dead_models.clear()

# every Gemini model gone (as on 2026-10-06): ask the API which exist, then fall back to OpenAI web search
db._discovered.update(at=10 ** 12, models=["gemini-4.0-flash"])
seen_models = []


def all_gone(prompt, model):
    seen_models.append(model)
    raise RuntimeError("404 NOT_FOUND: model no longer available")


OPENAI_TEXT = ("FACT: UPI processed 20.6 billion transactions in August 2026, NPCI data show. | SOURCE: NPCI "
               "([npci.org.in](https://www.npci.org.in/stats?utm_source=openai))\n"
               "FACT: About 69 million Indians held mutual fund investments in 2026. | SOURCE: AMFI "
               "([amfiindia.com](https://www.amfiindia.com/data?utm_source=openai))\n"
               "FACT: Around 50 million people bought shares directly in 2026. | SOURCE: Mint "
               "([livemint.com](https://www.livemint.com/x?utm_source=openai))")


def openai_search(prompt):
    chunks = [{"uri": "https://www.npci.org.in/stats", "title": "npci.org.in", "domain": "npci.org.in"},
              {"uri": "https://www.amfiindia.com/data", "title": "amfiindia.com", "domain": "amfiindia.com"},
              {"uri": "https://www.livemint.com/x", "title": "livemint.com", "domain": "livemint.com"}]
    supports = [{"text": db._strip_links(ln), "chunks": [i]} for i, ln in enumerate(OPENAI_TEXT.split("\n"))]
    return {"text": OPENAI_TEXT, "chunks": chunks, "supports": supports, "usage": {}, "engine": "openai:gpt-4.1"}


r3 = db.research("Why are millions of UPI users not investing?", grounded=all_gone, resolve=lambda u: u,
                 fetch=fake_fetch, web_search=openai_search)
check("when no Gemini model works, OpenAI web search does the research",
      r3["linked"] >= 3 and r3["engines"] == ["openai:gpt-4.1"] and "gemini-4.0-flash" in seen_models)
check("inline citation links are stripped from the facts",
      all("](" not in f["text"] and "utm_source" not in f["text"] for f in r3["facts"]))
db._discovered.update(at=0.0, models=[])
db._dead_models.clear()
db._discovered.update(at=10 ** 12, models=[])
check("a broken research call gives no facts, not an error",
      db.research("x", grounded=lambda p, m: (_ for _ in ()).throw(RuntimeError("quota")), resolve=fake_resolve,
                  fetch=fake_fetch)["facts"] == [])
db._discovered.update(at=0.0, models=[])
db._dead_models.clear()

# ---------------------------------------------------------------------------- checks
print("checks")
facts = r["facts"]
ids = {f["id"]: f["text"] for f in facts}
# renumber the article's citations to whatever ids research produced for these figures
fid = {k: next(i for i, t in ids.items() if k in t) for k in ("74%", "5,000", "₹520", "1,300")}


def renumber(a):
    s = json.dumps(a, ensure_ascii=False)
    for old, key in (("F2", "74%"), ("F3", "5,000"), ("F4", "₹520"), ("F5", "1,300")):
        s = s.replace(f'"{old}"', f'"__{fid[key]}"').replace(f"[{old}]", f"[__{fid[key]}]")
    return json.loads(s.replace("__F", "F"))


cfg = dict(db.config())
GOOD = renumber(good_article())
check("a good article passes every check", db.check_article(GOOD, facts, cfg) == [])
bad = renumber(good_article())
bad["content"]["sections"][0]["paragraphs"].append(f"Revenue hit ₹9,999 crore last year [{fid['74%']}].")
check("an invented number is caught", any("9999" in p for p in db.check_article(bad, facts, cfg)))
bad = renumber(good_article())
bad["content"]["lede"] += " Let's delve into this ever-evolving landscape."
check("machine-written phrases are caught", any("delve" in p for p in db.check_article(bad, facts, cfg)))
bad = renumber(good_article())
bad["content"]["sections"] = bad["content"]["sections"][:2]
check("a thin article is caught", any("sections" in p or "length" in p for p in db.check_article(bad, facts, cfg)))
bad = renumber(good_article())
del bad["content"]["aspirants"]
check("the MBA aspirant section is required", any("aspirants" in p for p in db.check_article(bad, facts, cfg)))
art, sources = db.apply_citations(GOOD, facts)
check("[F#] becomes numbered source links", "[F" not in json.dumps(art) and sources and sources[0]["n"] == 1)

# ---------------------------------------------------------------------------- the run
print("the daily run")
check("paused, draft-only, target 1/day, and free-tier-only by default",
      db.config()["enabled"] is False and db.config()["autopublish"] is False
      and db.config()["daily_target"] == 1 and db.config()["free_only"] is True
      and db.config()["scheduled_paused"] is True)
check("OpenAI web search is completely removed/disabled (free tier only)",
      db._default_deps()["web_search"] is None and not hasattr(db, "_openai_web_search"))
import services.ai_providers as _ap  # noqa: E402
for _feat in ("news_classify", "daily_content", "seo_writer", "seo_critique"):
    _spec = _ap.FEATURES[_feat]
    check(f"{_feat} is strictly Gemini only (no OpenAI, no Groq)",
          _spec["providers"] == ["gemini"] and list(_spec["models"]) == ["gemini"] and _spec["default"] == "gemini")

sb = FakeSupabase(base_tables())
rev = Review()
res = db.run_daily(sb, now=NOW, deps=deps(Chat([GOOD]), rev))
page = res["page"]
check("by default a good post is saved as a draft and sent to Telegram for review",
      res["status"] == "draft" and page["status"] == "draft" and rev.sent and rev.sent[0]["id"] == page["id"])
check("it is the new format, with sources and a related case and guesstimate",
      page["content"]["format"] == "daily-2" and page["content"]["sources"]
      and page["content"]["related"]["case"]["id"] == "c1" and page["content"]["related"]["guesstimate"]["id"] == "g1")
check("one post per IST day by default",
      db.run_daily(sb, now=NOW + timedelta(hours=3), deps=deps(Chat([GOOD]), rev))["status"] == "exists")

# Explicit auto-publish mode (4/day) when DAILY_BLOG_AUTOPUBLISH=1
env(DAILY_BLOG_AUTOPUBLISH="1", DAILY_BLOG_TARGET_PER_DAY="4")
sb_auto = FakeSupabase(base_tables())
res_auto = db.run_daily(sb_auto, now=NOW, deps=deps(Chat([GOOD]), rev))
check("with auto-publish on, a passing post is auto-published immediately",
      res_auto["status"] == "published" and res_auto["page"]["status"] == "published"
      and res_auto["page"]["agent_meta"]["review"] == "auto")
for idx in range(2, 5):
    nxt = db.run_daily(sb_auto, now=NOW + timedelta(hours=idx), rotate=True, deps=deps(Chat([GOOD]), rev))
    check(f"auto-publishes insight #{idx} of 4 on the same IST day", nxt["status"] == "published" and nxt["today_count"] == idx)
check("stops once 4 insights are published for the IST day",
      db.run_daily(sb_auto, now=NOW + timedelta(hours=5), deps=deps(Chat([GOOD]), rev))["status"] == "exists")
env()
check("every post gets Gemini pictures from the writer's art direction (hero and inline)",
      page["content"]["hero"]["url"].endswith("/hero.webp") and page["content"]["images"][0]["after_section"] == 1
      and made_images and made_images[0][0] == page["slug"] and "art" not in page["content"]
      and page["agent_meta"]["art"]["hero"]["prompt"].startswith("A dark store"))
check("topic label and pull quote are kept, without citation markers",
      page["content"]["topic_label"] == "Operations" and "[" not in page["content"]["pull_quote"])
n_before = len(made_images)
db.run_daily(FakeSupabase(base_tables()), now=NOW, dry_run=True, deps=deps(Chat([GOOD]), Review()))
check("a dry run commissions no pictures", len(made_images) == n_before)

print("images")
from services.growth import images as im  # noqa: E402
import io as _io  # noqa: E402
from PIL import Image as _Image  # noqa: E402


def png(w=2400, h=1350):
    b = _io.BytesIO()
    _Image.new("RGB", (w, h), (120, 90, 60)).save(b, format="PNG")
    return b.getvalue()


uploads, prompts = [], []


def fake_gen(prompt, aspect):
    prompts.append((prompt, aspect))
    return {"bytes": png(), "mime": "image/png", "model": "gemini-x-image"}


def fake_upload(_sb, path, data, ctype):
    uploads.append((path, len(data), ctype))
    return f"https://store.example/{path}"


art = {"hero": {"prompt": "Scene A", "alt": "A", "caption": "Cap A"},
       "inline": [{"after_section": 3, "prompt": "Scene C", "alt": "C", "caption": "Cap C"},
                  {"after_section": 1, "prompt": "Scene B", "alt": "B", "caption": "Cap B"}]}
out = im.make_images(None, "my-post", art, generate=fake_gen, upload=fake_upload, order=["gemini"])
check("hero (16:9) and inline (3:2) pictures are generated in one house style",
      out["hero"]["width"] == 2000 and out["hero"]["height"] == 1125 and len(out["images"]) == 2
      and all("No text" in p or "no text" in p for p, _ in prompts) and {a for _, a in prompts} == {"16:9", "3:2"})
check("pictures are stored as WebP for the page and a JPEG link preview for the hero",
      any(p.startswith("my-post/hero-") and t in ("image/webp", "image/jpeg") for p, _, t in uploads)
      and any(p.startswith("my-post/og-") and t == "image/jpeg" for p, _, t in uploads)
      and out["hero"]["og_url"].startswith("https://store.example/my-post/og-"))
check("inline pictures keep their place in the article", [i["after_section"] for i in out["images"]] == [1, 3])
broken = im.make_images(None, "p", art, generate=lambda p, a: (_ for _ in ()).throw(RuntimeError("quota")),
                        upload=fake_upload, order=["gemini"])
check("a failed picture never breaks the article", broken.get("hero") is None and broken["errors"])


class _ArtChat:
    def __call__(self, feature, **_k):
        msg = SimpleNamespace(content=json.dumps(art))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)]), None, None


old_post = {"id": "p-old", "slug": "old-post", "title": "How UPI makes money", "dek": "d", "status": "published",
            "content": {"format": "daily-1", "summary": "s", "sections": [{"heading": "H", "paragraphs": ["p"]}]},
            "agent_meta": {"domain": "finance"}}
sb = FakeSupabase({"seo_pages": [json.loads(json.dumps(old_post))]})
res = db.add_images(sb, "p-old", chat=_ArtChat(),
                    make=lambda s, slug, a, **kw: im.make_images(s, slug, a, generate=fake_gen, upload=fake_upload, order=["gemini"], **kw))
row = sb.tables["seo_pages"][0]
check("pictures can be added to an older post (art planned from the article)",
      res["ok"] and row["content"]["hero"]["url"].startswith("https://store.example/old-post/hero-")
      and len(row["content"]["images"]) == 2 and row["agent_meta"]["art"]["hero"]["prompt"] == "Scene A")
check("an older post gets its topic label for the magazine layout", row["content"]["topic_label"] == "Finance")
check("adding pictures to a missing post says so", db.add_images(sb, "nope", chat=_ArtChat())["ok"] is False)

env(DAILY_BLOG_AUTOPUBLISH="1")
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(Chat([GOOD]), Review()))
check("auto-publish on + every check passed + a good score -> published", res["status"] == "published")
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(Chat([GOOD], score=70), Review()))
check("strict gate: low score does not save a draft for Telegram; skips and keeps trying",
      res["status"] == "skipped" and sb.tables["seo_pages"] == []
      and len(res["trace"].get("rejected_attempts") or []) >= 1)
# First topic fails critic (score=70), second topic passes (score=88) -> publishes second topic
class _RetryScoreChat:
    def __init__(self):
        self.writes = 0
        self.critiques = 0
    def __call__(self, feature, **_k):
        if feature == "seo_writer":
            self.writes += 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(GOOD)))]), None, None
        self.critiques += 1
        sc = 70 if self.critiques == 1 else 88
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"score": sc, "publishable": sc >= 80, "notes": "ok"})))]), None, None
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(_RetryScoreChat(), Review()))
check("strict gate: moves past failed topic and publishes when a subsequent topic scores >= 80",
      res["status"] == "published" and len(sb.tables["seo_pages"]) == 1)

# Legacy manual draft mode when DAILY_BLOG_AUTOPUBLISH=0
env(DAILY_BLOG_AUTOPUBLISH="0", DAILY_BLOG_TARGET_PER_DAY="1")
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(Chat([GOOD], score=70), Review()))
check("with auto-publish off, a low score keeps it as a draft for review", res["status"] == "draft")

fabricated = renumber(good_article())
fabricated["content"]["lede"] += f" Profits were ₹4,321 crore [{fid['74%']}]."
chat = Chat([fabricated, fabricated, fabricated])
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(chat, Review()))
check("two repair rounds, then the reviewer sees the problem", chat.calls.count("seo_writer") == 3
      and "4321" in res["page"]["quality_notes"] and res["page"]["agent_meta"]["serious_problems"])
chat = Chat([fabricated, GOOD])
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(chat, Review()))
check("a repaired article comes out clean", res["page"]["agent_meta"]["problems"] == [])

thin = {"text": "", "chunks": [], "supports": []}
seen = []


def thin_then_good(prompt, model):
    seen.append(prompt)
    first = re.search(r'"([^"]+)"', seen[0]).group(1)
    return thin if f'"{first}"' in prompt else fake_grounded(prompt, model)  # the first topic finds nothing


sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(Chat([GOOD]), Review(), grounded=thin_then_good))
check("it keeps going to the next topic until one has sourced facts",
      res["status"] == "draft" and len(res["trace"]["research"]) >= 2)
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(Chat([GOOD], fail_writes=1), Review()))
check("a writer failure moves on to the next topic instead of giving up", res["status"] == "draft")
rev = Review()
res = db.run_daily(FakeSupabase(base_tables()), now=NOW, notify_failure=True,
                   deps=deps(Chat([GOOD]), rev, grounded=lambda p, m: thin))
check("nothing anywhere -> no post, and the late run says so on Telegram", res["status"] == "skipped" and rev.texts)
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, dry_run=True, deps=deps(Chat([GOOD]), Review()))
check("a dry run saves nothing", res["status"] == "preview" and sb.tables["seo_pages"] == [])

# ---------------------------------------------------------------------------- Telegram review
print("telegram review")
env(TELEGRAM_BOT_TOKEN="123:abc", TELEGRAM_ADMIN_CHAT_ID="777", RENDER_EXTERNAL_URL="https://mece-api.onrender.com",
    DAILY_BLOG_AUTOPUBLISH="0", DAILY_BLOG_TARGET_PER_DAY="1")
api = []


def fake_call(method, payload=None, timeout=10.0):
    api.append((method, payload or {}))
    if method == "getWebhookInfo":
        return {"ok": True, "result": {"url": ""}}
    if method == "sendMessage":
        return {"ok": True, "result": {"message_id": 100 + len(api)}}
    return {"ok": True, "result": True}


tg._call = fake_call
tg._webhook_ok["url"] = ""
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=dict(deps(Chat([GOOD]), tg)))
page = sb.tables["seo_pages"][0]
sent = [p for m, p in api if m == "sendMessage"]
check("the webhook registers itself with a secret token",
      any(m == "setWebhook" and p["url"] == "https://mece-api.onrender.com/seo/telegram/webhook"
          and p["secret_token"] == tg.webhook_secret() for m, p in api))
check("the whole draft goes to the admin chat, each message under Telegram's limit",
      len(sent) >= 3 and all(p["chat_id"] == "777" and len(p["text"]) <= 4000 for p in sent)
      and "Reply <b>publish</b>" in sent[-1]["text"])
ids = page["agent_meta"]["telegram"]["message_ids"]
check("the message ids are remembered on the draft", len(ids) == len(sent))

started = []


def run_another(exclude):
    started.append(exclude)


r = tg.handle_update(sb, {"update_id": 1, "message": {"message_id": 5, "chat": {"id": 999}, "text": "publish"}},
                     run_another=run_another)
check("a stranger's chat is ignored", r.get("ignored") and page["status"] == "draft")
r = tg.handle_update(sb, {"update_id": 2, "message": {"message_id": 6, "chat": {"id": 777}, "text": "ok"}},
                     run_another=run_another)
check("a bare 'ok' does not publish (it gets the help text)", r.get("action") == "help" and page["status"] == "draft")
r = tg.handle_update(sb, {"update_id": 3, "message": {"message_id": 7, "chat": {"id": 777}, "text": "/publish@MeceBot",
                                                      "reply_to_message": {"message_id": ids[0]}}},
                     run_another=run_another)
check("replying 'publish' publishes that draft", r.get("action") == "published" and page["status"] == "published"
      and page["published_at"] and page["agent_meta"]["review"] == "published"
      and page["agent_meta"]["reviewed_via"] == "telegram")
check("and the live link comes back", tg.SITE_HOST + "/insights/" + page["slug"] in [p for m, p in api if m == "sendMessage"][-1]["text"])
r = tg.handle_update(sb, {"update_id": 3, "message": {"message_id": 7, "chat": {"id": 777}, "text": "publish"}},
                     run_another=run_another)
check("Telegram re-sending the same update does nothing twice", r.get("duplicate"))

sb = FakeSupabase(base_tables())
api.clear()
db.run_daily(sb, now=NOW, deps=dict(deps(Chat([GOOD]), tg)))
draft = sb.tables["seo_pages"][0]
r = tg.handle_update(sb, {"update_id": 10, "message": {"message_id": 8, "chat": {"id": 777}, "text": "Another one 🙏"}},
                     run_another=run_another)
import time as _time  # noqa: E402
_time.sleep(0.05)
check("'another' drops the draft and starts a new one", r.get("action") == "another" and draft["status"] == "rejected"
      and started and draft["agent_meta"]["review"] == "replaced")
db.run_daily(sb, now=NOW, force=True, deps=dict(deps(Chat([GOOD]), tg)))
second = sb.tables["seo_pages"][-1]
r = tg.handle_update(sb, {"update_id": 11, "message": {"message_id": 9, "chat": {"id": 777}, "text": "reject"}},
                     run_another=run_another)
check("'reject' drops the newest waiting draft", r.get("action") == "rejected" and second["status"] == "rejected")
check("commands are read loosely but safely",
      tg.parse_command("Publish!") == "publish" and tg.parse_command("approve it") == "publish"
      and tg.parse_command("yes") == "" and tg.parse_command("/another") == "another")

# ---------------------------------------------------------------------------- voice and depth (v4)
print("voice and depth")
env()
bad = renumber(good_article(title="Tata's Ownership: A Case for Wealth as Public Trust"))
check("a colon title (the machine pattern) is caught", any(p.startswith("title:") for p in db.check_article(bad, facts, cfg)))
bad = renumber(good_article(title="Quick Commerce Explained for MBA Aspirants"))
check("stock title phrasing is caught", any("stock phrasing" in p for p in db.check_article(bad, facts, cfg)))
bad = renumber(good_article(dek="Learn to analyze quick commerce in interviews."))
check("a 'Learn to…' dek is caught", any(p.startswith("dek:") for p in db.check_article(bad, facts, cfg)))
bad = renumber(good_article())
bad["content"]["sections"][0]["heading"] = "What happened?"
bad["content"]["sections"][1]["heading"] = "The Way Forward"
check("label headings are caught", any("headings must say something" in p for p in db.check_article(bad, facts, cfg)))
bad = renumber(good_article())
bad["content"]["sections"][2]["paragraphs"] = bad["content"]["sections"][2]["paragraphs"][:1]
check("a one-paragraph section is caught", any("too thin" in p for p in db.check_article(bad, facts, cfg)))
bad = renumber(good_article())
bad["content"]["lede"] += " Additionally, stores matter. Moreover, speed matters."
check("sentences opening with Additionally/Moreover are caught",
      any("don't open sentences" in p for p in db.check_article(bad, facts, cfg)))
ok = renumber(good_article())
ok["content"]["sections"][4]["paragraphs"][1] += " Realme phones sell on the same apps."
check("whole-word matching: 'Realme' is not the stock word 'realm'",
      not any("realm" in p for p in db.check_article(ok, facts, cfg)))
check("production needs 6 linked facts and 1,300+ words", (os.environ.pop("DAILY_BLOG_MIN_FACTS", None) or True)
      and db.config()["min_linked_facts"] == 6 and db.config()["min_words"] == 1300)
env()


def humanise(draft):
    d = json.loads(json.dumps(draft))
    d["content"]["lede"] = d["content"]["lede"].replace("India's quick-commerce apps", "Quick-commerce apps in India")
    return d


chat = Chat([GOOD], edit=humanise)
sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(chat, Review()))
check("every essay gets a line edit for voice, and the edit is kept when it passes the checks",
      "line_edit" in chat.calls and res["page"]["content"]["lede"].startswith("Quick-commerce apps in India")
      and res["page"]["agent_meta"]["edited"])


def invent(draft):
    d = json.loads(json.dumps(draft))
    d["content"]["lede"] += f" Profits were ₹7,777 crore [{fid['74%']}]."
    return d


sb = FakeSupabase(base_tables())
res = db.run_daily(sb, now=NOW, deps=deps(Chat([GOOD], edit=invent), Review()))
check("an edit that invents a number is thrown away", "7777" not in json.dumps(res["page"]["content"])
      and not res["page"]["agent_meta"]["edited"])
db._discovered.update(at=10 ** 12, all=["gemini-9.1-pro-preview", "gemini-9.1-pro", "gemini-9.1-flash", "gemini-8-pro"])
check("the writer is the newest Gemini Pro on the key, stable before preview, then the default",
      _orig_writer_models()[:3] == ["gemini-9.1-pro", "gemini-9.1-pro-preview", db._gemini_default()])
env(DAILY_BLOG_WRITER_MODEL="gpt-9, gemini-x")
check("DAILY_BLOG_WRITER_MODEL blocks non-free models (free tier only)", _orig_writer_models() == ["gemini-x"])
env()
_llm_calls = []
def _fake_chat_only(feature, **_k):
    _llm_calls.append(feature)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]), "gemini-test", "gemini"
_j, _r, _m, _p = db._llm_json(_fake_chat_only, "seo_writer", "sys", "usr", models=["gpt-4o", "gemini-2.5-flash-image"], max_tokens=200, temperature=0.0)
check("_llm_json skips OpenAI and paid image models", _j == {"ok": True} and _m == "gemini-test" and _llm_calls == ["seo_writer"])
db._discovered.update(at=0.0, models=[], all=[])

# ---------------------------------------------------------------------------- real photos
print("real photos")
COMMONS = {"query": {"pages": {
    "11": {"index": 2, "title": "File:Bombay House, Mumbai.jpg", "imageinfo": [{
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/Bombay_House%2C_Mumbai.jpg",
        "thumburl": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Bombay_House%2C_Mumbai.jpg/1920px-Bombay_House%2C_Mumbai.jpg",
        "width": 4000, "height": 2600, "mime": "image/jpeg",
        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Bombay_House,_Mumbai.jpg",
        "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"},
                        "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0"},
                        "Artist": {"value": "<a href=\"//commons.wikimedia.org/wiki/User:Ravi\">Ravi K</a>"}}}]},
    "12": {"index": 1, "title": "File:Tata logo.png", "imageinfo": [{
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/cd/Tata_logo.png", "width": 2000, "height": 800,
        "mime": "image/png", "extmetadata": {"LicenseShortName": {"value": "Public domain"}}}]},
    "13": {"index": 3, "title": "File:Mumbai street.jpg", "imageinfo": [{
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/12/Mumbai_street.jpg", "width": 3000, "height": 2000,
        "mime": "image/jpeg", "extmetadata": {"LicenseShortName": {"value": "CC BY-NC-SA 2.0"}}}]},
    "14": {"index": 4, "title": "File:Tiny.jpg", "imageinfo": [{
        "url": "https://upload.wikimedia.org/wikipedia/commons/2/23/Tiny.jpg", "width": 400, "height": 300,
        "mime": "image/jpeg", "extmetadata": {"LicenseShortName": {"value": "CC0"}}}]},
}}}
OPENVERSE = {"results": [
    {"title": "Tata Steel plant at dusk", "url": "https://live.staticflickr.com/1/steel.jpg", "thumbnail": "https://api.openverse.org/v1/images/x/thumb/",
     "foreign_landing_url": "https://www.flickr.com/photos/a/1", "creator": "Asha", "license": "by", "license_version": "2.0",
     "license_url": "https://creativecommons.org/licenses/by/2.0/", "source": "flickr", "width": 2048, "height": 1365},
    {"title": "Steel coils", "url": "https://live.staticflickr.com/1/nc.jpg", "license": "by-nc", "width": 2048, "height": 1365},
]}
commons = im.search_commons("Bombay House", http=lambda url, params: COMMONS)
check("Wikimedia Commons: open licences only, no logos, no small files, credit and licence kept",
      [c["title"] for c in commons] == ["Bombay House, Mumbai"] and commons[0]["license"] == "CC BY-SA 4.0"
      and commons[0]["creator"] == "Ravi K" and commons[0]["thumb_url"].endswith("/500px-Bombay_House%2C_Mumbai.jpg"))
ov = im.search_openverse("Tata Steel", http=lambda url, params: OPENVERSE)
check("Openverse: commercial-use licences only (no NC), with the source named",
      len(ov) == 1 and ov[0]["license"] == "CC BY 2.0" and ov[0]["source"] == "Flickr")
check("licence filter: CC0, public domain, BY, BY-SA yes; NC, ND, GFDL-only no",
      all(im.license_ok(x) for x in ("CC0", "Public domain", "CC BY 2.0", "CC BY-SA 4.0"))
      and not any(im.license_ok(x) for x in ("CC BY-NC 2.0", "CC BY-ND 4.0", "GFDL", "")))
asked = []


def fake_vision(prompt, imgs):
    asked.append((prompt, len(imgs)))
    return json.dumps({"best": 1 if "Bombay House" in prompt else None, "why": "shows it"})


def fetch_png(url, limit=0):
    return png(2000, 1300)


hero_item = {"subject": "Bombay House, the Tata group headquarters", "search": ["Bombay House Mumbai"],
             "prompt": "A stone building", "alt": "Bombay House", "caption": "Where the group is run"}
inline_item = {"after_section": 2, "subject": "a steel rolling mill", "search": ["steel mill India"],
               "prompt": "A steel plant at dusk", "alt": "Steel plant", "caption": "The old core"}
# These doubles take **kw so they keep working when production grows a new keyword.
# They did not, and when find_photo gained `slug` (photo variety across articles) and
# `deadline` (the photo-search budget), make_images started passing both -> TypeError ->
# swallowed by the broad `except Exception` in make_images -> no photo was ever found and
# every slot silently fell through to Gemini. The checks below then failed for a reason
# that had nothing to do with what they test (2026-11-02).
srch = lambda qs, used=None, errors=None, **kw: im.candidates(  # noqa: E731
    qs, searchers=[lambda q: im.search_commons(q, http=lambda u, p: COMMONS)], used=used, errors=errors)
pick = lambda c, want, title, **kw: im.judge(c, want, title, vision=fake_vision, fetch=fetch_png)  # noqa: E731
photo = lambda item, title, used, errors=None, **kw: im.find_photo(  # noqa: E731
    item, title, used, search=srch, pick=pick, fetch=fetch_png, errors=errors, **kw)
uploads.clear()
out = im.make_images(None, "tata-trusts", {"hero": hero_item, "inline": [inline_item]}, title="Who owns Tata Sons",
                     generate=fake_gen, upload=fake_upload, photo=photo, order=["photos", "gemini"])
check("a real photo that shows the subject is used, credited with creator, source and licence",
      out["hero"]["source"] == "photo" and out["hero"]["credit"] == "Photo: Ravi K / Wikimedia Commons, CC BY-SA 4.0"
      and out["hero"]["license_url"].startswith("https://creativecommons.org") and out["hero"]["og_url"])
check("the judge is strict: no photo shows the subject -> Gemini makes that picture",
      out["images"][0]["source"] == "gemini" and out["images"][0]["credit"] == im.CREDIT
      and any("none showed the subject" in e or "no open-licensed" in e for e in out["errors"]))
out2 = im.make_images(None, "x", {"hero": dict(hero_item), "inline": [dict(hero_item, after_section=1)]}, title="t",
                      generate=fake_gen, upload=fake_upload, photo=photo, order=["photos"])
check("two slots never get the same photo", out2.get("hero") and not out2["images"])
out3 = im.make_images(None, "y", {"hero": hero_item}, title="t", generate=fake_gen, upload=fake_upload,
                      photo=photo, order=["gemini"])
check("DAILY_BLOG_PICTURES=gemini skips the photo search", out3["hero"]["source"] == "gemini")

# ---------------------------------------------------------------------------- rewriting existing posts
print("rewriting existing posts")
env(DAILY_BLOG_MIN_FACTS="4")
old_live = {"id": "p-live", "slug": "tatas-ownership", "kind": "news_case", "status": "published",
            "title": "Tata's Ownership: A Case for Wealth as Public Trust", "dek": "Learn to analyze Tata's model.",
            "content": {"intro": "Short.", "sections": [{"heading": "Why it matters", "paragraphs": ["Thin."]}]},
            "source_refs": [{"label": "Mint", "url": "https://news.example/1"}], "topic": "Quick-commerce apps add dark stores",
            "published_at": "2026-10-06T03:00:00+00:00", "created_at": "2026-10-06T03:00:00+00:00", "agent_meta": {}}
tables = base_tables()
tables["seo_pages"] = [json.loads(json.dumps(old_live))]
sb = FakeSupabase(tables)
rev = Review()
res = db.rewrite_page(sb, "p-live", deps=deps(Chat([GOOD]), rev))
row = sb.tables["seo_pages"][0]
check("rewriting a live post keeps the live version until it is approved",
      res["ok"] and res["live"] and row["title"].startswith("Tata's Ownership") and row["content"]["intro"] == "Short."
      and row["agent_meta"]["pending_rewrite"]["content"]["format"] == "daily-2"
      and row["agent_meta"]["pending_rewrite"]["content"].get("hero"))
check("the rewrite goes to Telegram marked as a rewrite of a live post",
      rev.sent and rev.sent[-1]["_rewrite_of_live"] and rev.sent[-1]["status"] == "draft")
done = db.publish_page(sb, "p-live", via="telegram")
row = sb.tables["seo_pages"][0]
check("approving swaps the new essay in: same link, same date, old version kept for rollback",
      row["title"] == GOOD["title"] and row["content"]["format"] == "daily-2" and row["slug"] == "tatas-ownership"
      and row["published_at"] == "2026-10-06T03:00:00+00:00" and "pending_rewrite" not in row["agent_meta"]
      and row["agent_meta"]["previous_version"]["title"].startswith("Tata's Ownership"))
tables = base_tables()
tables["seo_pages"] = [dict(json.loads(json.dumps(old_live)), id="p-draft", status="draft", published_at=None)]
sb = FakeSupabase(tables)
res = db.rewrite_page(sb, "p-draft", deps=deps(Chat([GOOD]), Review()))
check("rewriting a draft replaces it in place", res["ok"] and not res["live"]
      and sb.tables["seo_pages"][0]["content"]["format"] == "daily-2" and sb.tables["seo_pages"][0]["status"] == "draft")
tables = base_tables()
tables["seo_pages"] = [json.loads(json.dumps(old_live))]
sb = FakeSupabase(tables)
res = db.rewrite_page(sb, "p-live", deps=deps(Chat([GOOD]), Review(), grounded=lambda p, m: thin))
check("no sourced facts -> the post is left exactly as it was", not res["ok"] and "kept as it is" in res["reason"]
      and "pending_rewrite" not in sb.tables["seo_pages"][0]["agent_meta"])
res = db.write_on(FakeSupabase(base_tables()), topic="How quick commerce makes money in India",
                  deps=deps(Chat([GOOD]), Review()))
check("'Generate a draft' in Admin -> Growth now writes a full essay (same pipeline), as a draft",
      res["status"] == "draft" and res["page"]["content"]["format"] == "daily-2" and res["page"]["kind"] == "news_case"
      and res["page"]["agent_meta"]["review"] == "pending")
tables = base_tables()
tables["seo_pages"] = [dict(json.loads(json.dumps(old_live)), id=f"p{i}", slug=f"s{i}") for i in range(5)]
tables["seo_pages"][0]["content"]["hero"] = {"url": "https://x/h.webp"}
sb = FakeSupabase(tables)
bf = db.backfill_images(sb, limit=3, chat=_ArtChat(),
                        make=lambda s, slug, a, **kw: im.make_images(s, slug, a, generate=fake_gen, upload=fake_upload,
                                                                     order=["gemini"], **kw))
check("pictures for older posts: only those without one, three per click",
      len(bf["done"]) == 3 and bf["remaining"] == 1 and all(d["ok"] for d in bf["done"])
      and "p0" not in [d["id"] for d in bf["done"]])

# Telegram: a rewrite is reviewed like a draft; 'reject' drops the rewrite, never the live post
env(TELEGRAM_BOT_TOKEN="123:abc", TELEGRAM_ADMIN_CHAT_ID="777", RENDER_EXTERNAL_URL="https://mece-api.onrender.com",
    DAILY_BLOG_MIN_FACTS="4")
api.clear()
tables = base_tables()
tables["seo_pages"] = [json.loads(json.dumps(old_live))]
sb = FakeSupabase(tables)
db.rewrite_page(sb, "p-live", deps=dict(deps(Chat([GOOD]), tg)))
heads = [p["text"] for m, p in api if m == "sendMessage"]
check("Telegram says it is a rewrite and the live version stays up", heads and "rewrite of a live post" in heads[0])
check("a waiting rewrite is something 'publish' can act on", [p["id"] for p in tg.pending_drafts(sb)] == ["p-live"])
r = tg.handle_update(sb, {"update_id": 50, "message": {"message_id": 60, "chat": {"id": 777}, "text": "reject"}},
                     run_another=run_another)
row = sb.tables["seo_pages"][0]
check("'reject' on a rewrite drops the rewrite and leaves the live post up",
      r.get("action") == "rewrite_dropped" and row["status"] == "published" and "pending_rewrite" not in row["agent_meta"])
old_drafts = base_tables()
old_drafts["seo_pages"] = [dict(json.loads(json.dumps(old_live)), id="p-old-draft", status="draft")]
check("old drafts that were never sent for review are not targets for 'publish'",
      tg.pending_drafts(FakeSupabase(old_drafts)) == [])

env()

print(f"\n{passed} checks passed")
