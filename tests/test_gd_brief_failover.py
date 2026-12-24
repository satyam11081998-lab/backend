"""Tests for OpenAI-primary GD brief routing, failover, playbook schema, and cache-hit fields."""

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient


class _FakeCompletions:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(**kwargs)


class _FakeClient:
    def __init__(self, handler):
        self.completions = _FakeCompletions(handler)
        self.chat = SimpleNamespace(completions=self.completions)
        self.options_log = []

    def with_options(self, **opts):
        self.options_log.append(opts)
        return self


def _json_resp(payload: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=payload))],
        usage=None,
    )


def test_gd_briefs_default_to_openai_primary_and_fail_over_cleanly():
    import services.ai_providers as ap

    openai_calls = []
    gemini_calls = []

    def openai_ok(**kw):
        openai_calls.append(kw)
        return _json_resp('{"interpretations":["a"],"idea_pool":["b"]}')

    def gemini_ok(**kw):
        gemini_calls.append(kw)
        return _json_resp('{"interpretations":["a"],"idea_pool":["b"]}')

    fake_openai = _FakeClient(openai_ok)
    fake_gemini = _FakeClient(gemini_ok)

    with patch.object(ap, "_openai_client", fake_openai), \
         patch.object(ap, "_gemini_client", fake_gemini), \
         patch.object(ap, "_groq_client", None), \
         patch.object(ap, "_load_settings", return_value={}):
        _, model, prov = ap.chat_with_fallback(
            "abstract_brief",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
            max_tokens=3200,
        )
        assert prov == "openai"
        assert model == ap._OPENAI_GD_LLM
        assert len(openai_calls) == 1
        assert len(gemini_calls) == 0

    # If OpenAI fails transiently, interactive call falls back to fast low-reasoning Gemini.
    def openai_fail(**kw):
        raise RuntimeError("OpenAI timeout")

    with patch.object(ap, "_openai_client", _FakeClient(openai_fail)), \
         patch.object(ap, "_gemini_client", fake_gemini), \
         patch.object(ap, "_groq_client", None), \
         patch.object(ap, "_load_settings", return_value={}), \
         patch.object(ap, "_gemini_cooldown_until", 0.0):
        _, _, prov2 = ap.chat_with_fallback(
            "gd_brief",
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
            max_tokens=2200,
        )
        assert prov2 == "gemini"
        assert gemini_calls[0]["reasoning_effort"] == "low"
        # No fallback left after Gemini (_groq_client is None) -> 45s budget.
        assert fake_gemini.options_log[-1] == {"timeout": 45.0, "max_retries": 0}

    # With Groq also available after Gemini, Gemini gets the tight 20s failover budget.
    with patch.object(ap, "_openai_client", _FakeClient(openai_fail)), \
         patch.object(ap, "_gemini_client", fake_gemini), \
         patch.object(ap, "_groq_client", _FakeClient(openai_ok)), \
         patch.object(ap, "_load_settings", return_value={}), \
         patch.object(ap, "_gemini_cooldown_until", 0.0):
        _, _, prov3 = ap.chat_with_fallback(
            "gd_brief",
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
            max_tokens=2200,
        )
        assert prov3 == "gemini"
        assert fake_gemini.options_log[-1] == {"timeout": 20.0, "max_retries": 0}


def test_abstract_brief_endpoint_returns_frameworks_and_entry_tactics():
    from main import app
    import services.abstract_gd_generator as agg

    payload = {
        "interpretations": ["GST compliance vs ease of business", "Formalization vs MSME cash flow"],
        "frameworks": [
            {
                "name": "Stakeholder Ecosystem (Customer · Company · Industry)",
                "when_to_use": "Pull out early to structure business impact beyond slogans.",
                "dimensions": [
                    "Customer side: lower cascading taxes on essentials",
                    "Company side: working-capital lockup on delayed ITC",
                    "Industry view: formal logistics chains consolidate share",
                ],
            },
            {
                "name": "Time-Horizon Matrix (Short-Term vs Long-Term)",
                "when_to_use": "Use to bridge opposing speakers.",
                "dimensions": [
                    "Short-term: filing complexity hurts micro-retailers",
                    "Long-term: verifiable invoices unlock formal bank credit",
                    "Ethical integrity: clean audit trails curb cash evasion",
                ],
            },
        ],
        "entry_tactics": [
            "Seizing the open: Let me separate short-term compliance friction from long-term formalization.",
            "Noisy room bridge: Building on that MSME point, notice how invoice trails unlock credit.",
        ],
        "idea_pool": ["ITC delays", "E-way bills", "MSME credit access"],
        "lenses": ["Stakeholders: MSMEs vs large FMCG", "Time horizon: compliance shock vs formal scale"],
        "balanced_for": ["Unified national market cut interstate logistics time"],
        "balanced_against": ["Monthly filing burden strains small traders"],
        "analogies": ["UPI formalization paired compliance with credit discovery"],
        "sample_structure": ["Open with stakeholder split", "Anchor with MSME cash flow", "Synthesize transition"],
        "pitfalls": ["Treating GST as pure tax-rate debate without ITC working capital"],
        "opening_lines": ["Three stakeholders experience GST differently: the consumer, the MSME, and the lender."],
        "closing_lines": ["GST is net positive long-term only if compliance simplicity catches up with enforcement."],
    }

    fake_resp = _json_resp(json.dumps(payload))
    fake_dossier = {
        "briefing": "GST collections grew smoothly while MSME compliance friction remained debated.",
        "verified_links": [
            {
                "title": "Mint analysis on GST and MSMEs",
                "url": "https://www.livemint.com/economy/gst-msme-analysis",
                "source": "livemint.com",
                "takeaway": "Reviews ITC delays and formal credit expansion.",
            }
        ],
        "related_news": [],
    }
    payload["timeline"] = {
        "past": "GST replaced fragmented state indirect taxes in 2017.",
        "present": "Monthly filings and e-invoicing broadened tax compliance.",
        "future": "Rate rationalization and simpler MSME returns are expected next.",
    }
    payload["notable_voices"] = [
        {
            "speaker": "Raghuram Rajan",
            "context": "Economist",
            "take": "Formalization unlocks MSME credit when compliance costs stay proportional.",
        }
    ]
    payload["related_topics"] = [
        "Should India move to a two-slab GST?",
        "Formalisation vs compliance burden on MSMEs",
    ]
    fake_resp = _json_resp(json.dumps(payload))
    client = TestClient(app)
    with patch("routes.news.get_supabase_client", return_value=SimpleNamespace(table=lambda _n: None)), \
         patch("routes.news.get_verified_user_id", return_value="u1"), \
         patch("routes.news.check_rate_limit", return_value=None), \
         patch("routes.news.assert_tier_at_least", return_value="pro"), \
         patch("routes.news.assert_daily_budget", return_value=None), \
         patch.dict("os.environ", {"OPENAI_API_KEY": "sk-test"}), \
         patch.object(agg, "fetch_topic_dossier", return_value=fake_dossier), \
         patch.object(agg, "chat_with_fallback", return_value=(fake_resp, "gpt-4.1", "openai")), \
         patch.object(agg, "log_ai_usage", return_value=None):
        res = client.post(
            "/news/abstract-brief",
            json={"topic": "Is GST helping or hurting small businesses?"},
            headers={"Authorization": "Bearer test"},
        )
        assert res.status_code == 200
        body = res.json()
        assert len(body["frameworks"]) == 2
        assert body["frameworks"][0]["name"].startswith("Stakeholder Ecosystem")
        assert len(body["entry_tactics"]) == 2
        assert len(body["opening_lines"]) == 1
        assert len(body["closing_lines"]) == 1
        assert body["timeline"]["past"].startswith("GST replaced")
        assert body["notable_voices"][0]["speaker"] == "Raghuram Rajan"
        assert body["further_reading"][0]["url"] == "https://www.livemint.com/economy/gst-msme-analysis"
        assert len(body["related_topics"]) == 2


def test_bulk_feature_keeps_long_timeout_and_no_forced_reasoning_effort():
    import services.ai_providers as ap

    captured = []

    def gemini_ok(**kw):
        captured.append(kw)
        return _json_resp('{"ok":true}')

    fake_gemini = _FakeClient(gemini_ok)
    with patch.object(ap, "_gemini_client", fake_gemini), \
         patch.object(ap, "_openai_client", None), \
         patch.object(ap, "_groq_client", None), \
         patch.object(ap, "_load_settings", return_value={}), \
         patch.object(ap, "_throttle_gemini", return_value=None):
        _, _, prov = ap.chat_with_fallback(
            "daily_content",
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
            max_tokens=2000,
        )
        assert prov == "gemini"
        assert "reasoning_effort" not in captured[0]
        assert fake_gemini.options_log[-1] == {"timeout": 90.0, "max_retries": 1}


def test_post_brief_cache_hit_keeps_opening_and_closing_lines_without_legacy_cols():
    from main import app

    class _Query:
        def __init__(self, rows):
            self._rows = rows

        def select(self, *_a, **_kw):
            return self

        def eq(self, *_a, **_kw):
            return self

        def limit(self, *_a, **_kw):
            return self

        def execute(self):
            return SimpleNamespace(data=self._rows)

    class _FakeSB:
        def table(self, name):
            if name == "gd_briefs":
                return _Query([{
                    "id": "b1",
                    "headline_id": "h1",
                    "summary": "Summary text",
                    "gd_type": "Case-based",
                    "likely_questions": ["Q1"],
                    "smart_angles": ["A1"],
                    "data_points": ["D1"],
                    "opening_lines": ["Open 1", "Open 2"],
                    "counter_arguments": ["C1"],
                    "closing_lines": ["Close 1"],
                    "how_to_open": None,
                    "how_to_close": "",
                    "created_at": "2026-12-24T00:00:00+00:00",
                }])
            if name == "news_headlines":
                return _Query([{
                    "id": "h1",
                    "title": "Test headline",
                    "source_name": "Mint",
                    "source_url": "https://example.com",
                    "thumbnail_url": None,
                }])
            return _Query([])

    client = TestClient(app)
    with patch("routes.news.get_supabase_client", return_value=_FakeSB()), \
         patch("routes.news.get_verified_user_id", return_value="u1"), \
         patch("routes.news.check_rate_limit", return_value=None), \
         patch("routes.news.check_brief_access", return_value=None):
        res = client.post("/news/briefs/h1", headers={"Authorization": "Bearer test"})
        assert res.status_code == 200
        body = res.json()
        assert body["opening_lines"] == ["Open 1", "Open 2"]
        assert body["closing_lines"] == ["Close 1"]


def test_gd_research_extracts_verified_citations_and_cleans_utm():
    import services.gd_research as gr

    fake_resp = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        text="Recent GST receipts crossed Rs 1.8 lakh crore [mint](https://livemint.com/a?utm_source=openai).\n",
                        annotations=[
                            SimpleNamespace(
                                type="url_citation",
                                url="https://livemint.com/a?utm_source=openai",
                                title="GST Collections Hit High",
                                start_index=10,
                            )
                        ],
                    )
                ],
            )
        ],
        usage=None,
    )
    fake_cli = SimpleNamespace(
        with_options=lambda **_kw: SimpleNamespace(
            responses=SimpleNamespace(create=lambda **_rkw: fake_resp)
        )
    )
    with patch.object(gr, "openai_client", return_value=fake_cli), \
         patch.object(gr, "log_ai_usage", return_value=None):
        dossier = gr.fetch_topic_dossier("Is GST helping small businesses?")
        assert len(dossier["verified_links"]) == 1
        assert dossier["verified_links"][0]["url"] == "https://livemint.com/a"
        assert dossier["verified_links"][0]["title"] == "GST Collections Hit High"
        assert "utm_source" not in dossier["verified_links"][0]["url"]
