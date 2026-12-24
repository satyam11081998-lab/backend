"""Tests for fast interactive GD brief failover and news brief cache-hit fields."""

from types import SimpleNamespace
from unittest.mock import patch
import time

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


def test_interactive_gd_brief_fails_over_fast_and_cools_down():
    import services.ai_providers as ap

    gemini_calls = []

    def gemini_fail(**kw):
        gemini_calls.append(kw)
        raise RuntimeError("503 UNAVAILABLE")

    def openai_ok(**kw):
        return _json_resp('{"interpretations":["a"],"idea_pool":["b"]}')

    fake_gemini = _FakeClient(gemini_fail)
    fake_openai = _FakeClient(openai_ok)

    with patch.object(ap, "_gemini_client", fake_gemini), \
         patch.object(ap, "_openai_client", fake_openai), \
         patch.object(ap, "_groq_client", None), \
         patch.object(ap, "_load_settings", return_value={}), \
         patch.object(ap, "_gemini_cooldown_until", 0.0):
        resp, model, prov = ap.chat_with_fallback(
            "abstract_brief",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
            max_tokens=2000,
        )
        assert prov == "openai"
        assert model == "gpt-4o"
        assert len(gemini_calls) == 1
        assert gemini_calls[0]["reasoning_effort"] == "low"
        assert fake_gemini.options_log[-1] == {"timeout": 20.0, "max_retries": 0}
        assert ap._gemini_cooldown_until > time.time()

        # Second interactive call skips overloaded Gemini immediately during cooldown.
        _, _, prov2 = ap.chat_with_fallback(
            "gd_brief",
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
            max_tokens=1600,
        )
        assert prov2 == "openai"
        assert len(gemini_calls) == 1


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
