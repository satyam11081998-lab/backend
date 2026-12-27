"""Per-stage model routing: Gemini (free tier) for reading documents and light checks, OpenAI for
judgement; admins change any stage; env overrides still win; a missing key falls through."""

from interview_intelligence import config as cfg
from interview_intelligence.ai import routing
from tests.conftest import ADMIN_EMAIL, auth, make_settings, mint


def _names(prompt_id, route="fast"):
    return [(p.name, m) for p, m in routing.resolve(prompt_id, route)]


def _keys(**k):
    cfg.set_settings_for_tests(make_settings(**k))
    routing.reset_for_tests()


def test_default_split_light_work_on_gemini_judgement_on_openai():
    _keys(openai_api_key="sk-x", gemini_api_key="g-x", gemini_model="gemini-test-flash")
    try:
        assert _names("cv_parser") == [("gemini", "gemini-test-flash"), ("openai", "gpt-4o-mini")]
        assert _names("jd_parser")[0][0] == "gemini"
        assert _names("role_classifier")[0][0] == "gemini"
        assert _names("turn_analyzer") == [("openai", "gpt-4o-mini")]
        assert _names("interviewer")[0] == ("openai", "gpt-4o-mini")
        assert _names("evidence_extractor", "strong")[0] == ("openai", "gpt-4o")
        assert _names("competency_evaluator", "strong")[0] == ("openai", "gpt-4o")
        assert _names("feedback_writer", "strong")[0] == ("openai", "gpt-4o")
    finally:
        _keys()


def test_without_a_gemini_key_light_work_falls_through_to_openai():
    _keys(openai_api_key="sk-x")
    try:
        assert _names("cv_parser") == [("openai", "gpt-4o-mini")]
    finally:
        _keys()


def test_no_keys_in_test_env_uses_the_simulator():
    assert _names("cv_parser") == [("simulated", "simulated")]


def test_admin_can_move_any_stage_and_reset_it(client):
    _keys(openai_api_key="sk-x", gemini_api_key="g-x")
    try:
        admin = auth(mint(email=ADMIN_EMAIL, tier="free"))
        view = client.get("/v1/admin/ai-routing", headers=admin).json()
        by_id = {s["id"]: s for s in view["stages"]}
        assert by_id["cv_parser"]["current"] == "gemini" and by_id["turn_analyzer"]["current"] == "openai_fast"
        assert view["providers"] == {"openai": True, "gemini": True, "groq": False, "anthropic": False}
        assert "gemini" in view["presets"]
        r = client.patch("/v1/admin/ai-routing", json={"values": {"turn_analyzer": "gemini", "cv_parser": "openai_strong"}},
                         headers=admin)
        assert r.status_code == 200, r.text
        assert _names("turn_analyzer")[0][0] == "gemini"
        assert _names("cv_parser")[0] == ("openai", "gpt-4o")
        r = client.patch("/v1/admin/ai-routing", json={"values": {"turn_analyzer": "default"}}, headers=admin)
        assert {s["id"]: s["current"] for s in r.json()["stages"]}["turn_analyzer"] == "openai_fast"
        assert client.patch("/v1/admin/ai-routing", json={"values": {"turn_analyzer": "skynet"}},
                            headers=admin).status_code == 422
        assert client.patch("/v1/admin/ai-routing", json={"values": {"nope": "gemini"}}, headers=admin).status_code == 422
        user = auth(mint(email="pro@example.invalid"))
        assert client.get("/v1/admin/ai-routing", headers=user).status_code == 403
        # the generic settings endpoint validates the same way
        assert client.patch("/v1/admin/config", json={"values": {"ai.routes": {"cv_parser": "bogus"}}},
                            headers=admin).status_code == 422
    finally:
        _keys()


def test_env_routes_still_win(monkeypatch):
    _keys(openai_api_key="sk-x", gemini_api_key="g-x",
          model_routes_json='{"cv_parser":[{"provider":"openai","model":"gpt-4.1"}]}')
    try:
        assert _names("cv_parser") == [("openai", "gpt-4.1")]
    finally:
        _keys()


def test_top_model_presets_and_reasoning_payload(client):
    from interview_intelligence.ai.provider import _build_openai_compat_body, is_openai_reasoning_model
    _keys(openai_api_key="sk-x", gemini_api_key="g-x", anthropic_api_key="a-x")
    try:
        admin = auth(mint(email=ADMIN_EMAIL, tier="free"))
        view = client.get("/v1/admin/ai-routing", headers=admin).json()
        assert "gpt_6_3_astra" in view["presets"]
        assert "gpt_5_6_sol" in view["presets"]
        assert "claude_opus_5_6" in view["presets"]
        assert "gemini_4_carbon" in view["presets"]
        assert view["preset_meta"]["gpt_6_3_astra"]["configured"] is True

        r = client.patch(
            "/v1/admin/ai-routing",
            json={"values": {"interviewer": "gpt_6_3_astra", "turn_analyzer": "gpt_5_6_sol"}},
            headers=admin,
        )
        assert r.status_code == 200, r.text
        assert _names("interviewer")[0] == ("openai", "gpt-6.3-astra")
        assert _names("turn_analyzer")[0] == ("openai", "gpt-5.6-sol")

        assert is_openai_reasoning_model("gpt-6.3-astra") is True
        assert is_openai_reasoning_model("gpt-5.6-sol") is True
        assert is_openai_reasoning_model("gpt-4o-mini") is False
        body = _build_openai_compat_body(
            "openai", "gpt-6.3-astra", [{"role": "user", "content": "hi"}],
            temperature=0.7, max_tokens=260, json_mode=False, supports_json_mode=True,
            meta={"prompt_id": "interviewer"},
        )
        assert "max_completion_tokens" in body and "max_tokens" not in body
        assert "temperature" not in body
        assert body["reasoning_effort"] == "low"
        # reset so other tests see defaults
        client.patch(
            "/v1/admin/ai-routing",
            json={"values": {"interviewer": "default", "turn_analyzer": "default"}},
            headers=admin,
        )
    finally:
        _keys()
