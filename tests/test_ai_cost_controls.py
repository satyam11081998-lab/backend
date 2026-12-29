"""Provider doubles only. Never place real calls or send incident notifications."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from routes import cron
from services import ai_providers as ai, ai_usage, background_budget as budget, incidents
from services.ai_usage import log_ai_usage as record_usage
from services import interview_backup as backup, interview_engine as engine
from services.growth import daily_blog


class Quota(Exception):
    status_code = 429
    code = "insufficient_quota"


def piece(text):
    return NS(choices=[NS(delta=NS(content=text))], usage=None)


def client(fn):
    c = NS(chat=NS(completions=NS(create=fn)))
    c.with_options = Mock(return_value=c)
    return c


@pytest.fixture
def models(monkeypatch):
    first = client(Mock(side_effect=Quota("private provider information")))
    second = client(Mock(return_value=iter([piece("Try this instead.")])))
    monkeypatch.setattr(ai, "_openai_client", first)
    monkeypatch.setattr(ai, "_groq_client", None)
    monkeypatch.setattr(ai, "_gemini_client", second)
    monkeypatch.setattr(ai, "_load_settings", lambda **kw: {"interviewer": "openai"})
    monkeypatch.setattr(ai, "_throttle_gemini", lambda: None)
    monkeypatch.setattr(backup, "_resume_at", 0)
    monkeypatch.setattr(incidents, "degraded", Mock())
    failed, completed = [], []
    monkeypatch.setattr(backup, "log_ai_usage", lambda **kw: failed.append(kw))
    monkeypatch.setattr(engine, "log_ai_usage", lambda **kw: completed.append(kw))
    monkeypatch.delenv("MECE_ALLOW_BUDGETED_BACKGROUND_OPENAI", raising=False)
    return first, second, failed, completed


def test_quota_before_stream_uses_lite_once_and_cools_down(models, monkeypatch):
    first, second, failed, completed = models
    monkeypatch.setattr(engine, "_adaptive_enabled", lambda: False)
    monkeypatch.setattr(engine, "resolve_llm", lambda feature: (first, "gpt-4o-mini", "openai"))
    monkeypatch.setattr(engine, "build_interviewer_messages", lambda **kw: [])
    out = list(engine.stream_interviewer_reply("case", "growth", [], "text", user_id="fixture"))
    assert out == ["Try this instead."]
    assert first.chat.completions.create.call_count == second.chat.completions.create.call_count == 1
    assert first.with_options.call_args.kwargs["max_retries"] == 0
    args = second.chat.completions.create.call_args.kwargs
    assert args["model"] == backup.LITE and args["stream"] and args["max_tokens"] <= 640
    assert "frequency_penalty" not in args and args["reasoning_effort"] == "minimal"
    assert len(failed) == len(completed) == 1 and not failed[0]["success"]
    assert "private" not in repr(failed) and completed[0]["model"] == backup.LITE
    assert incidents.degraded.call_count == 1
    assert backup.cooling()
    assert backup.run(lambda c, m, p: p, (first, "gpt-4o-mini", "openai"))[0] == "gemini"
    monkeypatch.setattr(backup, "_resume_at", 0)
    assert backup.run(lambda c, m, p: p, (first, "gpt-4o-mini", "openai"))[0] == "openai"


def test_first_read_failure_but_no_replay_after_partial_reply(models):
    first, second, failed, _ = models
    def generate(text):
        yield piece(text)
        raise TimeoutError()
    for text in ("", "First part"):
        call = Mock(side_effect=[generate(text), iter([piece("backup")])])
        stream, _, _, provider = backup.run(call, (first, "gpt-4o-mini", "openai"), stream=True)
        if not text:
            assert provider == "gemini" and len(list(stream)) == 1 and call.call_count == 2
        else:
            assert provider == "openai"
            with pytest.raises(TimeoutError):
                list(stream)
            assert call.call_count == 1


def test_pinned_runs_validation_errors_and_backup_failures(models):
    primary = (models[0], "gpt-4o-mini", "openai")
    for error, pinned, count in [(ValueError(), False, 1), (Quota(), True, 1), (TimeoutError(), False, 2)]:
        fn = Mock(side_effect=error)
        with pytest.raises(type(error)):
            backup.run(fn, primary, pinned=pinned)
        assert fn.call_count == count


@pytest.mark.parametrize("feature", list(budget.MODELS))
def test_no_silent_paid_fallback_when_other_provider_fails(models, feature, monkeypatch):
    first, second, *_ = models
    monkeypatch.setattr(ai, "_load_settings", lambda **kw: {feature: "openai"})
    second.chat.completions.create.side_effect = Quota()
    with pytest.raises((Quota, RuntimeError)):
        ai.chat_with_fallback(feature, messages=[{"role":"user","content":"example"}], max_tokens=120)
    first.chat.completions.create.assert_not_called()


def test_no_direct_paid_blog_overrides(models):
    first = models[0]
    assert daily_blog._default_deps()["web_search"] is None
    chat = Mock(side_effect=RuntimeError("budgeted route"))
    with pytest.raises(RuntimeError, match="budgeted route"):
        daily_blog._llm_json(chat, "seo_writer", "system", "user",
                             models=["gpt-4o", "o1"], max_tokens=400, temperature=0.1)
    chat.assert_called_once()
    first.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("feature", list(budget.MODELS))
def test_cron_and_blog_features_never_call_openai_even_with_opt_in(models, feature, monkeypatch):
    first = models[0]
    monkeypatch.setenv("MECE_ALLOW_BUDGETED_BACKGROUND_OPENAI", "1")
    monkeypatch.setattr(ai, "_gemini_client", None)
    monkeypatch.setattr(ai, "_groq_client", None)
    monkeypatch.setattr(ai, "_load_settings", lambda **kw: {feature: "openai"})
    with pytest.raises(RuntimeError):
        ai.chat_with_fallback(feature, messages=[{"role":"user","content":"example"}], max_tokens=80)
    first.chat.completions.create.assert_not_called()


def test_bulk_gemini_rotates_past_daily_quota_without_openai(models, monkeypatch):
    first = models[0]
    tried = []

    def fake_create(**kw):
        tried.append(kw["model"])
        if kw["model"] == ai._GEMINI_LLM:
            raise RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        return NS(choices=[NS(finish_reason="stop", message=NS(content='{"ok": true}'))])

    gem = client(fake_create)
    monkeypatch.setattr(ai, "_gemini_client", gem)
    monkeypatch.setattr(ai, "_gemini_model_cooldown", {})
    monkeypatch.setattr(ai, "_load_settings", lambda **kw: {"news_classify": "groq"})
    resp, model_used, prov = ai.chat_with_fallback(
        "news_classify",
        messages=[{"role": "user", "content": "hi"}],
        response_format={"type": "json_object"},
        max_tokens=100,
    )
    assert prov == "gemini"
    assert model_used != ai._GEMINI_LLM
    assert tried[0] == ai._GEMINI_LLM and tried[1] == model_used
    assert ai._gemini_model_cooldown.get(ai._GEMINI_LLM, 0) > 0
    first.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("error", [None, False, "true", 1, RuntimeError("db offline")])
def test_reservations_fail_closed(models, monkeypatch, error):
    first = models[0]
    db = Mock()
    if isinstance(error, Exception):
        db.rpc.side_effect = error
    else:
        db.rpc.return_value.execute.return_value.data = error
    monkeypatch.setattr(budget, "get_supabase_client", lambda: db)
    with pytest.raises(budget.BudgetHold):
        budget.background_client(first, "daily_content", "gpt-4.1-mini",
                                 {"messages": [{"role": "user", "content": "example"}], "max_tokens": 80})
    first.chat.completions.create.assert_not_called()


def test_budget_positive_reserved_before_payment_no_extra_retry(models, monkeypatch):
    first = models[0]
    order = []
    def record(key, cost):
        assert key == "daily_content" and 3200 < cost < 100000
        order.append("reserve")
    monkeypatch.setattr(budget, "reserve", record)
    cli = budget.background_client(first, "daily_content", "gpt-4.1-mini",
                                   {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2000})
    assert order == ["reserve"]
    assert cli.with_options.call_args.kwargs["max_retries"] == 0
    with pytest.raises(budget.BudgetHold):
        budget.estimate("daily_content", "gpt-4o", {})
    with pytest.raises(budget.BudgetHold):
        budget.estimate("daily_content", "gpt-4.1-mini", {"max_tokens":20, "tools":[{}], "messages":[{}]})


def test_resumed_cron_cannot_repeat_after_unsuccessful_article(monkeypatch):
    monkeypatch.setenv("CRON_SECRET", "fixture")
    monkeypatch.setenv("MECE_RESUME_SCHEDULED_BLOG","1")
    monkeypatch.setattr(daily_blog, "config", lambda: {"enabled":True,"daily_target":4})
    monkeypatch.setattr(ai_usage,"assert_daily_budget",lambda:None)
    monkeypatch.setattr(cron,"get_supabase_client",lambda:None)
    latch = Mock(side_effect=[None, budget.BudgetHold()])
    monkeypatch.setattr(budget, "reserve", latch)
    run = Mock(return_value={"status":"skipped","trace":{"research":[{"errors":["private"]}]}})
    monkeypatch.setattr(daily_blog, "run_daily", run)
    for _ in range(2):
        assert "private" not in str(cron.cron_daily_blog("fixture"))
    assert run.call_count == 1 and run.call_args.kwargs["rotate"]
    assert latch.call_count == 2


def test_spend_pages_and_responses_usage(monkeypatch):
    rows = [{"id":n, "est_cost_usd":0.01} for n in range(1,1004)]
    db = Mock()
    db.table.return_value.select.return_value.gte.return_value.gt.side_effect = lambda _, cursor: NS(
        order=lambda field: NS(limit=lambda n: NS(execute=lambda: NS(data=rows[cursor:cursor+n]))))
    monkeypatch.setattr(ai_usage, "get_supabase_client",lambda:db)
    assert ai_usage._read_spend_today() == 10.03
    ledger = []
    monkeypatch.setattr(ai_usage,"_write_usage_row",ledger.append)
    record_usage(model="gpt-4.1-mini",response=NS(usage=NS(input_tokens=1000,output_tokens=2000)))
    assert ledger[0]["est_cost_usd"] == 0.0036
