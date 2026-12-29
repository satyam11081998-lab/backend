"""The spending pause precedes even configuration and model discovery."""
import pytest
from fastapi import HTTPException
from routes import cron


@pytest.mark.parametrize("setting", [None, "", "true", "0", "unexpected"])
def test_pause_even_if_old_blog_flag_enabled(monkeypatch, setting):
    monkeypatch.setenv("CRON_SECRET", "fixture")
    monkeypatch.setenv("DAILY_BLOG_ENABLED", "1")
    if setting is None:
        monkeypatch.delenv("MECE_RESUME_SCHEDULED_BLOG", raising=False)
    else:
        monkeypatch.setenv("MECE_RESUME_SCHEDULED_BLOG", setting)
    monkeypatch.setattr(cron, "get_supabase_client", lambda: pytest.fail("no database call"))
    with pytest.raises(HTTPException) as denied:
        cron.cron_daily_blog("wrong")
    assert denied.value.status_code == 401
    result = cron.cron_daily_blog("fixture")
    assert result.status == "skipped"
    assert result.details == {"enabled": False, "reason": "cost_pause"}
