"""No external services. Separate physical attempts from ranked attempts."""
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from fastapi import HTTPException
from services.ranking import first_interview
from routes.attempts import _start_or_resume


@pytest.mark.parametrize("ranked,first,rows,eligible", [
    (False, True, [], False), (False, False, [], False),
    (True, True, [], True), (True, False, [], True),
    (True, False, [{"id": "ranked"}], False), (True, False, None, False),
])
def test_first_ranked(ranked, first, rows, eligible):
    db = MagicMock()
    view = db.table.return_value
    view.select.return_value.eq.return_value.eq.return_value.limit.return_value.execute.return_value.data = rows
    assert first_interview(db, "U", "C", ranked, first) is eligible
    if ranked and not first:
        db.table.assert_called_once_with("mece_first_ranked_attempts")
    else:
        db.table.assert_not_called()


def attempt(db):
    return _start_or_resume(db, "U", SimpleNamespace(case_id="C", mode="whiteboard"), {}, "free", 7)


def test_limit_does_not_fall_back_to_another_mode():
    db = MagicMock()
    attempts = db.table.return_value
    attempts.insert.return_value.execute.side_effect = Exception("MECE_LEARNING_LIMIT")
    with pytest.raises(HTTPException) as error:
        attempt(db)
    assert (error.value.status_code, error.value.detail) == (403, "learning_limit")
    attempts.insert.assert_called_once()


def test_resume_does_not_charge_again():
    db = MagicMock()
    attempts = db.table.return_value
    result = attempts.select.return_value.eq.return_value.eq.return_value.eq.return_value.order.return_value.limit.return_value.execute.return_value
    result.data = [dict(id="previous", case_id="C", tier_at_start="free", clarification_quota=7,
                        clarification_used=2, status="active", teaching_policy="coached")]
    assert attempt(db).attempt_id == "previous"
    attempts.insert.assert_not_called()
