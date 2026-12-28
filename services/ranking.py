"""The case bank counts physical attempts. Points count the first ranked one."""


def first_interview(db, user_id, case_id, ranked, first_attempt):
    if not ranked:
        return False
    if first_attempt:
        return True
    # An inconclusive read must never produce duplicate points.
    result = (db.table("mece_first_ranked_attempts").select("id")
              .eq("user_id", user_id).eq("case_id", case_id).limit(1).execute())
    return result.data == []
