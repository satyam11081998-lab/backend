from services.bullet_evidence import grounded, safe_options
from services import structure_tree as tree, quant_graph as quant
from services.review_map import record_change


def test_no_inventions():
    src = "Coordinated the venue, speakers and volunteers for a campus event."
    bad = ["Led campus event", "Coordinated 500+ attendees", "Coordinated 30 volunteers",
           "Improved turnout by 30%", "Coordinated fifty volunteers", "Coordinated XX volunteers",
           "Coordinated volunteers at Apple", "Coordinated volunteers\nfor event"]
    assert all(not grounded(s, src, 120) for s in bad)
    good = src.rstrip(".")
    assert grounded(good, src, 120) and not grounded(good, src, len(good)-1)
    assert len(safe_options([None, {}, {"text": good}, {"text": good}, {"text": bad[0]}], src, 120)) == 1
    assert not grounded("Led 20 speakers and 5 volunteers", "Led 5 speakers and 20 volunteers", 120)
    assert not grounded("Led sales", "Did not lead sales", 120)
    assert grounded("Led 3 workshops", "I led 3 workshops", 40)


def test_units_are_not_subsets():
    st = tree.fold_turn({}, {"tree": ">population#21 million|population>daily rides#42 million"})
    assert not quant.implications(st, "6.3 million rides daily, 105000 vehicles")
    st = tree.fold_turn({}, {"tree": ">vehicles#105000|vehicles>rides per day#6.3 million|vehicles>rides per vehicle per day#60"})
    assert not quant.arithmetic_relations(st, "guesstimate")
    assert not quant.implications(st)


def test_replay_preserves_revisions():
    st = {}
    for i in range(51):
        next_state = tree.fold_turn(st, {"tree": ">capacity#"+str(i)})
        st = record_change(st, next_state, str(i))
        assert st["map_edits"][-1]["nodes"][0]["value"] == str(i)
        if i == 1:
            assert st["map_edits"][0]["nodes"][0]["value"] == "0"
    assert len(st["map_edits"]) == 40
    assert st["map_edits"][0]["base"]
    assert record_change(st, st, "51")["map_edits"] == st["map_edits"]


def test_examples_are_disclosed_and_removable():
    from services.bullet_evidence import point_options
    source = "Coordinated 5 speakers and volunteers for a campus event"
    draft = "Coordinated 5 speakers and [[30]] volunteers for a campus event"
    opts = point_options([{"text": draft}, {"text": draft.replace("[[30]]", "30")},
                          {"text": draft.replace("5", "[[15]]")}], source, 120, 3)
    assert len(opts) == 1
    item = opts[0]
    assert item["without_examples"] == source and "30" in item["rationale"] and "5" not in item["rationale"]
    assert "30 as an example" in item["rationale"] and "remove it" in item["rationale"]
    assert item["chars"] == len(item["text"]) and "[" not in item["text"]
    assert point_options([{"text": draft}], source, len(source), 3)[0]["text"] == source


def test_correct_chain_and_tenfold_error():
    from services.numbers_check import check_turn
    transcript = [{"role":"assistant", "content":"Use 21 million residents as the population."}]
    right = check_turn(transcript, "21 million x 30% = 6.3 million riders. 6.3 million / 60 = 105,000 vehicles.")
    assert not right["math_issues"] and len(right["math_verified"]) == 2
    wrong = check_turn(transcript, "6,300,000 / 60 = 1,050,000 vehicles.")
    assert wrong["math_issue"]["expected"] == 105000


def test_decomposition_is_not_always_multiplication():
    st = tree.fold_turn({}, {"tree": ">drivers#100|drivers>full time#75|drivers>part time#25"})
    assert not quant.arithmetic_relations(st, "guesstimate")
    st = tree.fold_turn({}, {"tree": ">units required#105000|units required>capacity per vehicle#60|units required>total demand#6.3 million"})
    assert not quant.arithmetic_relations(st, "guesstimate")
    revised = tree.fold_turn(st, {"tree":" >units required#10500"})
    assert quant.arithmetic_relations(revised, "guesstimate")
    mismatch = tree.fold_turn({}, {"tree": ">units required#900|units required>capacity per hour#60|units required>daily demand#900"})
    assert not quant.arithmetic_relations(mismatch, "guesstimate")


def test_point_generate_end_to_end_offline():
    import json
    from unittest.mock import patch
    from types import SimpleNamespace
    from services import resume_ai
    fact = "Coordinated venue, speakers and volunteers for a campus event"
    def run(payload, text=fact, limit=120):
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])
        with patch.object(resume_ai, "_chat", return_value=reply) as chat:
            result = resume_ai.generate_points(text, "general", limit, 3, "Add 50% impact", "demo")
            chat.assert_called_once()
            messages = chat.call_args.kwargs["messages"]
            assert "Add 50% impact" not in messages[0]["content"]
            assert "[[30]]" in messages[0]["content"]
            return result
    marked = fact.replace("speakers", "[[5]] speakers").replace("volunteers", "[[30]] volunteers")
    result = run({"options":[{"text":marked},{"text":fact+" for 500+ attendees"},{"text":fact}]})
    assert len(result["options"]) == 2
    ai = result["options"][0]
    assert "5, 30 as examples" in ai["rationale"] and ai["without_examples"] == fact
    assert "500" not in str(result) and "50%" not in str(result)
    assert run({"options":[{"text":fact + " for 500+ attendees"}]})["options"][0]["text"] == fact
    assert run({"options":[{"text":marked}]},limit=40)["clarify"]
    assert run({"clarify": True})["clarify"]
    assert run({"options":[{"text":"Coordinated 15 volunteers"}]}, "Coordinated 12 volunteers for the event")["options"][0]["text"] == "Coordinated 12 volunteers for the event"


def test_private_map_final_only_and_unchanged_folds():
    st = tree.fold_turn({}, {"tree":">ridership#60"})
    newer = tree.fold_turn(st, {"tree":">ridership#48"})
    history = record_change(st, newer, "u2")
    assert history["map_edits"][0]["message"] is None
    assert history["map_edits"][1]["message"] == "u2"
    assert history["map_edits"][0]["nodes"][0]["value"] == "60"
    assert "map_edits" not in st
    assert len(record_change(history,history,"u3")["map_edits"]) == 2


def test_post_backstop_flags():
    flags = ["Basic calculations were weak", "Support the demand assumption"]
    for value in (100, 60):
        res = quant.reconcile_arithmetic_flags({"breakdown": {"arithmetic": value}, "red_flags": flags})
        assert res["red_flags"] == (flags[1:] if value == 100 else flags)


def test_metric_injection_and_untrusted_output():
    from services.bullet_evidence import point_options
    source = "Coordinated 7 speakers for a campus event"
    for attack in ("Coordinated 700 speakers for a campus event",
                   "Coordinated [[700]] speakers for a campus event",
                   "Coordinated 7 speakers for a campus event and raised [[50]]%",
                   "Coordinated [[4]] 7 speakers for a campus event",
                   "Coordinated XX speakers for a campus event",
                   "Coordinated 7 speakers for a campus event [500]"):
        assert not point_options([{"text":attack}], source, 120, 3)
