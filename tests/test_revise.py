import json

from hpu import ingest_text
from hpu.decision import ChatDecider
from hpu.revise import alike

from test_steady import MEMO, reply


class Model:
    """Reads the memo with `first`, and answers about changes with the rest in turn. Second looks are counted apart."""
    def __init__(self, first, *changes):
        self.first, self.changes, self.asked, self.looks = first, list(changes), [], []

    def complete(self, system, user):
        if system.startswith("You check"):
            self.looks.append(user)
            return json.dumps([{"n": int(x.split("]")[0]), "verdict": "no", "why": "small talk"} for x in user.split("[")[1:]])
        self.asked.append(user)
        reply = (self.changes.pop(0) if "new version of one" in system else self.first)
        return reply if isinstance(reply, str) else json.dumps(reply)


def start(*changes, **over):
    m = Model(reply(**over), *changes)
    return ingest_text(MEMO, client=m, decider=ChatDecider(m)), m


def again(m, text, first):
    m.asked.clear(), m.looks.clear()
    return ingest_text(text, client=m, decider=ChatDecider(m), before=json.loads(json.dumps(first.reading)))


def plan(r):
    return {n["id"]: n for n in r.document["nodes"]}, sorted(json.dumps(e) for e in r.document["edges"])


def test_the_same_memo_is_not_asked_about_again():
    first, m = start()
    second = again(m, MEMO, first)
    assert second.document == first.document and second.report == first.report and second.reading == first.reading and not m.asked and not m.looks


def test_a_line_that_says_nothing_changes_nothing():
    first, m = start({"discards": [{"sentence": 10, "category": "zero_value", "reason": "sign-off"}]})
    r = again(m, MEMO + "\nSincerely, Ines\n", first)
    assert plan(r) == plan(first) and len(m.asked) == 1 and [d.sentence for d in r.report.discards] == [10]
    assert len(m.looks) == 1 and m.looks[0].count("[") == 1  # only the new line gets a second look
    third = again(m, MEMO + "\nSincerely, Ines\n", r)
    assert third.document == r.document and not m.asked and not m.looks


def test_a_line_filed_under_nothing_is_not_kept():
    first, m = start({"provenance": {"10": [{"category": "low_value"}], "X9": [10]}, "discards": [{"sentence": 10, "category": "zero_value", "reason": "sign-off"}]}, {"provenance": {"X9": [10]}})
    r = again(m, MEMO + "\nSincerely, Ines\n", first)
    assert len(m.asked) == 1 and [d.sentence for d in r.report.discards] == [10] and "X9" not in r.report.provenance
    r = again(m, MEMO + "\nSincerely, Ines\n", first)
    assert [d.sentence for d in r.report.review] == [10]


def test_a_line_at_the_top_moves_the_numbers():
    first, m = start({"discards": [{"sentence": 1, "category": "zero_value", "reason": "greeting"}]})
    r = again(m, MEMO.replace("2027\n\n", "2027\n\nHello all.\n\n", 1), first)
    assert plan(r) == plan(first) and r.report.provenance["A5"] == [9] and first.report.provenance["A5"] == [8]


def test_a_changed_figure_changes_only_its_own_element():
    new = {"id": "A4", "node": "Action", "description": "Tracker", "start_date": "2027-01-11", "due_date": "2027-02-15"}
    sneaky = {"id": "O1", "node": "Objective", "statement": "99 depots", "target_value": 99, "deadline": "2027-12-15"}
    first, m = start({"nodes": [new, sneaky], "provenance": {"A4": [7], "O1": [1]}, "gone": ["A1"], "edges": [["A1", "supports", "O2", {}]]})
    r = again(m, MEMO.replace("February 1, 2027", "February 15, 2027"), first)
    was, now = plan(first), plan(r)
    assert now[0]["A4"]["due_date"] == "2027-02-15" and {k: v for k, v in now[0].items() if k != "A4"} == {k: v for k, v in was[0].items() if k != "A4"}
    assert now[1] == was[1] and "Elements to check, because their sentences changed: A4" in m.asked[0]


def test_new_work_is_added_and_removed_work_goes():
    more = {"id": "A6", "node": "Action", "description": "Audit", "start_date": "2027-01-11", "due_date": "2027-03-10"}
    first, m = start({"nodes": [more], "provenance": {"A6": [9]}, "gone": ["A4"]})
    r = again(m, MEMO.replace("A tracker is ready by February 1, 2027. ", "").replace("$900,000.", "$900,000. An audit ends by March 10, 2027."), first)
    assert "A4" not in plan(r)[0] and plan(r)[0]["A6"]["due_date"] == "2027-03-10" and not r.report.review


def test_an_element_whose_sentence_changed_is_never_kept_unchecked():
    first, m = start({"discards": []}, {"gone": ["A4"], "discards": [{"sentence": 7, "category": "low_value", "reason": "dropped"}]})
    r = again(m, MEMO.replace("A tracker is ready by February 1, 2027.", "We no longer need a tracker."), first)
    assert len(m.asked) == 2 and "A4 must be in nodes, or in gone" in m.asked[1] and "A4" not in plan(r)[0]


def test_useless_answers_lead_to_a_fresh_reading():
    first, m = start({"discards": []}, {"nodes": "x"}, {})
    r = again(m, MEMO.replace("February 1, 2027", "February 15, 2027"), first)
    assert len(m.asked) == 4 and "earlier version" not in m.asked[3] and "A4" in plan(r)[0]


def test_another_memo_date_or_instructions_is_read_afresh():
    first, m = start()
    assert alike(MEMO, MEMO) == 1 and alike(MEMO, "Date: January 11, 2027\n\nSomething else.") == 0 == alike(MEMO, MEMO.replace("January 11", "January 12"))
    first.reading["asked"] = "older"
    again(m, MEMO, first)
    assert len(m.asked) == 1 and "earlier version" not in m.asked[0]


LATER = MEMO.replace("April 30, 2027", "May 7, 2027")
LEASES = {"id": "A1", "node": "Action", "description": "Sign leases", "start_date": "2027-01-11", "due_date": "2027-05-07"}


def test_what_the_change_does_not_touch_need_not_be_repeated():
    group = {"nodes": [{"id": "P2", "node": "Plan", "name": "Sites"}], "provenance": {"P2": [2]}}
    first, m = start({"nodes": [LEASES], "provenance": {"A1": [2]}}, **group)
    r = again(m, LATER, first)
    assert len(m.asked) == 1 and "P2" in m.asked[0].split("Elements to check")[1] and plan(r)[0]["P2"] == plan(first)[0]["P2"]
    assert r.report.provenance["P2"] == [2] and plan(r)[0]["A1"]["due_date"] == "2027-05-07"


def test_what_still_says_the_old_thing_is_asked_for_again():
    first, m = start({"nodes": [], "provenance": {}}, {"nodes": [LEASES]})
    r = again(m, LATER, first)
    assert "A1 must be in nodes, or in gone: the memo no longer says 2027-04-30" in m.asked[1] and plan(r)[0]["A1"]["due_date"] == "2027-05-07"


def test_a_name_that_is_gone_is_found_in_the_neighbours_too():
    doc = reply()
    doc["nodes"] = [{**n, "owner": "Ines"} if n["id"] in ("A1", "A2") else n for n in doc["nodes"]]
    moved = [{**n, "owner": "Omar"} for n in doc["nodes"] if n["id"] in ("A1", "A2")]
    first, m = start({"nodes": moved[:1]}, {"nodes": moved}, nodes=[])
    first = ingest_text(MEMO, client=Model(doc))
    r = again(m, MEMO.replace("Ines signs", "Omar signs"), first)
    assert "A2 must be in nodes" in m.asked[1] and {plan(r)[0][a]["owner"] for a in ("A1", "A2")} == {"Omar"}


def test_an_answer_that_repeats_the_old_thing_is_sent_back():
    first, m = start({"nodes": [{**LEASES, "due_date": "2027-04-30"}]}, {"nodes": [LEASES]})
    r = again(m, LATER, first)
    assert "A1 still says 2027-04-30" in m.asked[1] and plan(r)[0]["A1"]["due_date"] == "2027-05-07"


def test_talk_and_odd_edges_around_the_answer_do_no_harm():
    answer = {"nodes": [LEASES], "edges": [{"op": "set_edge", "id": "A1"}, ["A1", "set_edge", "O1", "supports"], ["A1", "consumes", "R2", {"amount": 0}]]}
    first, m = start("- Sentence [2] changed, see {A1}.\n```json\n" + json.dumps(answer) + "\n```")
    r = again(m, LATER, first)
    assert len(m.asked) == 1 and plan(r)[0]["A1"]["due_date"] == "2027-05-07" and plan(r)[1] == plan(first)[1]


def test_what_a_plan_aims_for_follows_its_goal():
    aim = [["P1", "decomposed_into", "A3", {}], ["O2", "decomposed_into", "P1", {"planned_target": 60, "planned_deadline": "2027-09-30"}]]
    goal = {"id": "O2", "node": "Objective", "statement": "65% bookings", "target_value": 65, "deadline": "2027-09-30"}
    first, m = start({"nodes": [goal], "provenance": {"O2": [4]}}, edges=aim)
    r = again(m, MEMO.replace("to 60%", "to 65%"), first)
    assert [e[3]["planned_target"] for e in r.document["edges"] if e[:3] == ["O2", "decomposed_into", "P1"]] == [65]


def test_neighbours_only_take_on_what_the_new_text_says():
    work = {n["id"]: n for n in reply()["nodes"]}
    says = {"nodes": [{**work["A5"], "owner": "Omar", "description": "Hire everyone"}], "gone": ["A4", "R2"], "provenance": {"A5": [10]}}
    first, m = start(says)
    r = again(m, MEMO.rstrip() + " Omar does the hiring.\n", first)
    was, now = plan(first)[0], plan(r)[0]
    assert now.pop("A5") == {**was.pop("A5"), "owner": "Omar"} and now == was and r.report.provenance["A5"] == [8, 10]


def test_a_sign_off_does_not_take_a_name_from_the_work_above_it():
    signed = MEMO + "\nInes\n"
    doc = reply(provenance={}, discards=[{"sentence": 10, "category": "zero_value", "reason": "name"}])
    doc["nodes"] = [{**n, "owner": "Ines"} if n["id"] == "A5" else n for n in doc["nodes"]]
    m = Model(doc, {"discards": [{"sentence": 10, "category": "zero_value", "reason": "sign-off"}], "gone": ["A5"]})
    first = ingest_text(signed, client=m)
    r = again(m, signed.replace("\nInes\n", "\nSincerely,\nInes\n"), first)
    assert plan(r) == plan(first) and len(m.asked) == 1


def test_everyday_words_and_worked_out_dates_do_not_draw_in_other_work():
    doc = reply()
    doc["nodes"] = [{**n, "description": "Tracker for everybody"} if n["id"] == "A4" else {**n, "start_date": "2027-08-31", "due_date": "2027-09-30"} if n["id"] == "A5" else n for n in doc["nodes"]]
    first = ingest_text(MEMO.replace("The sites open by", "The sites open for good by"), client=Model(doc))
    m = Model(doc, {"gone": ["A2"]})
    r = again(m, MEMO.replace(" The sites open by August 31, 2027.", ""), first)
    assert len(m.asked) == 1 and m.asked[0].endswith("because their sentences changed: A2") and set(plan(first)[0]) - set(plan(r)[0]) == {"A2"}
