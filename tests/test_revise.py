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
        return json.dumps(self.changes.pop(0) if "new version of one" in system else self.first)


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
    first, m = start({"discards": []}, {"nodes": "x"})
    r = again(m, MEMO.replace("February 1, 2027", "February 15, 2027"), first)
    assert len(m.asked) == 3 and "earlier version" not in m.asked[2] and "A4" in plan(r)[0]


def test_another_memo_date_or_instructions_is_read_afresh():
    first, m = start()
    assert alike(MEMO, MEMO) == 1 and alike(MEMO, "Date: January 11, 2027\n\nSomething else.") == 0 == alike(MEMO, MEMO.replace("January 11", "January 12"))
    first.reading["asked"] = "older"
    again(m, MEMO, first)
    assert len(m.asked) == 1 and "earlier version" not in m.asked[0]
