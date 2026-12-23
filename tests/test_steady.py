import datetime as dt
import json

from hpu import ingest_text
from hpu.steady import next_time, swapped

MEMO = """Date: January 11, 2027

We will run 24 depots by December 15, 2027, up from 18. Ines signs the leases by April 30, 2027. The sites open by August 31, 2027.

Bookings go from 35% to 60% by September 30, 2027. The new site starts on March 1, 2027 and is live by June 1, 2027. It has $600,000.

A tracker is ready by February 1, 2027. We hire 3 fitters at $90,000 by May 1, 2027. The staff budget is $900,000.
"""


def reply(**over):
    goal = lambda i, s, v, d: {"id": i, "node": "Objective", "statement": s, "target_value": v, "deadline": d}
    work = lambda i, s, a, b: {"id": i, "node": "Action", "description": s, "start_date": a, "due_date": b}
    metric = lambda i, s, u, v: {"id": i, "node": "Metric", "name": s, "unit": u, "current_value": v}
    doc = {"meta": {"as_of": "2027-01-11"}, "discards": [],
           "nodes": [goal("O1", "24 depots", 24, "2027-12-15"), goal("O2", "60% bookings", 60, "2027-09-30"), metric("M1", "Depots", "depots", 18), metric("M2", "Booking share", "percent", 35),
                     work("A1", "Sign leases", "2027-01-11", "2027-04-30"), work("A2", "Open sites", "2027-02-02", "2027-08-31"), work("A3", "New site", "2027-03-01", "2027-06-01"),
                     work("A4", "Tracker", "2027-01-20", "2027-02-01"), work("A5", "Hire fitters", "2027-01-11", "2027-05-01"),
                     {"id": "P1", "node": "Plan", "name": "Growth"}, {"id": "R1", "node": "Resource", "name": "Site", "type": "budget", "capacity": 600000},
                     {"id": "R2", "node": "Resource", "name": "Staff", "type": "budget", "capacity": 900000}],
           "edges": [["O1", "measured_by", "M1", {}], ["O2", "measured_by", "M2", {}], ["A2", "depends_on", "A1", {}]],
           "provenance": {"O1": [1], "M1": [1], "A1": [2], "A2": [3], "O2": [4], "M2": [4], "A3": [5], "R1": [6], "A4": [7], "A5": [8], "R2": [9]}}
    return doc | {k: doc[k] + v if isinstance(v, list) else {**doc[k], **v} for k, v in over.items()}


class Says:
    def __init__(self, *docs):
        self.left, self.asked = [json.dumps(d) for d in docs], []

    def complete(self, system, user):
        self.asked.append(user)
        return self.left.pop(0)


def read(*docs, rounds=3):
    model = Says(*docs)
    r = ingest_text(MEMO, client=model, rounds=rounds)
    return r, model, {n["id"]: n for n in r.document["nodes"]}, {(e[0], e[1], e[2]): (e[3] if len(e) > 3 else {}) for e in r.document["edges"]}


def test_slips_of_form_do_not_send_the_answer_back():
    r, model, _, edges = read(reply(nodes=[{"id": "S1", "node": "Strategy", "statement": "Grow"}, {"id": "H1", "node": "Assumption", "statement": "Rates hold"}, {"id": "H2", "node": "Assumption", "statement": "Survey passed"},
                                               {"id": "I1", "node": "Intent", "statement": "Lead"}, {"id": "P2", "node": "Plan", "name": "Sites", "assumptions": "holds(H1)"}], edges=[
        ["P1", "decomposed_into", "A1", {"planned_target": None}], ["A1", "supports", "O1", {"contribution": "leases"}], ["S1", "assumes", "H1", {}], ["A5", "consumes", "R2", {"amount": None}],
        ["O1", "pursues", "I1", {}], ["A1", "constrained_by", "H1", {}], ["A1", "assumes", "H2", {}]]))
    assert ("O1", "pursues", "I1") not in edges and ("P1", "assumes", "H2") in edges
    assert len(model.asked) == 1 and edges["A1", "supports", "O1"] == {} and ("P1", "assumes", "H1") in edges and ("A5", "consumes", "R2") not in edges


def test_work_serves_the_goal_of_its_paragraph_and_other_links_wait_for_a_person():
    r, _, _, edges = read(reply(edges=[["A4", "supports", "O2", {}], ["A1", "supports", "O1", {}]]))
    assert {(a, b) for a, k, b in edges if k == "supports"} == {("A1", "O1"), ("A2", "O1"), ("A3", "O2")}
    assert "A2 supports O1: they are in the same paragraph" in r.report.inferred
    hpu = r.hpu()
    assert hpu.loose_work() == {"A4": {"goal": "O2", "why": "the model's guess when it read the memo"}, "A5": None}
    hpu.connect({"A4": "O2"})
    assert set(hpu.loose_work()) == {"A5"}


def test_a_link_the_memo_states_is_kept():
    named = MEMO.replace("A tracker is ready by February 1, 2027.", "A tracker is ready by February 1, 2027 to raise the share of bookings.")
    r = ingest_text(named, client=Says(reply(edges=[["A4", "supports", "O2", {}]])))
    assert ["A4", "supports", "O2"] in [e[:3] for e in r.document["edges"]]


def test_a_piece_of_work_is_not_also_a_goal():
    extra = {"nodes": [{"id": "O3", "node": "Objective", "statement": "Sites open", "target_value": 100, "deadline": "2027-08-31"}, {"id": "M3", "node": "Metric", "name": "Open", "unit": "percent", "current_value": 0}],
             "edges": [["O3", "measured_by", "M3", {}]], "provenance": {"O3": [3], "M3": [3]}}
    r, _, nodes, _ = read(reply(**extra))
    assert "O3" not in nodes and "M3" not in nodes and any("“Sites open” is work (A2)" in x for x in r.report.inferred)
    r, _, nodes, _ = read(reply(**extra | {"provenance": {"O3": [1], "M3": [1]}}))  # another sentence: a goal of its own
    assert "O3" in nodes


def test_a_goal_measured_by_another_goals_figure_is_sent_back_then_put_right():
    wrong = reply()
    wrong["nodes"] = [n for n in wrong["nodes"] if n["id"] != "M1"]
    wrong["edges"] = [["O1", "measured_by", "M2", {}]] + wrong["edges"][2:]
    del wrong["provenance"]["M1"]
    assert swapped(wrong, wrong["provenance"]) == [("O1", "M2", "O2")]
    _, model, _, edges = read(wrong, reply())
    assert "O1 is measured by M2, but M2 comes from the sentences of O2" in model.asked[1] and ("O1", "measured_by", "M1") in edges
    _, _, _, edges = read(wrong, rounds=1)
    assert ("O2", "measured_by", "M2") in edges and not [e for e in edges if e[0] == "O1" and e[1] == "measured_by"]


def test_made_up_spending_is_left_out():
    _, _, _, edges = read(reply(edges=[["A1", "consumes", "R2", {"amount": 0}], ["A2", "consumes", "R2", {"amount": 450000}], ["A3", "consumes", "R2", {"amount": 900000}], ["A5", "consumes", "R2", {"amount": 270000}]]))
    assert [(a, e["amount"]) for (a, k, _), e in edges.items() if k == "consumes"] == [("A5", 270000)]  # 3 at 90,000


def test_getting_ready_is_not_counted_on_top_of_the_result():
    both = [["A1", "supports", "O1", {"contribution": 6}], ["A2", "supports", "O1", {"contribution": 6}]]
    _, _, _, edges = read(reply(edges=both))
    assert edges["A1", "supports", "O1"] == {} and edges["A2", "supports", "O1"]["contribution"] == 6
    _, _, _, edges = read(reply(edges=[[*e[:3], {"contribution": 3}] for e in both]))  # together they are just what the goal needs
    assert edges["A1", "supports", "O1"]["contribution"] == 3


def test_work_starts_when_the_memo_says_or_when_it_can():
    _, _, nodes, _ = read(reply())
    assert [nodes[a]["start_date"] for a in ("A1", "A2", "A3", "A4")] == ["2027-01-11", "2027-04-30", "2027-03-01", "2027-01-11"]
    _, _, nodes, _ = read(reply(edges=[["A4", "depends_on", "A3", {}]]))  # it is due before that: the clash stays visible
    assert nodes["A4"]["start_date"] == "2027-02-01"


def test_when_a_project_depends_on_another_all_its_work_waits():
    memo = MEMO.replace("A tracker", "The whole site depends on the leases, so watch those. A tracker")
    doc = reply()
    doc["nodes"] = [{**n, "description": "New site beta", "due_date": "2027-03-15"} if n["id"] == "A3" else {**n, "description": "New site for all", "due_date": "2027-07-01"} if n["id"] == "A4" else n for n in doc["nodes"]]
    doc["provenance"] = {**doc["provenance"], "A4": [5], "O1": [1, 7], "A5": [8, 9], "R2": [10]}
    r = ingest_text(memo, client=Says(doc))
    waits = {(e[0], e[2]) for e in r.document["edges"] if e[1] == "depends_on"}
    assert {("A3", "A1"), ("A4", "A1")} <= waits and ("A5", "A1") not in waits and ("A1", "A1") not in waits
    clash = [f for f in r.hpu().status().findings if f["rule"] == "A-SCHEDULE"]
    assert [f["subject"] for f in clash] == ["A3"]  # its beta is due before the leases are signed; the full site has time


def test_a_plan_belongs_to_the_goals_its_work_serves():
    _, _, _, edges = read(reply(edges=[["O2", "decomposed_into", "P1", {}], ["P1", "decomposed_into", "A1", {}], ["P1", "decomposed_into", "A2", {}]]))
    assert [a for a, k, b in edges if k == "decomposed_into" and b == "P1"] == ["O1"]


def test_goals_rank_alike_unless_the_memo_ranks_them():
    doc = reply()
    doc["nodes"] = [{**n, "priority": int(n["id"][1])} if n["node"] == "Objective" else n for n in doc["nodes"]]
    assert "priority" not in read(doc)[2]["O1"] and "priority" not in read(doc)[2]["O2"]
    ranked = ingest_text(MEMO.replace("It has $600,000.", "It has $600,000 and is our top priority."), client=Says(doc))
    assert {n["id"]: n.get("priority") for n in ranked.document["nodes"] if n["node"] == "Objective"} == {"O1": None, "O2": 2}


def test_who_asks_for_work_does_not_own_it():
    doc = reply()
    doc["nodes"] = [{**n, "owner": "Ines"} if n["id"] in ("A1", "A4") else n for n in doc["nodes"]]
    r = ingest_text(MEMO.replace("A tracker is ready", "Ines is asking for a tracker"), client=Says(doc))
    owner = {n["id"]: n.get("owner") for n in r.document["nodes"] if n["node"] == "Action"}
    assert owner["A1"] == "Ines" and owner["A4"] is None and "A4 has no owner: Ines asked for it" in r.report.inferred


def test_a_goal_has_the_measure_it_names():
    extra = {"nodes": [{"id": "M3", "node": "Metric", "name": "Site budget", "unit": "USD", "current_value": 600000}], "edges": [["O2", "measured_by", "M3", {}]], "provenance": {"M3": [6]}}
    _, _, _, edges = read(reply(**extra))
    assert [b for a, k, b in edges if a == "O2" and k == "measured_by"] == ["M2"]


MORE = MEMO.replace("Date:", "From: Ada Holt, Operations\nDate:") + """
We'll look at the figures together on the first Monday of each month. I'll send a short note every Friday. Omar will hire a fitter soon.

## What could go wrong

There's a lot riding on Ines. She signs the leases and trains the fitters.

We are not worried about parking. The old survey said demand was falling, but that is out of date.

Things that could sink us

## Closing

The biggest risk is the staff budget. Thanks, everyone.
"""


def test_risks_and_repeating_work_that_the_model_left_out_are_kept():
    nodes = [{"id": "P1", "node": "Plan", "name": "Growth"}, {"id": "P2", "node": "Plan", "name": "Leases", "owner": "Ines Roy"}, {"id": "P3", "node": "Plan", "name": "Staff"}]
    raw = reply(discards=[{"sentence": 13, "category": "low_value", "reason": "commentary"}, {"sentence": 14, "category": "low_value", "reason": "commentary"}, {"sentence": 15, "category": "low_value", "reason": "colour"}, {"sentence": 16, "category": "low_value", "reason": "old"}, {"sentence": 19, "category": "low_value", "reason": "thanks"}])
    raw["nodes"] = [n for n in raw["nodes"] if n["id"] != "P1"] + nodes
    r = ingest_text(MORE, client=Says(raw))
    new = {n["id"]: n for n in r.document["nodes"]}
    a, b = new["A6"], new["A7"]
    assert (a["description"], a["due_date"], a.get("owner")) == ("Look at the figures together on the first Monday of each month", "2027-02-01", None)
    assert (b["description"], b["due_date"], b["owner"]) == ("Send a short note every Friday", "2027-01-15", "Ada Holt")
    assert new["H1"]["statement"] == "There's a lot riding on Ines. She signs the leases and trains the fitters." and new["H2"]["statement"] == "The biggest risk is the staff budget."
    assert [e[:3] for e in r.document["edges"] if e[1] == "assumes"] == [["P2", "assumes", "H1"], ["P3", "assumes", "H2"]] and "H3" not in new
    assert [d.sentence for d in r.report.discards] == [15, 16, 19]  # what is now in the plan is no longer discarded
    assert 12 in {d.sentence for d in r.report.review} and any(x.startswith("H1 is a risk the memo names") for x in r.report.inferred)


def test_ordinary_sentences_are_not_taken_for_risks_or_repeating_work():
    calm = ["Revenue will grow in every month of the year.", "We will grow revenue by 3% each quarter.", "Customers will hear from us every week.", "We won't meet every Friday any more.", "We will not meet monthly.",
            "We were open every Friday last year.", "There is no risk in this for the team.", "The risk of rain was low that day.", "Risk management reports to Ines.", "I am not worried about the site.", "We will be there every Monday."]
    for text in calm:
        raw = reply(nodes=[{"id": "P2", "node": "Plan", "name": "Leases", "owner": "Ines Roy"}])
        r = ingest_text(MEMO + "\n" + text + "\n", client=Says(raw))
        assert not {"A6", "H1"} & {n["id"] for n in r.document["nodes"]}, text
    r = ingest_text(MEMO + "\nInes will call the landlord every Monday.\n", client=Says(reply(nodes=[{"id": "P2", "node": "Plan", "name": "Leases", "owner": "Ines Roy"}])))
    assert next(n for n in r.document["nodes"] if n["id"] == "A6").items() >= {"owner": "Ines Roy", "due_date": "2027-01-18", "description": "Call the landlord every Monday"}.items()


def test_a_sentence_the_model_used_is_not_added_again():
    raw = reply(nodes=[{"id": "A6", "node": "Action", "description": "Review", "start_date": "2027-01-11", "due_date": "2027-02-01"}], provenance={"A6": [10, 11], "P1": [11, 13, 14, 16, 17, 18]})
    r = ingest_text(MORE, client=Says(raw))
    assert not {"A7", "H1"} & {n["id"] for n in r.document["nodes"]}


def test_when_something_that_repeats_comes_round_next():
    on = lambda text, day="2027-01-08": str(next_time(text, dt.date.fromisoformat(day)))
    assert on("the first Monday meeting of each month") == "2027-02-01" and on("the first Monday of each month", "2027-01-03") == "2027-01-04"
    assert on("the last Friday of every month") == "2027-01-29" and on("the third Tuesday of each month", "2027-11-30") == "2027-12-21"
    assert on("the first Monday of the month", "2027-12-20") == "2028-01-03" and on("every Friday") == "2027-01-15" and on("weekly") == "2027-01-15"
    assert on("each month") == "2027-01-31" and on("monthly", "2027-01-31") == "2027-02-28" and on("monthly", "2027-12-31") == "2028-01-31"
    assert on("quarterly") == "2027-03-31" and on("every quarter", "2027-12-31") == "2028-03-31" and on("by the end of March") == "None"


def test_nobody_is_asked_what_the_plan_already_says():
    memo = MEMO.replace("The sites open by August 31, 2027.", "The sites open by August 31, 2027. Ines is running it.") + """
Bo will own this. The staff budget is $900,000, though Cleo asked for $950,000.

The new site starts early. Cleo is leading it.

The new site depends on the leases being signed.
"""
    lead = lambda who: reply(nodes=[{"id": "P2", "node": "Plan", "name": "Leases", "owner": who}])
    def left(raw):
        raw["nodes"] = [{**n, "owner": "Ines Roy"} if n["id"] == "A2" else n for n in raw["nodes"]]
        raw["provenance"] = {k: [n + (n > 3) for n in v] for k, v in raw["provenance"].items()}  # one sentence was put in after the third
        raw["edges"].append(["P2", "decomposed_into", "A1", {}])
        r = ingest_text(memo, client=Says(raw))
        return r, {d.sentence: d.reason for d in r.report.review}
    r, open_ = left(lead("Ines Roy"))
    assert 4 not in open_ and r.report.provenance["A2"] == [3, 4]
    assert 11 in open_ and 14 in open_  # nothing before it says who, or the plan does not
    assert open_[12] == "holds figures that are not in the plan: $950,000"
    assert 15 not in open_ and 15 in r.report.provenance["A3"]


def test_a_sentence_is_not_both_used_and_discarded():
    r, *_ = read(reply(discards=[{"sentence": 2, "category": "low_value", "reason": "already in A1"}]))
    assert not r.report.discards and 2 not in {d.sentence for d in r.report.review}


def test_what_follows_a_label_is_not_asked_about_when_the_labelled_work_says_it():
    memo = MEMO + "\nOslo. We open a second depot in Oslo in September.\n\nBergen. We open 3 depots in Bergen in October.\n"
    work = lambda i, s, b: {"id": i, "node": "Action", "description": s, "start_date": "2027-01-11", "due_date": b}
    raw = reply(nodes=[work("A6", "Open Oslo depot", "2027-09-30"), work("A7", "Open Bergen depots", "2027-10-31")], provenance={"A6": [10], "A7": [12]})
    r = ingest_text(memo, client=Says(raw))
    open_ = {d.sentence: d.reason for d in r.report.review}
    assert 11 not in open_ and r.report.provenance["A6"] == [10, 11]
    assert 13 in open_  # the plan does not say that there are three
