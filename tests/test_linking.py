import json

import pytest

from hpu import HPU, Change, CompileError, LinkError, Op
from hpu.heuristics import _schema_text
from hpu.ingest import Sentence, _mark_estimates
from hpu.linking import complete
from hpu.rules import data_file


def doc():
    action = lambda i: {"id": i, "node": "Action", "description": f"Work {i}", "start_date": "2027-01-08", "due_date": "2027-03-31"}
    goal = lambda i: {"id": i, "node": "Objective", "statement": f"Goal {i}", "target_value": 10, "deadline": "2027-12-31"}
    return {"meta": {"as_of": "2027-01-08"}, "nodes": [goal("O1"), goal("O2"), {"id": "P1", "node": "Plan", "name": "Portal"}, {"id": "P2", "node": "Plan", "name": "System"},
            *map(action, ("A1", "A2", "A3", "A4")), {"id": "M1", "node": "Metric", "name": "m", "unit": "x", "current_value": 1}],
            "edges": [["O1", "decomposed_into", "P1", {}], ["O1", "measured_by", "M1", {}], ["P1", "decomposed_into", "A1", {}], ["P1", "decomposed_into", "A2", {}], ["P2", "decomposed_into", "A3", {}],
                      ["A1", "supports", "O1", {}], ["A1", "depends_on", "A3", {}]]}


@pytest.fixture
def hpu():
    return HPU.from_document(doc())


class Says:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def complete(self, system, user):
        self.asked.append(user)
        r = self.replies.pop(0)
        return r if isinstance(r, str) else json.dumps(r)


def test_the_plan_itself_points_to_goals(hpu):
    assert hpu.loose_work() == {"A2": {"goal": "O1", "why": "its plan P1 is part of O1"}, "A3": {"goal": "O1", "why": "A1 waits for it and serves O1"}, "A4": None}
    assert HPU.load(data_file("seed_plan.json")).loose_work() == {}


def test_connecting_work_gives_it_a_goal_and_a_plan_but_no_coverage(hpu):
    r = hpu.connect({"A2": "O1", "A3": "O1", "A4": "O2"})
    assert hpu.loose_work() == {} and hpu.verify() and r.summary == "connect work to goals: A2 to O1, A3 to O1, A4 to O2"
    s = hpu.store
    assert [p for p, _ in s.out("O1", "decomposed_into")] == ["P1", "P2"]
    assert [(p, [a for a, _ in s.out(p, "decomposed_into")]) for p, _ in s.out("O2", "decomposed_into")] == [("P3", ["A4"])]
    assert s.edge("A4", "supports", "O2").get("contribution") is None
    assert [f["message"] for f in hpu.status().uncovered if f["subject"] == "O1"] == ["valid actions add 0 of the 9 x still needed on m by 2027-12-31; not counted: A1"]  # A1 starts before A3 is done
    assert not hpu.status().orphans
    hpu.rollback(r.change_id)
    assert set(hpu.loose_work()) == {"A2", "A3", "A4"}


@pytest.mark.parametrize("links", [{}, {"A1": "O1"}, {"A2": "O9"}, {"A9": "O1"}, {"A2": "P1"}])
def test_only_loose_work_and_real_goals(hpu, links):
    with pytest.raises(CompileError):
        hpu.connect(links)
    assert hpu.head == 0


def test_a_model_may_leave_work_out_and_is_asked_again_for_what_is_wrong(hpu):
    first = {"links": [{"action": "A2", "goal": "O2", "why": "the  memo says so"}, {"action": "A3", "goal": "P1", "why": "?"}, {"action": "A1", "goal": "O2", "why": "not asked"}]}
    says = Says(first, {"links": [{"action": "A3", "goal": "O1", "why": "needed first"}, {"action": "A4", "goal": None, "why": "reporting"}]})
    assert hpu.suggest_links(says) == {"A2": {"goal": "O2", "why": "the memo says so"}, "A3": {"goal": "O1", "why": "needed first"}, "A4": {"goal": None, "why": "reporting"}}
    assert "no usable answer for A3, A4" in says.asked[1] and hpu.head == 0
    assert set(hpu.suggest_links(Says(first, "sorry"))) == {"A2"}
    with pytest.raises(LinkError):
        hpu.suggest_links(Says("no", "no"))


def test_links_a_plan_implies_are_completed():
    d = doc()
    d["edges"] += [["A3", "supports", "O2", {}], ["A4", "supports", "O2", {}]]
    assert complete(d) == ["P3 groups the work that supports O2", "P2 is part of O2, which its work supports"]
    s = HPU.from_document(d).store
    assert [p for p, _ in s.out("O2", "decomposed_into")] == ["P2", "P3"] and [a for a, _ in s.out("P3", "decomposed_into")] == ["A4"]
    assert complete(d) == []


def test_later_work_joins_the_group_made_before(hpu):
    hpu.apply(Change("x", [Op("add_node", "A5", "Action", values={"description": "More", "start_date": "2027-01-08", "due_date": "2027-03-31"})]))
    hpu.connect({"A4": "O2"})
    hpu.connect({"A5": "O2"})
    assert [(p, [a for a, _ in hpu.store.out(p, "decomposed_into")]) for p, _ in hpu.store.out("O2", "decomposed_into")] == [("P3", ["A4", "A5"])]


def test_estimates_can_cover_a_goal_and_stay_marked(hpu):
    hpu.apply(Change("x", [Op("set", "A1", values={"start_date": "2027-04-01", "due_date": "2027-05-31"})]))
    hpu.connect({"A2": "O1"}, ["A3"])  # A1 waits for A3, so it only counts once A3 is settled
    assert hpu.coverage("O1") | {"work": 0} == {"metric": "m", "unit": "x", "needed": 9, "planned": 0, "firm": 0, "work": 0}
    r = hpu.estimate("O1", {"A1": 5, "A2": 4.5})
    c = hpu.coverage("O1")
    assert r.summary == "estimate what work adds to O1: A1 5, A2 4.5" and (c["planned"], c["firm"]) == (9.5, 0) and all(w["estimated"] and w["counts"] for w in c["work"])
    assert not [f for f in hpu.status().uncovered if f["subject"] == "O1"]
    hpu.estimate("O1", {"A1": None, "A2": 4.5})
    assert hpu.store.edge("A1", "supports", "O1") == {} and hpu.coverage("O1")["planned"] == 4.5 and hpu.verify()
    hpu.apply(Change("x", [Op("set", "A2", values={"due_date": "2028-01-31"})]))
    assert [(w["id"], w["counts"]) for w in hpu.coverage("O1")["work"]] == [("A1", True), ("A2", False)] and hpu.coverage("O1")["planned"] == 0


@pytest.mark.parametrize("goal, figures", [("O1", {}), ("O1", {"A2": 3}), ("O2", {"A1": 3}), ("P1", {"A1": 3}), ("O1", {"A1": None}), ("O1", {"A1": -1})])
def test_estimates_that_make_no_sense(hpu, goal, figures):
    with pytest.raises(ValueError):
        hpu.estimate(goal, figures)
    assert hpu.head == 0


def test_work_that_needs_no_goal(hpu):
    r = hpu.connect({"A2": "O1"}, ["A3", "A4"])
    assert r.summary == "connect work to goals: A2 to O1; no goal needed for A3, A4" and hpu.loose_work() == {} and hpu.verify()
    assert not hpu.status().orphans  # nor does P2, whose only work is A3, need one
    hpu.rollback(r.change_id)
    assert set(hpu.loose_work()) == {"A2", "A3", "A4"}
    for links, alone in (({}, []), ({"A2": "O1"}, ["A2"]), ({}, ["A1"])):
        with pytest.raises(CompileError):
            hpu.connect(links, alone)


def test_a_figure_the_memo_does_not_state_is_marked():
    d = {"edges": [["A1", "supports", "O1", {"contribution": 3}], ["A2", "supports", "O1", {"contribution": 25, "estimated": False}], ["A3", "supports", "O1", {}]]}
    _mark_estimates(d, {"A1": [1], "A2": [2]}, [Sentence(1, "", 1, "Open three clinics by June."), Sentence(2, "", 1, "Raise it from 35% to 60%.")], 2027)
    assert [e[3] for e in d["edges"]] == [{"contribution": 3}, {"contribution": 25, "estimated": True}, {}]


def test_models_are_not_told_of_marks_only_people_make():
    assert "standalone" not in _schema_text() and "candidate" not in _schema_text() and "estimated" not in _schema_text()
