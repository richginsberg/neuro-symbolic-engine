import json

import pytest

from hpu import HPU, CompileError, LinkError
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
