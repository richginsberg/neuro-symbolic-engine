"""Work that nobody has decided to do yet: it is in the plan's records, and nothing counts it."""
import pytest

from hpu import HPU, Change, Op
from hpu.ontology import OntologyError
from hpu.rules import consumers


@pytest.fixture
def plan(doc):
    return HPU.from_document(doc)


def add(h, a="A90", cost=9e9, **fields):
    h.apply(Change("candidate", [Op("add_node", a, "Action", values={"description": "Buy a rival", "candidate": True, **fields}),
                                 Op("add_edge", "P1", "decomposed_into", a), Op("add_edge", a, "consumes", "R1", {"amount": cost}),
                                 Op("add_edge", a, "supports", "O1", {"contribution": 9e9})]))
    return a


def test_nothing_counts_a_candidate(plan):
    before, found = plan.coverage("O1"), plan.status().semantic()
    a = add(plan)  # it has no dates either
    assert plan.coverage("O1") == before and plan.status().semantic() == found
    assert a not in dict(consumers(plan.reader(), "R1")) and a not in plan.loose_work() and plan.verify()


def test_it_counts_once_it_is_in_the_plan(plan):
    a = add(plan, start_date="2027-02-01", due_date="2027-03-01")
    plan.edit(a, candidate=False)
    assert dict(consumers(plan.reader(), "R1"))[a] == 9e9 and any(f["subject"] == "R1" for f in plan.status().findings)
    plan.edit(a, candidate=True)
    assert a not in dict(consumers(plan.reader(), "R1")) and plan.verify()


def test_only_candidates_may_lack_dates(plan):
    a = add(plan, start_date="2027-02-01")
    with pytest.raises(OntologyError, match="due_date"):
        plan.edit(a, candidate=False)
    with pytest.raises(OntologyError, match="after due_date"):
        plan.edit(a, due_date="2027-01-01")


def test_work_that_waits_for_a_candidate_is_told(plan):
    a = add(plan, cost=0)
    plan.link_dependency("A1", a)
    (f,) = [f for f in plan.status().findings if f["subject"] == "A1" and f["rule"] == "A-UPSTREAM"]
    assert f["level"] == "invalid" and "which is only a candidate" in f["message"] and plan.verify()


def test_a_rule_about_a_candidate_does_not_apply(plan):
    a = add(plan)
    plan.apply(Change("rule", [Op("add_node", "C90", "Constraint", values={"expression": f"finish({a}) <= 2027-01-01"})]))
    assert not [f for f in plan.status().findings if f["subject"] == "C90"]


def test_a_plan_of_candidates_only_is_no_problem(plan):
    plan.apply(Change("later", [Op("add_node", "P90", "Plan", values={"name": "Later"}), Op("add_edge", "O1", "decomposed_into", "P90"),
                                Op("add_node", "A91", "Action", values={"description": "Maybe", "candidate": True}), Op("add_edge", "P90", "decomposed_into", "A91")]))
    assert not [f for f in plan.status().findings if f["subject"] == "P90"]


def test_it_survives_saving(plan):
    a = add(plan)
    again = HPU.from_document(plan.store.to_document())
    assert again.store.node(a)["fields"]["candidate"] and again.store.node(a)["fields"]["due_date"] is None and again.verify()
