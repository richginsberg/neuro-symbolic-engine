"""Budgets inside larger ones: money is entered once and counts at every level."""
import pytest

from hpu import HPU
from hpu.ontology import OntologyError
from hpu.heuristics import _schema_text
from hpu.router import claims
from hpu.rules import consumers, headroom
from hpu.store import Change, Op, StoreError


@pytest.fixture
def nested(hpu):
    """R1 is 1.3M with a hard limit of 1.2M. Launch (300K) and Ads (400K) are inside it, and Social (100K) is inside Ads."""
    budget = lambda n, name, size: Op("add_node", n, "Resource", values={"name": name, "type": "budget", "capacity": size})
    inside = lambda a, b: Op("add_edge", a, "part_of", b)
    hpu.apply(Change("parts", [budget("R6", "Launch", 400_000), budget("R7", "Ads", 400_000), budget("R8", "Social", 100_000), inside("R6", "R1"), inside("R7", "R1"), inside("R8", "R7")]))
    return hpu


def move(hpu, a, r, amount, old="R1"):
    """Enter an action's money against a smaller budget instead."""
    hpu.apply(Change("move", [Op("remove_edge", a, "consumes", old), Op("add_edge", a, "consumes", r, {"amount": amount})]))


used = lambda hpu, r: sum(q for _, q in consumers(hpu.reader(), r))
hard = lambda hpu: {f"{n}:{f['level']}" for n, fs in hpu.store.derived.items() for f in fs if f["level"] in ("invalid", "violated", "uncovered")}


def test_spending_counts_toward_every_larger_budget(nested):
    before = used(nested, "R1")
    move(nested, "A9", "R6", 350_000)
    move(nested, "A14", "R8", 100_000)
    assert (used(nested, "R1"), used(nested, "R6"), used(nested, "R7"), used(nested, "R8")) == (before, 350_000, 100_000, 100_000)
    assert not hard(nested) and nested.verify()


def test_money_entered_at_both_levels_counts_once(nested):
    before = used(nested, "R1")
    nested.apply(Change("twice", [Op("add_edge", "A9", "consumes", "R6", {"amount": 350_000})]))
    assert used(nested, "R1") == before
    nested.apply(Change("more in the part", [Op("set_edge", "A9", "consumes", "R6", {"amount": 380_000})]))
    assert used(nested, "R1") == before + 30_000  # never less than what its parts add up to


def test_overspending_below_breaks_the_larger_budget_and_the_action(nested):
    move(nested, "A14", "R8", 90_000)
    r = nested.apply(Change("more", [Op("set_edge", "A9", "consumes", "R1", {"amount": 600_000})]))
    assert "C1:violated" in hard(nested) and "R8:violated" not in hard(nested) and nested.verify()
    move(nested, "A9", "R6", 600_000)
    assert {"R6:violated", "C1:violated", "A9:invalid"} <= hard(nested)


def test_a_repair_cuts_the_money_where_it_was_entered(nested):
    for a, r, n in (("A9", "R6", 400_000), ("A10", "R7", 390_000)):
        move(nested, a, r, n)
    nested.apply(Change("more", [Op("set_edge", "A13", "consumes", "R1", {"amount": 350_000})]))  # 1.24M in all, 40K past C1
    plans = nested.repair().plans
    assert {"cut A9 spend on R6 by 40,000", "cut A14 spend on R1 by 40,000"} <= {p.title for p in plans}
    nested.apply_proposal([p.title for p in plans].index("cut A9 spend on R6 by 40,000") + 1)
    assert used(nested, "R1") == 1_200_000 and not hard(nested) and nested.verify()


def test_a_stale_total_is_not_offered_as_a_cut_that_would_not_help(nested):
    nested.apply(Change("twice", [Op("add_edge", "A9", "consumes", "R6", {"amount": 350_000}), Op("set_edge", "A13", "consumes", "R1", {"amount": 500_000})]))
    assert not any("cut A9" in p.title for p in nested.repair().plans)  # lowering only one of the two entries changes nothing


def test_room_is_what_every_larger_budget_leaves(nested):
    move(nested, "A9", "R6", 350_000)
    r = nested.reader()
    assert headroom(r, "R6") == 50_000 and headroom(r, "R1") == headroom(r, "R7") == 150_000  # C1 allows 1.2M, and 1.05M is used
    nested.edit_objective("O3", target_value="4.4M", deadline="2027-08-31")
    for p in nested.repair().plans:
        k = [q.title for q in nested.proposals].index(p.title) + 1
        report = nested.apply_proposal(k)
        assert used(nested, "R1") <= 1_200_000 and used(nested, "R6") <= 400_000
        nested.rollback(report.change_id)
        nested.repair()


def test_a_removed_part_or_link_no_longer_counts(nested):
    move(nested, "A9", "R6", 350_000)
    before = used(nested, "R1")
    r = nested.apply(Change("apart", [Op("remove_edge", "R6", "part_of", "R1")]))
    assert used(nested, "R1") == before - 350_000 and nested.verify()
    nested.rollback(r.change_id)
    assert used(nested, "R1") == before and nested.verify()
    assert HPU.from_document(nested.store.to_document()).store.derived == nested.store.derived


@pytest.mark.parametrize("ops", [
    [Op("add_edge", "R1", "part_of", "R8")], [Op("add_edge", "R6", "part_of", "R7")], [Op("add_edge", "R2", "part_of", "R1")], [Op("add_edge", "R6", "part_of", "R6")]],
    ids=["loop", "two larger budgets", "people", "itself"])
def test_links_that_make_no_sense_are_refused(nested, ops):
    with pytest.raises((StoreError, OntologyError)):
        nested.apply(Change("bad", ops))


def test_models_neither_hear_of_it_nor_may_change_it(nested):
    assert "part_of" not in _schema_text()
    assert claims(nested, [Op("remove_edge", "R6", "part_of", "R1")])[0]
