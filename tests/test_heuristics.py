"""Heuristics are data: loading, patching, sandboxing, and the graded layer."""
import json
import random

import pytest

from conftest import by_rule
from hpu import HPU, HeuristicError, StoreError
from hpu.rules import RULES, combine, compile_rule, data_file, ramp, saturate
from hpu.scale import dense
from test_equivalence import attempt, random_edit

NEW = {"id": "A-LONG", "kind": "evaluate", "target_type": "Action",
       "when": [{"let": {"n": "days_between(get(self, 'start_date'), get(self, 'due_date'))"}}, "n > 170"],
       "then": {"level": "warning", "message": "runs for {n} days"}}


def variant(**changes):
    return {**NEW, **changes}


def plain(**changes):
    return variant(then={"level": "warning", "message": "x"}, **changes)


# ---- hot-loading ----
def test_new_heuristic_from_a_file_changes_behaviour(hpu, tmp_path):
    (tmp_path / "h.json").write_text(json.dumps([NEW]))
    r = hpu.load_heuristics(tmp_path / "h.json")
    assert {f["subject"] for f in r.warnings} == {"A16"} and "A16:warning" in r.new
    assert by_rule(hpu.edit("A17", start_date="2027-05-01"), "A17", "A-LONG")  # and it is incremental
    assert hpu.verify() and "A-LONG" not in RULES  # other plans keep the default set


def test_disabling_and_enabling(hpu):
    hpu.edit("A12", due_date="2027-06-10")
    assert by_rule(hpu.status(), "A13", "A-SCHEDULE")
    assert not hpu.load_heuristics({"id": "A-SCHEDULE", "enabled": False}).findings
    assert by_rule(hpu.load_heuristics({"id": "A-SCHEDULE", "enabled": True}), "A13", "A-SCHEDULE")


def test_salience_reorders_repairs(hpu):
    hpu.edit_objective("O3", deadline="2027-08-31")
    assert hpu.propose()[0].heuristic == "R-COMPRESS"
    hpu.load_heuristics({"id": "R-MOVE-DEADLINE", "salience": 100})
    assert hpu.propose()[0].heuristic == "R-MOVE-DEADLINE"


def test_salience_picks_the_explaining_cause(hpu):
    """A9 is broken twice; its dependant A11 cites whichever cause has the higher salience."""
    hpu.edit("H2", holds=False)
    hpu.remove_action("A1")
    cause = lambda: next(f for f in hpu.store.derived["A11"] if f["level"] == "invalid")["trace"][1][0]
    assert cause() == "A-PRECONDITION"
    hpu.load_heuristics({"id": "A-UPSTREAM", "salience": 95})
    assert cause() == "A-UPSTREAM"


def test_condition_can_use_the_constraint_language(hpu):
    r = hpu.load_heuristics(variant(id="R-TIGHT", target_type="Resource", when=[{"expr": "usage({self}) <= 1200000", "is": True},
                                                                               "get(self, 'type') == 'budget'"],
                                    then={"level": "warning", "message": "fits"}))
    assert {f["subject"] for f in r.warnings} == {"R1"}


def test_negated_pattern(hpu):
    r = hpu.load_heuristics(variant(when=[{"none": [{"edge": "self -consumes-> ?r"}]}], then={"level": "warning", "message": "uses nothing"}))
    assert {f["subject"] for f in r.warnings} == {"A2", "A6", "A8"}


@pytest.mark.parametrize("record,match", [
    (variant(kind="guess"), "kind must be"), (variant(target_type="Widget"), "target_type"),
    (variant(certainty=2), "certainty"), (variant(salience="high"), "salience"), (variant(colour="red"), "unknown field"),
    (variant(then={"level": "awful", "message": "x"}), "level must be"), (variant(then={"level": "stale"}), "needs"),
    (variant(when=["nope > 1"]), "unknown name"), (variant(when=["nope(self)"]), "unknown function"),
    (variant(when=[{"edge": "self -likes-> ?b"}]), "bad edge pattern"), (variant(when=[{"edge": "?a -supports-> ?b"}]), "bound end"),
    (variant(when=[{"expr": "usage(R1) ="}]), "cannot parse"), (variant(when=["get(self,"]), "cannot parse"),
    ({"id": "TYPO", "enabled": False}, "kind must be"), ("text", "needs an id"),
    (plain(when=["len(get(self, 'start_date')) > 'x'"]), "TypeError"),
    (plain(when=["state(first(out(self, 'supports'))) == 'ok'"]), "may not read"),
    (plain(when=["findings(self)"]), "own node"), (plain(when=["fact(self, 'doubt', 0) > 0"]), "own node")])
def test_bad_heuristics_are_refused_and_the_old_set_stays(hpu, record, match):
    before, history = json.dumps(hpu.store.derived), len(hpu.history())
    with pytest.raises(HeuristicError, match=match):
        hpu.load_heuristics([record])
    assert json.dumps(hpu.store.derived) == before and len(hpu.history()) == history and hpu.verify()
    assert hpu.edit_objective("O3", target_value="2x").uncovered


@pytest.mark.parametrize("text", [
    "__import__('os')", "self.__class__.__mro__", "().__class__", "get.__globals__", "lambda: 1", "open('/etc/passwd')",
    "[x := 1]", "'a'.join(['b'])", "self[0:1]", "2 ** 9", "{1: 2}", "f'{self}'", "get(self, name='x')"])
def test_expressions_are_sandboxed(hpu, text):
    with pytest.raises(HeuristicError):
        hpu.load_heuristics(variant(when=[text]))


def test_text_cannot_be_multiplied(hpu):
    with pytest.raises(HeuristicError, match="ValueError"):
        hpu.load_heuristics(plain(when=["'a' * 1000000000 != ''"]))


def test_heuristics_are_saved_with_the_plan(hpu, tmp_path):
    hpu.load_heuristics({"heuristics": [NEW], "utility": {"edit": 7}})
    hpu.save(tmp_path / "p.db")
    again = HPU.load(tmp_path / "p.db")
    assert again.store.derived == hpu.store.derived and again.utility["edit"] == 7 and again.save() == []
    assert not again.reset_heuristics().findings
    with pytest.raises(StoreError, match="changed the heuristics"):
        again.rollback("CH0001")


@pytest.mark.parametrize("weights", [{"edit": -1}, {"speed": 1}, {"unresolved": {"awful": 1}}, {"edit": "x"}])
def test_bad_utility_weights(hpu, weights):
    with pytest.raises(HeuristicError, match="utility"):
        hpu.load_heuristics({"utility": weights})


def test_shipped_files_compile():
    for name in ("heuristics.json", "house_rules.json"):
        for rec in json.loads(data_file(name).read_text())["heuristics"]:
            assert compile_rule({**(RULES[rec["id"]].spec if rec["id"] in RULES else {}), **rec}).text.startswith(rec["id"])


# ---- grades ----
def test_certainty_factors():
    assert combine([0.6, 0.5]) == pytest.approx(0.6 + 0.5 - 0.3)
    assert combine([-0.6, -0.5]) == pytest.approx(-0.8)
    assert combine([0.6, -0.4]) == pytest.approx(0.2 / 0.6, abs=1e-6)
    assert combine([]) == 0 and combine([1, -1]) == 0 and combine([1, 0.3]) == 1
    signals = [0.7, -0.3, 0.2, -0.6, 0.4]
    rng = random.Random(0)
    assert len({combine(rng.sample(signals, 5)) for _ in range(30)}) == 1


def test_degree_curves():
    assert saturate(0.15) < 0.15 < saturate(1.0) == 0.5 < saturate(2.0) < 1
    assert [ramp(x, -0.05, 0.25) for x in (-0.1, -0.05, 0.1, 0.25, 9)] == [0, 0, 0.5, 1, 1]


def spend(hpu, amount):
    from hpu import Change, Op
    return hpu.apply(Change("spend", [Op("set_edge", "A10", "consumes", "R1", {"amount": amount})]))


def test_overrun_size_shows_in_the_degree(hpu):
    degrees = [by_rule(spend(hpu, x), "C1", "C-VIOLATED")[0]["degree"] for x in (500_000, 900_000, 3_000_000)]
    assert degrees == sorted(set(degrees)) and degrees[0] < 0.05 and degrees[2] > 0.6


def test_soft_limit_strains_before_it_breaks(hpu):
    strain = lambda: hpu.engine.facts.get("C3", {}).get("strain", {}).get("value", 0)
    seen = []
    for amount in (200_000, 340_000, 360_000, 440_000):  # the limit is reached at 350,000
        r = spend(hpu, amount)
        seen.append((strain(), bool(r.violations)))
    assert seen[0] == (0, False) and 0 < seen[1][0] < seen[2][0] < seen[3][0] < 1
    assert [broken for _, broken in seen] == [False, False, True, True]
    assert seen[2][0] - seen[1][0] < 0.1  # no jump at the limit


def test_confidence_fades_along_the_chain(hpu):
    r = hpu.remove_action("A1")
    conf = [by_rule(r, a, "A-UPSTREAM")[0]["confidence"] for a in ("A2", "A3", "A9", "A11")]
    assert conf == pytest.approx([0.95 ** k for k in (1, 2, 3, 4)], abs=1e-5)


def test_supporting_and_weakening_evidence(hpu):
    hpu.edit("A19", preconditions=["holds(H1)"])
    r = hpu.edit("H1", holds=False)
    fact = hpu.engine.facts["A19"]["doubt"]
    assert by_rule(r, "A19", "A-PRECONDITION")
    assert {n["rule"] for n in fact["from"]} == {"A-DOUBT-BROKEN", "A-DOUBT-SLACK"}
    assert 0.9 < fact["value"] < 0.95  # slack pulls it below the 0.95 of the broken precondition alone


def test_objectives_are_ranked_by_exposure(hpu):
    hpu.edit_objective("O6", target_value=8)
    r = hpu.edit_objective("O3", target_value="2x")
    assert [x["id"] for x in r.risks][0] == "O3"
    risk = {x["id"]: x for x in r.risks}
    assert risk["O3"]["risk"] > risk["O6"]["risk"] > risk["O1"]["risk"] and risk["O3"]["coverage"] < 0.6
    assert r.risks == sorted(r.risks, key=lambda x: -x["exposure"])


def test_late_work_counts_in_part(hpu):
    """A week late is worth most of its contribution; two months late is worth none."""
    cover = lambda d: next(x["coverage"] for x in hpu.edit("A11", due_date=d).risks + [{"id": "O3", "coverage": 9}] if x["id"] == "O3")
    assert 1.05 < cover("2027-10-07") and cover("2027-12-20") < 1


def test_graded_facts_match_full_recompute_on_a_dense_plan(doc):
    plan, extra = dense(doc, 3), [NEW]
    fast, slow = (HPU.from_document(plan, mode=m, heuristics=extra) for m in ("incremental", "full"))
    rng, applied = random.Random(7), 0
    for _ in range(40):
        edit = random_edit(rng, fast)
        a, b = attempt(edit, fast), attempt(edit, slow)
        assert a == b and fast.engine.facts == slow.engine.facts
        applied += isinstance(a, dict)
    assert applied > 20 and fast.verify()


def test_dense_plan_is_healthy_and_less_local(doc):
    from hpu.scale import replicate
    counts = {}
    for build in (replicate, dense):
        h = HPU.from_document(build(doc, 6))
        assert not h.status().findings
        counts[build.__name__] = h.edit("A1.0", due_date="2027-04-30").locality["nodes_evaluated"]
    assert counts["dense"] > 1.5 * counts["replicate"]
