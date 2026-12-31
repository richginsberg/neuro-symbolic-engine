"""The second domain, ML audit: a release judged, repaired, saved and replayed by the same engine that judges business plans. The release is made up."""
import copy
import json
import random
import re
from pathlib import Path

import pytest

from hpu import HPU, Change, HeuristicError, OntologyError, Op, StoreError
from hpu.metalearn.backtest import _edit
from hpu.packs.ml_audit.pack import PACK
from hpu.packs.registry import context
from ml_audit_doc import DOC
from toy_pack import DOC as JARS
from toy_pack import PACK as TOY

RARE = {"id": "W-RARE", "kind": "evaluate", "target_type": "Evaluation", "salience": 80, "supersedes": ["MA-FEW"], "suppress": True, "requires_facts": ["rare_cases"],
        "then": {"level": "warning", "message": "there are no more examples to be had"}}


def audit(*ops, **options):
    hpu = HPU.from_document(copy.deepcopy(DOC), packs=[PACK], **options)
    if ops:
        hpu.apply(Change("x", list(ops)))
    return hpu


def put(name, **values):
    return Op("set", name, None, None, values)


def said(hpu):
    return {(n, f["rule"]) for n, fs in hpu.store.derived.items() for f in fs}


def judged(hpu):
    return json.dumps([hpu.store.derived, hpu.engine.facts, hpu.engine.suppressed], sort_keys=True)


def test_it_is_announced_and_shipped():
    text = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    module, name = re.search(r'ml-audit = "([\w.]+):(\w+)"', text).groups()
    assert getattr(__import__(module, fromlist=[name]), name) is PACK
    assert '"hpu.packs.ml_audit"]' in text and '"hpu.packs.ml_audit" = ["*.json"]' in text


def test_nothing_is_wrong_with_the_example():
    assert said(audit()) == set() and "every claim is tested" in audit().status().to_text()


@pytest.mark.parametrize("ops,rules", [
    ([put("M1", trained_on_date="2027-02-20")], {("E1", "MA-OUTDATED"), ("E2", "MA-OUTDATED"), ("M1", "MA-UNPROVEN"), ("REL1", "MA-NOT-READY")}),
    ([Op("add_edge", "E1", "scored_on", "DS2", {})], {("E1", "MA-SEEN"), ("M1", "MA-UNPROVEN"), ("REL1", "MA-NOT-READY")}),       # seen by way of a dataset made from it
    ([put("DS2", allows="nothing")], {("DS2", "MA-FORBIDDEN"), ("DS5", "MA-SOURCE"), ("M1", "MA-TAINTED"), ("REL1", "MA-NOT-READY")}),
    ([put("DS2", allows="research only")], {("REL1", "MA-TERMS")}),
    ([put("DS1", cleared_until="2027-02-28")], {("DS1", "MA-LAPSED"), ("M1", "MA-TAINTED"), ("REL1", "MA-NOT-READY")}),
    ([put("DS1", cleared_until=None)], {("DS1", "MA-LAPSED"), ("M1", "MA-TAINTED"), ("REL1", "MA-NOT-READY")}),
    ([put("E2", score=0.94)], {("E2", "MA-BELOW"), ("M1", "MA-UNPROVEN"), ("REL1", "MA-NOT-READY")}),
    ([put("E2", examples=50)], {("E2", "MA-FEW"), ("M1", "MA-UNPROVEN"), ("REL1", "MA-NOT-READY")}),
    ([Op("retire", "E2")], {("M1", "MA-UNTESTED"), ("REL1", "MA-NOT-READY")}),
    ([put("REL1", goes_out="2027-03-01")], {("REL1", "MA-UNAPPROVED")}),
    ([put("REL1", goes_out="2027-03-01", approved_by="Board")], set())])
def test_what_it_finds(ops, rules):
    hpu = audit(*ops)
    assert said(hpu) == rules and hpu.verify()


def test_doubt_travels_up_to_the_release():
    hpu = audit(put("E2", score=0.955))
    facts = hpu.engine.facts
    assert said(hpu) == set() and 0 < facts["E2"]["doubt"]["value"] == facts["M1"]["doubt"]["value"] == facts["REL1"]["risk"]["value"] < 1
    assert hpu.store.ctx.risks(hpu.store, facts) == [{"id": "REL1", "risk": facts["REL1"]["risk"]["value"], "because": ["M1 may not hold up"]}]
    hpu.apply(Change("y", [put("E2", examples=50)]))
    assert "Releases most at risk" in hpu.status().to_text()


@pytest.mark.parametrize("ops,title,gives_up", [
    ([put("E2", run_on="2027-01-01")], "Run E2 again", False), ([Op("add_edge", "E1", "scored_on", "DS2", {})], "Score E1 on DS3 instead", False),
    ([put("DS2", allows="nothing")], "Train M1 without DS5", True), ([put("DS2", allows="research only")], "Release REL1 for research only", True)])
def test_repairs_and_what_they_give_up(ops, title, gives_up):
    hpu = audit(*ops)
    plan = hpu.repair().plans[0]
    assert plan.title == title and plan.concedes is gives_up
    hpu.apply_proposal(1)
    assert not {n for n, _ in said(hpu)} & {"M1", "REL1", "E1", "E2"} and hpu.verify()


def test_what_cannot_be_said_is_refused():
    hpu = audit()
    with pytest.raises((OntologyError, ValueError), match="only personal data"):
        hpu.apply(Change("x", [put("DS2", cleared_until="2028-01-01")]))
    with pytest.raises((OntologyError, ValueError), match="not allowed"):
        hpu.apply(Change("x", [Op("add_edge", "E1", "ships", "M1", {})]))
    with pytest.raises(HeuristicError, match="core"):
        hpu.load_heuristics([{"id": "MA-SEEN", "enabled": False}])
    with pytest.raises(HeuristicError, match="core"):
        hpu.load_heuristics([{**RARE, "supersedes": ["MA-SEEN"], "salience": 95}])


def test_an_exception_saved_locked_and_replayed(tmp_path):
    """The whole life of a release: too few examples, but there are no more; then the reason goes away."""
    hpu = audit(put("E2", examples=50), Op("remove_edge", "E2", "scored_on", "DS3"), Op("add_edge", "E2", "scored_on", "DS4", {}))
    plain = hpu.pack_hash
    assert ("E2", "MA-FEW") in said(hpu) and ("REL1", "MA-NOT-READY") in said(hpu)
    hpu.load_heuristics([RARE])
    assert said(hpu) == set() and hpu.engine.suppressed["E2"][0]["by"] == "W-RARE" and "DS4 holds cases so rare" in json.dumps(hpu.engine.suppressed)
    assert hpu.pack_hash != plain and hpu.verify()
    hpu.save(tmp_path / "a.db")
    was = judged(hpu)
    for strict in (False, True):
        again = HPU.load(tmp_path / "a.db", packs=[PACK], strict_replay=strict)
        assert again.pack_hash == hpu.pack_hash and judged(again) == was
    again.apply(Change("y", [put("DS4", rare=False)]))
    assert ("E2", "MA-FEW") in said(again) and ("REL1", "MA-NOT-READY") in said(again) and again.verify()
    again.rollback(again.history()[-1]["id"])
    assert judged(again) == was
    again.reset_heuristics()
    assert again.pack_hash == plain == context([PACK]).stack.pack_hash
    with pytest.raises(StoreError):
        HPU.load(tmp_path / "a.db", packs=["strategy-plans"])


def test_step_by_step_equals_from_scratch():
    rng = random.Random(7)
    for turn in range(6):
        hpu = audit()
        for _ in range(25):
            store = hpu.store
            keys = [("f", n, f) for n in store.ids() for f in (*store.node(n)["fields"], "retired")] + [("o", n, e) for n in store.ids() for e in store.ctx.edge_types] + [("m", "as_of")]
            edit = _edit(store, rng.choice(keys))
            if edit is None:
                continue
            try:
                hpu.apply(Change("x", [Op(*edit[:4], dict(edit[4]))]))
            except (ValueError, TypeError):
                continue
            assert hpu.verify()


def test_three_domains_side_by_side_do_not_touch_each_other(doc):
    """Taking turns gives each plan exactly what it gives alone."""
    make = [lambda: audit(), lambda: HPU.from_document(copy.deepcopy(doc)), lambda: HPU.from_document(copy.deepcopy(JARS), packs=[TOY])]
    learn = [[RARE], [{"id": "R-COMPRESS", "enabled": False}], [{"id": "T-HUNGRY", "params": {"days": 1}}]]
    edits = [[put("E2", examples=50)], [Op("set_meta", "as_of", None, None, {"value": "2028-01-01"})], [put("J1", litres=9)]]

    def life(hpu, k):
        yield judged(hpu), hpu.pack_hash
        hpu.apply(Change("x", edits[k]))
        yield judged(hpu), hpu.pack_hash
        hpu.load_heuristics(learn[k])
        yield judged(hpu), hpu.pack_hash, [p.title for p in hpu.repair().plans]
    alone = [list(life(m(), k)) for k, m in enumerate(make)]
    lives = [life(m(), k) for k, m in enumerate(make)]
    together = [[], [], []]
    for _ in range(3):
        for k in (2, 0, 1):
            together[k].append(next(lives[k]))
    assert together == alone and len({a[0][1] for a in alone}) == 3
    assert "W-RARE" not in context([PACK]).stack.rules and context([PACK]).stack.pack_hash == alone[0][0][1]


def test_it_can_share_a_plan_with_another_domain():
    both = {"meta": {"as_of": "2027-03-10"}, "nodes": DOC["nodes"] + JARS["nodes"], "edges": DOC["edges"] + JARS["edges"]}
    hpu = HPU.from_document(both, packs=[PACK.__class__(**{**PACK.__dict__}), TOY])
    assert {n for n, _ in said(hpu)} == {n for n, _ in said(HPU.from_document(copy.deepcopy(JARS), packs=[TOY]))} and hpu.verify()
