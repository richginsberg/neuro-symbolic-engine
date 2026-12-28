"""Domain packs: found by name, checked, and kept apart. The toy domain is in toy_pack.py."""
import copy
import json
import random
import threading
from dataclasses import dataclass, replace

import pytest

from hpu import HPU, Change, CompileError, HeuristicError, OntologyError, Op, StoreError
from hpu.packs import registry
from hpu.packs.protocol import DomainPack, build
from hpu.schema import field_of
from toy_pack import DOC, PACK, WHALE

PLANS = registry.find("strategy-plans")


def toy(mode="incremental", **options):
    return HPU.from_document(copy.deepcopy(DOC), mode=mode, packs=[PACK], **options)


def levels(hpu):
    return {n: [f["rule"] for f in fs] for n, fs in hpu.store.derived.items()}


# ---- finding packs ----
def test_the_built_in_pack_is_the_default_and_has_an_entry_point(doc):
    import re
    from pathlib import Path
    text = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    module, name = re.search(r'strategy-plans = "([\w.]+):(\w+)"', text).groups()
    assert getattr(__import__(module, fromlist=[name]), name) is PLANS
    assert "strategy-plans" in registry.available() and HPU().store.ctx is registry.default_context() is registry.context("strategy-plans")
    assert HPU.from_document(doc).store.derived == HPU.from_document(doc, packs=["strategy-plans"]).store.derived


class Offer:
    def __init__(self, name, value, thing):
        self.name, self.value, self.thing = name, value, thing

    def load(self):
        return self.thing


@pytest.fixture
def installed(monkeypatch):
    offers = []
    monkeypatch.setattr(registry, "entry_points", lambda group: offers if group == "hpu.domain_packs" else [])
    registry.find.cache_clear()
    yield offers
    registry.find.cache_clear()


def test_installed_packs_are_found_by_name(installed):
    installed += [Offer("toy-jars", "toy_pack:PACK", PACK), Offer("toy-jars", "toy_pack:PACK", PACK), Offer("wrong", "x:Y", PACK), Offer("strategy-plans", "evil:PACK", PACK)]
    assert registry.available() == ["strategy-plans", "toy-jars", "wrong"]
    assert HPU.from_document(DOC, packs="toy-jars").store.ctx.names == ("toy-jars",)
    assert registry.find("strategy-plans") is PLANS  # the built-in one cannot be replaced
    with pytest.raises(HeuristicError, match="not a DomainPack of that name"):
        registry.find("wrong")
    with pytest.raises(HeuristicError, match="no domain pack 'nope'"):
        registry.find("nope")
    installed.append(Offer("toy-jars", "other:PACK", PACK))
    registry.find.cache_clear()
    with pytest.raises(HeuristicError, match="several installed packages"):
        registry.find("toy-jars")


# ---- a domain that has nothing to do with plans ----
def test_a_toy_domain_reasons_incrementally():
    hpu = toy()
    assert not hpu.status().findings and "No problems." in hpu.status().to_text()
    r = hpu.edit("J1", fed_on="2027-03-01")
    assert levels(hpu) == {"J1": ["T-HUNGRY"], "J2": ["T-FED-BY"]} and r.locality["nodes_evaluated"] < 5
    assert {f["subject"] for f in r.stale} == {"J1", "J2"} and [t[1] for t in hpu.store.derived["J2"][0]["trace"]] == ["J2", "J1"]
    assert not hpu.set_date("2027-03-05").findings and hpu.verify()
    r = hpu.edit("J2", litres=3.8)
    assert r.violations[0]["message"] == "top carries 4.3 of 4 litres" and hpu.verify()
    assert hpu.rollback(r.change_id).resolved == ["SH1:violated"]


def test_repairs_and_proposals_work_without_an_evaluator():
    hpu = toy()
    hpu.edit("J2", litres=2.9)
    hpu.edit("J3", litres=3.5)
    hpu.edit("SH1", holds=3)
    report = hpu.repair()
    assert report.resolved and report.plans[0].title == "Move J1 to SH2" and "J1 stands_on SH2: added" in report.plans[0].tradeoffs
    assert "Move J1 to SH2" in report.to_text() and hpu.ask("risk")["answer"] == []
    assert not hpu.apply_proposal(1).findings
    assert hpu.summary()["counts"] == {"Jar": 3, "Shelf": 2} and "objectives" not in hpu.summary()


def test_a_toy_plan_survives_a_database(tmp_path):
    hpu = toy(heuristics=[WHALE])
    hpu.edit("J1", fed_on="2027-03-01")
    assert hpu.engine.suppressed["J1"][0]["by"] == "W-COLD" and hpu.store.derived == {}
    hpu.save(tmp_path / "p.db")
    for strict in (False, True):
        again = HPU.load(tmp_path / "p.db", packs=[PACK], strict_replay=strict)
        assert again.pack_hash == hpu.pack_hash == again.pinned and again.store.to_document() == hpu.store.to_document() and again.save() == []
        assert again.engine.suppressed == hpu.engine.suppressed and again.verify()
    with pytest.raises(HeuristicError, match="no domain pack 'toy-jars' is installed"):
        HPU.load(tmp_path / "p.db")
    with pytest.raises(StoreError, match="saved with toy-jars, not strategy-plans"):
        HPU.load(tmp_path / "p.db", packs="strategy-plans")
    hpu.save(tmp_path / "p.json")
    assert json.loads((tmp_path / "p.json").read_text())["meta"]["packs"] == ["toy-jars"]
    assert HPU.load(tmp_path / "p.json", packs=[PACK]).store.to_document() == hpu.store.to_document()
    with pytest.raises(StoreError, match="saved with toy-jars"):
        HPU.load(tmp_path / "p.json", packs="strategy-plans")


def test_the_hash_includes_the_pack_version():
    newer = replace(PACK, version="2")
    assert HPU.from_document(DOC, packs=[newer]).pack_hash != toy().pack_hash


def test_plans_from_before_packs_keep_their_hash(doc):
    """The hash as it was computed then."""
    import hashlib

    from hpu.interpreter import INTERPRETER, _plain, portable
    from hpu.store import canonical
    stack = HPU.from_document(doc).stack
    specs = portable([{k: v for k, v in stack.rules[i].spec.items() if k != "note"} for i in sorted(stack.rules)])
    old = {"interpreter": INTERPRETER, "rules": specs, "utility": stack.utility}
    assert stack.pack_hash == hashlib.sha256(canonical(_plain(old)).encode()).hexdigest()


@pytest.mark.parametrize("packs", [5, [], "strategy-plans", [1], {"a": 1}])
def test_a_damaged_list_of_packs_is_refused(doc, packs):
    with pytest.raises(StoreError, match="must be a list of domain pack names"):
        HPU.from_document({**doc, "meta": {**doc["meta"], "packs": packs}})


def test_incremental_equals_full_in_the_toy_domain():
    fast, slow, rng, flagged = toy(heuristics=[WHALE]), toy("full", heuristics=[WHALE]), random.Random(3), 0
    for _ in range(150):
        jars, shelves = fast.store.ids("Jar"), fast.store.ids("Shelf")
        j = rng.choice(jars)
        pick = rng.random()
        if pick < 0.5:
            change = Change("x", [Op("set", j, values=rng.choice([{"litres": rng.choice([0.4, 1, 3, 5])}, {"fed_on": f"2027-03-0{rng.randint(1, 9)}"}]))])
        elif pick < 0.7:
            old = fast.store.out(j, "stands_on")
            change = Change("x", [*(Op("remove_edge", j, "stands_on", s) for s, _ in old), Op("add_edge", j, "stands_on", rng.choice(shelves))])
        elif pick < 0.85:
            new = fast.store.next_id("Jar")
            change = Change("x", [Op("add_node", new, "Jar", values={"label": "new", "litres": 1}), Op("add_edge", new, "split_from", j), Op("add_edge", new, "stands_on", shelves[0])])
        elif len(jars) > 3:
            change = Change("x", [Op("retire", j)])
        else:
            continue
        out = []
        for h in (fast, slow):
            try:
                out.append(h.apply(change).semantic())
            except ValueError as err:
                out.append(str(err))
        assert out[0] == out[1] and fast.engine.facts == slow.engine.facts and fast.engine.suppressed == slow.engine.suppressed
        assert fast.store.hashes == slow.store.hashes
        flagged += bool(fast.store.derived)
    assert flagged > 40 and fast.verify()


def test_the_schema_of_the_domain_is_enforced():
    hpu = toy()
    with pytest.raises(OntologyError, match="unknown node type 'Action'"):
        hpu.apply(Change("x", [Op("add_node", "A1", "Action")]))
    with pytest.raises(OntologyError, match="Shelf->Jar not allowed"):
        hpu.apply(Change("x", [Op("add_edge", "SH1", "stands_on", "J1")]))
    with pytest.raises(StoreError, match="cycle"):  # results flow along this link, so a loop would have no fixpoint
        hpu.apply(Change("x", [Op("add_edge", "J1", "split_from", "J2")]))
    with pytest.raises(OntologyError, match="must be >= 0"):
        hpu.edit("J1", litres=-1)
    with pytest.raises(CompileError, match="type must be one of Jar, Shelf"):
        hpu.typed({"ops": [{"op": "add_node", "id": "A1", "type": "Action"}]})
    with pytest.raises(HeuristicError, match="may not read results of SH1: results flow from types of a lower rank"):
        hpu.load_heuristics({"id": "X", "kind": "evaluate", "target_type": "Jar", "when": [{"edge": "self -stands_on-> ?s"}, "state(s) != 'ok'"], "then": {"level": "warning", "message": "x"}})
    with pytest.raises(HeuristicError, match="unknown function 'headroom'"):
        hpu.load_heuristics({"id": "X", "kind": "evaluate", "target_type": "Jar", "when": ["headroom(self) > 1"], "then": {"level": "warning", "message": "x"}})
    with pytest.raises(HeuristicError, match="no primitive 'unmet'|unknown function 'holds'"):
        hpu.load_heuristics({"id": "X", "kind": "evaluate", "target_type": "Jar", "when": [{"expr": "holds({self})"}], "then": {"level": "warning", "message": "x"}})
    with pytest.raises(HeuristicError, match="core heuristic"):
        hpu.load_heuristics({"id": "T-FULL", "enabled": False})
    assert hpu.verify() and not hpu.history()


def test_chunks_without_objectives():
    hpu = toy()
    assert {n: hpu.store.node(n)["chunk"] for n in ("SH1", "J1", "J2", "J3")} == {"SH1": "shelf:SH1", "J1": "shelf:SH1", "J2": "shelf:SH1", "J3": "shelf:SH2"}
    assert hpu.edit("J3", litres=1).locality["chunks_rewritten"] == 1


@pytest.mark.parametrize("call", [lambda h: h.tell("move J1"), lambda h: h.add_plan("O1", "x"), lambda h: h.edit_objective("J1", x=1), lambda h: h.coverage("J1")])
def test_what_only_plans_have_says_so(call):
    with pytest.raises(StoreError, match="works on strategy-plans only; this plan uses toy-jars"):
        call(toy())


def test_missing_parts_and_models_say_so():
    hpu = toy()
    for part in ("ingest_adapter", "outcome_evaluator"):
        with pytest.raises(StoreError, match=f"toy-jars has no {part.replace('_', ' ')}"):
            hpu.store.ctx.need(part)
    assert callable(HPU().store.ctx.need("ingest_adapter"))
    with pytest.raises(ValueError, match="models can only be asked about strategy-plans"):
        hpu.repair(decider=object())


# ---- packs together, and apart ----
def test_two_packs_in_one_plan(doc):
    both = copy.deepcopy(doc)
    both["nodes"] += DOC["nodes"]
    both["edges"] += DOC["edges"]
    hpu, plain = HPU.from_document(both, packs=["strategy-plans", PACK]), HPU.from_document(doc)
    assert hpu.store.ctx.names == ("strategy-plans", "toy-jars") and not hpu.status().findings
    for h in (hpu, plain):
        h.edit("A12", due_date="2027-06-10")
    hpu.edit("J2", litres=5)
    assert hpu.status().violations and {n: f for n, f in hpu.store.derived.items() if n != "SH1"} == plain.store.derived and hpu.verify()
    assert any("Move J" in p.title for p in hpu.propose()) and hpu.repair().plans


def test_plans_with_different_packs_do_not_touch_each_other(doc):
    """In one process, in turn and at the same time."""
    a, b = HPU.from_document(doc), toy()
    a.load_heuristics({"id": "A-SCHEDULE", "enabled": False})
    b.load_heuristics({"id": "T-HUNGRY", "params": {"days": 1}})
    assert "T-FULL" not in a.engine.rules and "A-SCHEDULE" not in b.engine.rules and "load_on" not in a.store.ctx.funcs
    assert HPU.from_document(doc).engine.rules["A-SCHEDULE"].enabled and toy().engine.rules["T-HUNGRY"].spec["params"] == {"days": 7}
    wrong = []

    def work(make, element, field, values):
        try:
            hpu = make()
            for k in range(30):
                hpu.edit(element, **{field: values[k % len(values)]})
            wrong.extend([] if hpu.verify() else ["not equal"])
        except Exception as err:  # noqa: BLE001 - whatever it is, it is a leak
            wrong.append(repr(err))
    jobs = [threading.Thread(target=work, args=a) for a in ((lambda: HPU.from_document(doc), "A12", "due_date", ["2027-06-10", "2027-05-14"]), (toy, "J1", "litres", [1, 9])) * 3]
    [j.start() for j in jobs]
    [j.join() for j in jobs]
    assert not wrong


def test_a_context_cannot_be_changed():
    ctx = registry.default_context()
    with pytest.raises(TypeError):
        ctx.node_types["X"] = object
    with pytest.raises(AttributeError):
        ctx.rank = {}


# ---- packs that are refused ----
@dataclass
class Plain:
    x: int = 1


@dataclass
class Tin:
    label: str = field_of("str")


OTHER = DomainPack("other", "1", {"Tin": Tin}, {}, {"Tin": "T"}, {"Tin": 0})


@pytest.mark.parametrize("second,match", [
    (replace(OTHER, name="toy-jars"), "the pack 'toy-jars' is already defined by toy-jars"),
    (replace(OTHER, node_types={"Jar": Tin}, id_prefix={"Jar": "T"}, rank={"Jar": 0}), "node type 'Jar' is already defined by toy-jars"),
    (replace(OTHER, edge_types={"stands_on": ({("Tin", "Tin")}, {})}), "edge type 'stands_on' is already defined"),
    (replace(OTHER, id_prefix={"Tin": "J"}), "id prefix 'J' is already defined"),
    (replace(OTHER, primitives={"load_on": (len, False)}), "primitive 'load_on' is already defined by toy-jars"),
    (replace(OTHER, primitives={"get": (len, False)}), "primitive 'get' is already defined by the core"),
    (replace(OTHER, primitives={"combine": (len, False)}), "primitive 'combine' is already defined by the core"),
    (replace(OTHER, heuristics={"heuristics": [{"id": "T-FULL"}]}), "heuristic 'T-FULL' is already defined"),
    (replace(OTHER, heuristics={"utility": {"edit": 1}}), "only the first pack, toy-jars, can say what repairs cost")])
def test_packs_that_collide_are_refused(second, match):
    with pytest.raises(HeuristicError, match=match):
        build((PACK, second))


@pytest.mark.parametrize("changes,match", [
    ({"version": ""}, "a version as text"), ({"node_types": {}}, "needs node types"), ({"rank": {}}, "rank must name exactly"),
    ({"node_types": {"Tin": Plain}}, "Tin.x must be made with"), ({"edge_types": {"in": ({("Tin", "Jar")}, {})}}, "must join node types of its own"),
    ({"chain": "in"}, "chain 'in' is not one"), ({"commitments": ("Jar",)}, "commitments must be"), ({"words": {"hello": "x"}}, "words may set"),
    ({"terms": {"size": ("Jar", "number")}}, "a term needs"), ({"primitives": {"f": len}}, "must be .function, takes the Reader")])
def test_packs_that_make_no_sense_are_refused(changes, match):
    with pytest.raises(HeuristicError, match=match):
        build((replace(OTHER, **changes),))


def test_a_manifest_is_checked(tmp_path):
    (tmp_path / "pack.json").write_text(json.dumps({"name": "x", "version": "1", "colour": "red"}))
    with pytest.raises(HeuristicError, match="unknown entries colour"):
        DomainPack.from_directory(tmp_path, node_types={}, edge_types={}, id_prefix={}, rank={})


def test_a_pack_can_have_its_own_constraint_language():
    ctx = build((replace(PACK, terms={"litres": ("Jar", "number")}),))
    assert ctx.parse("litres(J1) <= 4").refs == (("J1", "Jar"),)
    with pytest.raises(ValueError, match="unknown function 'usage'"):
        ctx.parse("usage(R1) <= 4")
