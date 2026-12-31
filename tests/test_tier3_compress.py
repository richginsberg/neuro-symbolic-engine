"""Tests that recur in learned heuristics get a name of their own, and every answer stays what it was. The cases are made up."""
import copy
import json
import random

import pytest

from hpu import HPU, StoreError
from hpu.cli import main
from hpu.metalearn.backtest import ShadowBacktester
from hpu.metalearn.compress import CompressionReport, MotifMiner, Tier3Compressor
from hpu.metalearn.promote import Layer2Registry, NotPromoted, install, promote_candidate, rollback_layer2
from hpu.metalearn.traces import TraceStore
from hpu.packs.registry import context
from hpu.rules import DEFAULT_STACK
from test_backtest import outcome, shelf
from toy_pack import PACK, WHALE

CTX = context([PACK])


def rule(name, *more, load="load", then="too much", kind="evaluate", **rest):
    """All of these open with: the shelf is well filled, and by more than two jars' worth."""
    opening = [{"let": {load: "load_on(self)"}}, f"{load} > get(self,'holds') * params.share", f"{load} - 2 > 0"]
    end = {"level": "warning", "message": then} if kind == "evaluate" else {"fact": then, "value": "True"}
    return {"id": name, "kind": kind, "target_type": "Shelf", "params": {"share": 0.5}, "when": [*opening, *more], "then": end, **rest}


FOUR = [rule("W-ONE", "get(self, 'holds') < 5"), rule("W-TWO", "get(self, 'label') == 'top'", load="x"),
        rule("W-THREE", {"edge": "?j -stands_on-> self"}, "get(j, 'litres') > 1", load="much", then="{j} is on a shelf with {num(much)} litres"),
        rule("W-FOUR", "len(inn(self, 'stands_on')) > 1", kind="derive", then="crowded")]


@pytest.fixture
def traces(tmp_path):
    out = TraceStore.open(tmp_path / "t.db")
    for k in range(6):
        doc = shelf(3 + k, f"jar {k}")
        doc["nodes"][1]["litres"] = 1 + k
        doc["nodes"][3]["holds"] = 3 + k
        out.add(outcome(doc, True), doc)
    return out


def compress(traces, learned, **options):
    return Tier3Compressor(traces, CTX.stack.learn(learned), **options).compress()


def answers(hpu, *shared):
    facts = {n: {k: v for k, v in fs.items() if k not in shared} for n, fs in hpu.engine.facts.items()}
    return json.dumps([hpu.store.derived, {n: f for n, f in facts.items() if f}, hpu.engine.suppressed], sort_keys=True)


def test_four_heuristics_share_one_fact_and_answer_as_before(traces):
    found, report = compress(traces, FOUR)
    assert report.passed and report.snapshots == 6 and report.edits > 50 and len(report.motifs) == 1
    m, = report.motifs
    assert m["rules"] == ("W-ONE", "W-TWO", "W-THREE", "W-FOUR") and m["fact"] == "same_shelf_holds" and report.size["after"] < report.size["before"]
    learned = {r["id"]: r for r in found.record["heuristics"]}
    assert len(learned) == 5 and [i for i, r in learned.items() if i not in {f["id"] for f in FOUR}] == ["L-SAME-SHELF-HOLDS"]
    shared = learned["L-SAME-SHELF-HOLDS"]
    assert shared["kind"] == "derive" and shared["params"] == {"share": 0.5} and shared["when"] == FOUR[0]["when"][:3]
    assert learned["W-ONE"]["when"] == ["get(self, 'holds') < 5"] and learned["W-ONE"]["requires_facts"] == ["same_shelf_holds"] and "params" not in learned["W-ONE"]
    assert learned["W-THREE"]["when"][0] == {"let": {"much": "load_on(self)"}}  # its message still needs the value
    assert learned["W-FOUR"]["when"] == ["fact(self, 'same_shelf_holds')", "len(inn(self, 'stands_on')) > 1"]

    fired = set()
    for full in ("incremental", "full"):
        for name in dict.fromkeys(r.snapshot for r in traces.records()):
            old, new = (HPU.from_document(copy.deepcopy(traces.document(name)), packs=[PACK], mode=full, rules=CTX.stack.learn(r)) for r in (FOUR, found.record["heuristics"]))
            for change in ({}, {"holds": 1}, {"holds": 50}):
                for hpu in (old, new):
                    if change:
                        hpu.edit("SH1", **change)
                assert answers(old) == answers(new, "same_shelf_holds") and new.verify()
                fired |= {r["id"] for r in FOUR if r["id"] in answers(new)}
    assert fired == {r["id"] for r in FOUR}


def test_the_same_traces_and_heuristics_give_the_same_candidate(traces):
    a, b = compress(traces, FOUR)[0], compress(traces, FOUR)[0]
    assert a.id == b.id and json.dumps(a.record) == json.dumps(b.record)
    assert compress(traces, a.record["heuristics"])[0] is None  # and there is nothing left to do


def test_patches_go_into_the_heuristic_they_belong_to(traces):
    patched = [*FOUR, {"id": "W-ONE", "salience": 70}, {"id": "T-HUNGRY", "params": {"days": 9}}]
    found, _ = compress(traces, patched)
    records = found.record["heuristics"]
    assert sorted(r["id"] for r in records) == sorted(["L-SAME-SHELF-HOLDS", "T-HUNGRY", "W-FOUR", "W-ONE", "W-THREE", "W-TWO"])
    stack = CTX.stack.learn(records)
    assert stack.rules["W-ONE"].salience == 70 and stack.rules["T-HUNGRY"].spec["params"] == {"days": 9}


LINK = {"edge": "?j -stands_on-> self"}
JAR = {"kind": "evaluate", "target_type": "Jar", "then": {"level": "warning", "message": "x"}}


@pytest.mark.parametrize("learned,why", [
    ([{**rule(f"W-{k}"), "when": [LINK, "get(j, 'litres') > 1 and load_on(self) > get(self, 'holds') / 2", f"get(self, 'holds') < {k + 3}"]} for k in range(4)], "hold several times"),
    ([{**JAR, "id": f"W-{k}", "target_type": t, "when": ["len(get(self, 'label')) > 2 and get(self, 'label') != 'x' and alive(self)", f"len(get(self, 'label')) > {k}"]}
      for k, t in enumerate(("Jar", "Jar", "Shelf", "Shelf"))], "different types, at different ranks"),
    ([{**WHALE, "id": f"W-{k}", "when": ["get(self, 'litres') < 1 and get(self, 'label') != 'x'", f"get(self, 'litres') > 0.{k}"]} for k in range(3)], "learned one"),
    ([{**JAR, "id": f"W-{k}", "kind": "derive", "when": ["fact(self, 'keeps_cold') and get(self, 'litres') < 1", f"get(self, 'litres') > 0.{k}"], "then": {"fact": f"f{k}", "value": "1"}} for k in range(3)], "another fact"),
    ([{**JAR, "id": f"W-{k}", "kind": "repair", "when": ["state(self) == 'stale' and get(self, 'litres') < 9"],
       "then": {"title": f"t{k}", "rationale": "x", "ops": [{"op": "retire", "id": "{self}"}]}} for k in range(3)], "repairs")])
def test_what_cannot_be_shared_is_left_and_named(traces, learned, why):
    found, report = compress(traces, learned)
    assert found is None and not report.motifs and why in " ".join(s["why"] for s in report.skipped) and why in report.to_text()


def test_random_heuristics_do_share_something():
    """So that the test above cannot pass by finding nothing."""
    alike = [{**rule(f"W-{k}"), "when": [{"let": {"load": "load_on(self)"}}, *TESTS[:3], f"load > {k}"], "params": {"a": 1}} for k in range(4)]
    assert len(MotifMiner(CTX.stack.learn(alike)).mine()) == 1


def test_openings_that_only_look_alike_are_not_mixed_up():
    def motifs(*records):
        return [m.rules for m, _, _ in MotifMiner(CTX.stack.learn(records)).mine()]
    assert motifs(*FOUR) == [("W-ONE", "W-TWO", "W-THREE", "W-FOUR")]
    assert motifs(*FOUR[:2]) == []                                                       # too few
    assert motifs(*FOUR[:2], {**FOUR[3], "params": {"share": 0.6}}) == []                # another threshold
    assert motifs(*FOUR[:2], {**FOUR[3], "enabled": False}) == []
    field = [{**rule(f"W-{n}"), "when": [{"let": {n: "load_on(self)"}}, f"{n} > 1", f"get(self, '{n}') and {n} > 2 and {n} != 7 and {n} < 100"]} for n in ("holds", "label", "x")]
    assert motifs(*field) == []                                                          # a variable and a field of the same name


TESTS = ["get(self, 'holds') > 3", "load > params.a", "load - get(self, 'holds') > -3", "len(get(self, 'label')) > 2", {"let": {"free": "get(self, 'holds') - load"}}, "free < params.a * 3",
         {"none": [{"edge": "?j -stands_on-> self"}, "get(j, 'litres') > 4"]}, "[j for j in inn(self, 'stands_on') if get(j, 'litres') < load]", {"edge": "?j -stands_on-> self"}, "1 / (load - 3) < 9"]


@pytest.mark.parametrize("seed", range(12))
def test_whatever_is_found_in_random_heuristics_changes_nothing(traces, seed):
    """Openings of any length, some of which fail on some plans: every answer and every failure has to stay."""
    rng, learned = random.Random(seed), []
    for g in range(3):
        opening = [{"let": {"load": "load_on(self)"}}, *rng.sample([t for t in TESTS if "free" not in str(t)], rng.randint(1, 3))]
        for k in range(4):
            tail = [{"let": {"free": "get(self, 'holds') - load"}}] + rng.sample([t for t in TESTS if "let" not in t], 2)
            derive = rng.random() < 0.4
            learned.append({"id": f"W-{g}{k}", "kind": "derive" if derive else "evaluate", "target_type": "Shelf", "params": {"a": rng.choice([1, 1, 1, 2])}, "salience": rng.randint(1, 99),
                            "when": opening + tail, "then": {"fact": f"f{g}", "evidence": "0.3"} if derive else {"level": "warning", "message": "{num(load)} {num(free)}"}})
    base = CTX.stack.learn(learned)
    judge = Tier3Compressor(traces, base)
    records, report = judge.rewrite()
    if report.motifs:
        assert judge.check(judge.lay(records), report).why in ("", "there is no past plan to try it on")
        assert report.passed or len(report.skipped_snapshots) == 6


def test_one_different_answer_rejects_the_whole_proposal(traces, monkeypatch):
    mine = MotifMiner.mine

    def wrong(self):
        (m, derive, hosts), = mine(self)
        return [(m, {**derive, "params": {"share": 0.9}}, hosts)]
    monkeypatch.setattr(MotifMiner, "mine", wrong)
    found, report = compress(traces, FOUR)
    assert found is None and not report.passed and "differs" in report.why and "REJECTED" in report.to_text()


def test_it_is_never_taken_on_trust(tmp_path, traces):
    found, report = compress(TraceStore.open(tmp_path / "none.db"), FOUR)
    assert found is None and report.why == "there is no past plan to try it on"
    judge = Tier3Compressor(traces, CTX.stack.learn(FOUR))
    assert "cannot be changed" in str(pytest.raises(ValueError, lambda: judge.lay([*FOUR, {"id": "T-FULL", "enabled": False}])).value)
    assert not judge.check(judge.lay([*FOUR, {"id": "T-HUNGRY", "enabled": False}]), CompressionReport()).passed


def test_a_person_promotes_it_and_can_go_back(traces, tmp_path):
    registry, base = Layer2Registry(tmp_path / "learned.db"), CTX.stack.learn(FOUR)
    found, _ = Tier3Compressor(traces, base).compress()
    name = registry.submit(found)
    hpu = HPU.from_document(shelf(3), packs=[PACK], rules=base)
    before = answers(hpu)
    assert registry.active() is None and install(hpu, registry) is None
    with pytest.raises(StoreError, match="who decides"):
        promote_candidate(registry, name, ShadowBacktester(traces, base), "")
    v = promote_candidate(registry, name, ShadowBacktester(traces, base), "Ada")
    assert v.number == 1 and install(hpu, registry) and "L-SAME-SHELF-HOLDS" in hpu.stack.rules and answers(hpu, "same_shelf_holds") == before
    hpu.save(tmp_path / "a.db")
    rollback_layer2(registry, 0, "Ada")
    assert install(hpu, registry) and hpu.pack_hash == base.pack_hash and answers(hpu) == before
    assert HPU.load(tmp_path / "a.db", packs=[PACK], strict_replay=True).pack_hash == v.pack_hash


def test_promotion_wants_the_set_it_was_made_from(traces, tmp_path):
    registry, base = Layer2Registry(tmp_path / "learned.db"), CTX.stack.learn(FOUR)
    found, _ = Tier3Compressor(traces, base).compress()
    name = registry.submit(found)
    with pytest.raises(NotPromoted, match="compress them again"):
        promote_candidate(registry, name, ShadowBacktester(traces, base.learn([*FOUR, {"id": "W-ONE", "salience": 70}])), "Ada")
    found.record["heuristics"][-1]["then"]["fact"] = "slipped_in"
    with pytest.raises(NotPromoted, match="compress them again"):
        promote_candidate(registry, registry.submit(found), ShadowBacktester(traces, base), "Ada")
    assert registry.versions() == []


def test_the_command_line(doc, tmp_path, capsys):
    t = TraceStore.open(tmp_path / "t.db")
    t.add(outcome(doc, True, element="A1"), doc)
    late = {"kind": "evaluate", "target_type": "Action", "then": {"level": "warning", "message": "look at this"}}
    opening = "get(self, 'status') != 'done' and get(self, 'due_date') and get(self, 'due_date') > '2000-01-01'"
    hpu = HPU.from_document(copy.deepcopy(doc))
    hpu.load_heuristics([{**late, "id": f"W-{k}", "when": [opening, f"len(out(self, 'depends_on')) > {k}"]} for k in range(4)])
    hpu.save(tmp_path / "p.db")
    args = ["metalearn"]
    end = ["--registry", str(tmp_path / "l.db"), "--db", str(tmp_path / "p.db"), "--traces", str(tmp_path / "t.db")]
    assert main([*args, "compress", *end]) == 0
    text = capsys.readouterr().out
    assert "W-0, W-1, W-2, W-3 open alike" in text and "Nothing has changed" in text
    name = text.split()[-1]
    assert main([*args, "promote", name, "--by", "Ada", *end]) == 0
    now = HPU.load(tmp_path / "p.db")
    assert any(i.startswith("L-SAME-ACTION") for i in now.stack.rules) and now.store.derived == hpu.store.derived
    assert set(DEFAULT_STACK.rules) == {i for i in now.stack.rules if not i.startswith(("W-", "L-"))}
