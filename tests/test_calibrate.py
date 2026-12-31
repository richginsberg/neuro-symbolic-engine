"""Tuning numbers from what happened and what people chose. All cases are made up: they show that the arithmetic and the limits hold, not that real plans get better."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hpu import HPU
from hpu.cli import main
from hpu.metalearn.calibrate import CalibrationConfig, Tier1Calibrator
from hpu.metalearn.traces import OutcomeRecord, TraceRecord, TraceStore, digest
from hpu.packs.registry import context
from hpu.rules import DEFAULT_STACK, UTILITY
from test_backtest import outcome, shelf
from toy_pack import PACK

CTX = context([PACK])


@pytest.fixture
def traces(tmp_path):
    return TraceStore.open(tmp_path / "t.jsonl")


def jars(traces, cases):
    """cases: (days since it was fed, was it really in trouble)"""
    for k, (age, real) in enumerate(cases):
        doc = shelf(20 - age, f"jar {k}")
        traces.add(outcome(doc, real), doc)
    return Tier1Calibrator(traces, CTX.stack)


def tuned(result):
    return {t.what: (t.before, t.after) for t in result.tuned}


# ---- certainties and thresholds ----
def test_a_rule_that_is_often_wrong_becomes_less_certain(traces):
    r = jars(traces, [(15, k % 4 == 0) for k in range(16)]).calibrate()
    assert tuned(r) == {"T-HUNGRY certainty": (1.0, 0.8)}  # a quarter were real, but one cycle moves 0.2 at most
    assert r.report.passed and r.loss["findings"][1] < r.loss["findings"][0] and r.bundle["heuristics"] == [{"id": "T-HUNGRY", "certainty": 0.8}]


def test_a_rule_that_is_always_right_stays_certain(traces):
    r = jars(traces, [(15, True)] * 1 + [(14, True)] * 1 + [(10 + k % 9, True) for k in range(12)]).calibrate()
    assert not r.changes and r.report is None and "Nothing to change" in r.to_text()


def test_a_threshold_moves_towards_where_trouble_starts(traces):
    r = jars(traces, [(8, False)] * 1 + [(age, age > 8) for age in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)]).calibrate()
    assert tuned(r)["T-HUNGRY params.days"] == (7, 8) and r.report.passed and r.report.after.false_alarms == 0 < r.report.before.false_alarms


@pytest.mark.parametrize("n,moves", [(9, False), (10, True)])
def test_few_cases_change_nothing(traces, n, moves):
    r = jars(traces, [(15, False) for _ in range(n)]).calibrate()
    assert r.samples["labels"] == n and r.changes == moves
    if not moves:
        assert r.bundle == {"heuristics": [], "utility": {}} and "10 are needed" in r.to_text()


def test_cases_must_bear_on_the_number(traces):
    """Many labels, but only three about jars that anything was said about."""
    r = jars(traces, [(15, False)] * 3 + [(2, False) for _ in range(20)]).calibrate()
    assert r.samples["labels"] >= 10 and "T-HUNGRY certainty" not in tuned(r)


@pytest.mark.parametrize("start,low,high", [(0.25, 0.1, 0.45), (0.95, 0.75, 1.0)])
def test_certainty_keeps_its_bounds(traces, start, low, high):
    base = CTX.stack.learn([{"id": "T-HUNGRY", "certainty": start}])
    for real, want in ((False, low), (True, high)):
        store = TraceStore.open(traces.path.with_name(f"{real}.jsonl"))
        jars(store, [(12 + k % 7, real) for k in range(60)])
        ((_, after),) = tuned(Tier1Calibrator(store, base, CalibrationConfig(pull=0.001)).calibrate()).values()
        assert after == pytest.approx(want, abs=0.011) and low <= after <= high


def test_core_and_locked_heuristics_are_never_tuned(traces):
    for k in range(12):
        doc = shelf(19, f"jar {k}")
        doc["nodes"][1]["litres"] = 9  # T-FULL, a core heuristic, flags the shelf
        traces.add(outcome(doc, False, "SH1", "violated"), doc)
    r = Tier1Calibrator(traces, CTX.stack).calibrate()
    assert r.samples["labels"] == 12 and not r.changes


def strategy_cases(traces, doc, n=3):
    """Soft limits go past their mark, and in these made-up cases that never led to trouble."""
    for k in range(n):
        hpu = HPU.from_document(doc)
        for a in hpu.store.ids("Action")[:6 + k % 3]:
            hpu.edit(a, due_date=max(hpu.store.node(a)["fields"]["due_date"], f"2027-{7 + k % 5:02d}-{1 + k:02d}"))
        plan = json.loads(json.dumps(hpu.store.to_document()))
        for n_ in [n_ for n_ in hpu.store.derived if hpu.store.node(n_)["type"] in ("Action", "Objective")]:
            for level in sorted({f["level"] for f in hpu.store.derived[n_]} & {"stale", "invalid", "uncovered"}):
                traces.add(OutcomeRecord(n_, level, k % 3 == 0, "2027-12-31", digest(plan), hpu.pack_hash), plan)


def test_business_plans_graded_facts_included(traces, doc):
    strategy_cases(traces, doc)
    r = Tier1Calibrator(traces).calibrate()
    assert r.report.passed and all(g.passed for g in r.report.gates.values()) and r.loss["findings"][1] < r.loss["findings"][0]
    names = {t.what for t in r.tuned}
    assert any(DEFAULT_STACK.rules[n.split()[0]].kind == "derive" for n in names) and not any(n.startswith("C-VIOLATED") for n in names)
    for t in r.tuned:
        if t.what.endswith("certainty"):
            assert 0.1 <= t.after <= 1 and abs(t.after - t.before) <= 0.2 + 1e-9 and t.samples >= 10
    # What was tuned step by step is what a fresh engine makes of it, and it keeps up with edits.
    fast, slow = (HPU.from_document(doc, heuristics=r.bundle, mode=m) for m in ("incremental", "full"))
    for h in (fast, slow):
        h.edit("A12", due_date="2027-08-10")
        h.set_date("2027-06-01")
    assert fast.store.derived == slow.store.derived and fast.engine.facts == slow.engine.facts and fast.verify()


def test_the_thresholds_named_now_give_the_same_answers_as_the_numbers_did(doc):
    old = [{"id": "C-STRAIN", "when": ["get(self, 'severity') == 'soft'", {"let": {"s": "ramp(excess(get(self, 'expression')), -0.05, 0.25)"}}, "s > 0"]},
           {"id": "O-COVERAGE-GRADED", "when": json.loads(json.dumps(DEFAULT_STACK.rules["O-COVERAGE-GRADED"].spec["when"]).replace("params.late_days", "45"))}]
    a, b = HPU.from_document(doc), HPU.from_document(doc, heuristics=old)
    for h in (a, b):
        h.edit("A12", due_date="2028-01-20")
        h.edit_objective("O3", target_value="2x")
        h.edit("C1", severity="soft")
        h.edit("C1", expression="usage(R1) <= 600000")
    assert a.engine.facts == b.engine.facts and a.store.derived == b.store.derived
    assert any("strain" in f for f in a.engine.facts.values())


# ---- what repairs cost ----
def choose(traces, doc, pick, n=12):
    """Ask for repairs of n plans, and take the one `pick` likes best."""
    made = 0
    for k in range(n * 3):
        hpu = HPU.from_document(doc, trace_store=traces)
        hpu.edit_objective("O3", target_value=f"{4.05 + k * 0.02:.2f}M")
        plans = hpu.repair(order="L3", depth=1, top=5).plans
        if len(plans) > 1:
            hpu.apply_proposal(pick(plans) + 1)
            made += 1
        if made == n:
            break
    return made


@pytest.fixture(scope="module")
def chosen(tmp_path_factory):
    """People who always take the plan with the fewest edits, whatever its rating."""
    from conftest import SEED
    traces = TraceStore.open(tmp_path_factory.mktemp("c") / "t.db")
    made = choose(traces, json.loads(SEED.read_text()), lambda ps: max(range(len(ps)), key=lambda i: (ps[i].breakdown.get("budget used", 0), i)))
    return traces, made


def test_costs_follow_what_people_choose(chosen):
    traces, made = chosen
    r = Tier1Calibrator(traces).calibrate()
    assert r.samples["choices"] == made >= 10 and r.changes and r.bundle["utility"] and not r.bundle["heuristics"]
    assert r.loss["choices"][1] < r.loss["choices"][0] and r.report.passed and "no finding does" in r.report.gates["c"].why
    for t in r.tuned:
        assert t.what.startswith("costs ") and 0.8 - 1e-6 <= t.after / t.before <= 1.2 + 1e-6
    assert "take it for that reason" in r.to_text()


def test_costs_need_enough_choices_that_add_up(chosen, tmp_path):
    traces, made = chosen
    few = TraceStore.open(tmp_path / "few.jsonl")
    records = traces.records()
    for r in records[:2 * 9]:
        few.add(r, traces.document(r.snapshot))
    r = Tier1Calibrator(few).calibrate()
    assert r.samples["choices"] == 9 and not r.changes and "the costs of repairs are left alone: 9" in r.to_text()
    other = DEFAULT_STACK.learn([], {"budget_used": 500})  # costs that were not in force when the plans were shown
    assert Tier1Calibrator(traces, other).calibrate(check=False).samples["choices"] < made


def test_a_choice_that_was_undone_does_not_count(chosen, tmp_path):
    traces, made = chosen
    undone = TraceStore.open(tmp_path / "u.jsonl")
    for r in traces.records():
        undone.add(r, traces.document(r.snapshot))
        if r.kind == "proposal":
            undone.add(TraceRecord("rollback", r.at, r.pack_hash, data={"change_id": r.data["change_id"], "ops": r.data["ops"]}))
    assert Tier1Calibrator(undone).calibrate(check=False).samples["choices"] == 0


# ---- the result ----
def test_the_same_traces_give_the_same_bytes(chosen, traces, doc):
    strategy_cases(traces, doc, 2)
    for r in chosen[0].records():
        traces.add(r, chosen[0].document(r.snapshot))
    here = [Tier1Calibrator(traces).calibrate(check=False).to_json() for _ in range(2)]
    code = f"from hpu.metalearn.calibrate import *; from hpu.metalearn.traces import TraceStore; import sys; sys.stdout.write(Tier1Calibrator(TraceStore.open({str(traces.path)!r})).calibrate(check=False).to_json())"
    env = {"PYTHONHASHSEED": "7", "PATH": ""}
    there = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent, env=env, capture_output=True, text=True, check=True).stdout
    assert here[0] == here[1] == there and json.loads(there)["utility"] and json.loads(there)["heuristics"]


def test_the_command_line(doc, tmp_path, capsys):
    traces = TraceStore.open(tmp_path / "t.jsonl")
    common = ["--traces", str(tmp_path / "t.jsonl"), "--db", str(tmp_path / "p.db"), "--out", str(tmp_path / "out.json")]
    traces.add(TraceRecord("dismiss", "", ""))
    assert main(["calibrate", *common]) == 0 and "Nothing to change" in capsys.readouterr().out and not (tmp_path / "out.json").exists()
    strategy_cases(traces, doc, 2)
    assert main(["calibrate", *common]) == 0 and "Wrote" in capsys.readouterr().out
    hpu = HPU.from_document(copy.deepcopy(doc))
    before = hpu.pack_hash
    hpu.load_heuristics(tmp_path / "out.json")
    assert hpu.pack_hash != before and UTILITY == hpu.stack.utility
