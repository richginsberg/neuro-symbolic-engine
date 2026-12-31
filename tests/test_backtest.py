"""Recording what people do, and trying changed heuristics on past plans. The toy domain is in toy_pack.py."""
import copy
import json
import sqlite3
import sys
from dataclasses import replace

import pytest

from hpu import HPU, StoreError
from hpu.cli import main
from hpu.metalearn.backtest import Limits, ShadowBacktester
from hpu.metalearn.traces import SIGNALS, OutcomeRecord, TraceRecord, TraceStore, digest, labels
from hpu.packs.protocol import build
from hpu.packs.registry import context
from hpu.rules import DEFAULT_STACK
from toy_pack import DOC, PACK, RULES, WHALE

CTX = context([PACK])
LATER = {"id": "T-HUNGRY", "params": {"days": 9}}   # flags fewer jars
SOONER = {"id": "T-HUNGRY", "params": {"days": 5}}  # flags more


@pytest.fixture(params=["t.db", "t.jsonl"])
def traces(request, tmp_path):
    return TraceStore.open(tmp_path / request.param)


def shelf(day, name="mother"):
    """A plan whose first jar was fed on this day of March 2027, seen on the 20th."""
    doc = copy.deepcopy(DOC)
    doc["meta"] = {"as_of": "2027-03-20", "packs": ["toy-jars"]}
    for n in doc["nodes"]:
        n.pop("fed_on", None)
    doc["nodes"][0] |= {"fed_on": f"2027-03-{day:02d}", "label": name}
    return doc


def outcome(doc, real, element="J1", level="stale"):
    return OutcomeRecord(element, level, real, "2027-04-01T00:00:00+00:00", digest(doc), "x")


def ten_plans(traces):
    """In truth a jar is in trouble after nine days. The pack says seven, so jars fed 8 and 9 days ago are false alarms."""
    for k, age in enumerate((2, 5, 7, 8, 9, 8, 10, 11, 12, 15)):
        doc = shelf(20 - age, f"jar {k}")
        traces.add(outcome(doc, age > 9), doc)
    return ShadowBacktester(traces, CTX.stack)


# ---- the store ----
def test_every_kind_of_signal_comes_back_as_it_was(traces):
    doc = shelf(3)
    label = {"subject": "J1", "level": "stale", "snapshot": digest(doc)}
    given = [TraceRecord(k, "2027-01-01", "hash", 4, data={"n": [1, {"a": None}], "text": 'é "x"\n'}, **(label if k in ("wrong", "missed") else {})) for k in SIGNALS]
    assert len(given) == 7
    given += [outcome(doc, True)]
    for r in given:
        traces.add(r, doc if r.snapshot else None)
    again = TraceStore.open(traces.path)
    assert again.records() == given and again.traces() == given[:-1] and again.outcomes() == given[-1:] and again.damaged == 0
    assert again.traces("repair") == [given[SIGNALS.index("repair")]] and again.document(digest(doc)) == doc and again.document("nope") is None


def test_a_store_that_is_not_there_yet_is_empty(traces):
    assert traces.records() == [] and traces.document("x") is None and not traces.path.exists()


def test_records_that_make_no_sense_are_refused(traces):
    with pytest.raises(StoreError, match="unknown signal"):
        TraceRecord("likes", "", "")
    with pytest.raises(StoreError, match="level must be"):
        TraceRecord("wrong", "", "", subject="J1", level="bad", snapshot="x")
    with pytest.raises(StoreError, match="needs an element and a snapshot"):
        TraceRecord("missed", "", "", subject="J1", level="stale")
    with pytest.raises(StoreError, match="either real or not"):
        OutcomeRecord("J1", "stale", None, "", "x", "")
    with pytest.raises(StoreError, match="not the one the record names"):
        traces.add(outcome(shelf(3), True), shelf(4))


def test_a_database_of_traces_is_only_added_to(tmp_path):
    traces = TraceStore.open(tmp_path / "t.db")
    traces.add(outcome(shelf(3), True), shelf(3))
    con = sqlite3.connect(traces.path)
    for sql in ("DELETE FROM traces", "UPDATE traces SET record = ''", "DELETE FROM snapshots", "UPDATE snapshots SET document = ''"):
        with pytest.raises(sqlite3.DatabaseError, match="only ever added to"):
            con.execute(sql)


def test_a_line_that_was_cut_short_does_not_spoil_the_others(tmp_path):
    traces = TraceStore.open(tmp_path / "t.jsonl")
    traces.add(outcome(shelf(3), True), shelf(3))
    with open(traces.path, "a") as f:
        f.write('{"record":"trace","ki')
    traces.add(outcome(shelf(4), False), shelf(4))
    assert [r.real for r in traces.records()] == [True, False] and traces.damaged == 1 and traces.document(digest(shelf(4))) == shelf(4)


def test_what_happened_outranks_what_somebody_said():
    said = lambda kind: TraceRecord(kind, "", "", snapshot="s", subject="J1", level="stale")
    happened = OutcomeRecord("J1", "stale", True, "", "s", "")
    assert labels([said("missed"), said("wrong")]) == {"s": {("J1", "stale"): False}}
    assert labels([happened, said("wrong")]) == {"s": {("J1", "stale"): True}}


# ---- recording ----
def test_nothing_is_recorded_unless_asked(doc, monkeypatch):
    import hpu.metalearn.traces as module
    monkeypatch.setattr(module, "TraceRecord", None)
    hpu = HPU.from_document(doc)
    monkeypatch.setattr(HPU, "_copy", lambda self: None if self.trace_store is None else 1 / 0)
    monkeypatch.setattr(HPU, "_trace", None)
    hpu.edit_objective("O3", target_value="2x")
    hpu.repair()
    hpu.rollback(hpu.apply_proposal(1).change_id)
    with pytest.raises(StoreError, match="nothing is being recorded"):
        hpu.feedback("O3", "uncovered", "wrong")


def test_recording_does_not_change_what_the_engine_says(doc, traces):
    plain, watched = HPU.from_document(doc), HPU.from_document(doc, trace_store=traces)
    out = []
    for h in (plain, watched):
        said = [h.edit_objective("O3", target_value="2x").semantic(), [p.change for p in h.repair().plans], h.apply_proposal(1).semantic(), h.rollback("CH0002").semantic()]
        out.append(json.loads(json.dumps(said)))
    assert out[0] == out[1] and plain.store.hashes == watched.store.hashes and plain.pack_hash == watched.pack_hash


def test_repairs_proposals_and_rollbacks_are_recorded(doc, traces):
    hpu = HPU.from_document(doc, trace_store=traces, actor="somebody")
    hpu.edit_objective("O3", target_value="2x")
    before = json.loads(json.dumps(hpu.store.to_document()))
    report = hpu.repair()
    r = hpu.apply_proposal(1)
    middle = json.loads(json.dumps(hpu.store.to_document()))
    hpu.rollback(r.change_id)
    repair, proposal, rollback = traces.traces()
    assert [t.kind for t in (repair, proposal, rollback)] == ["repair", "proposal", "rollback"]
    assert repair.data["problems"] == report.problems and repair.data["escalations"] and len(repair.data["plans"]) == len(report.plans)
    assert proposal.data["ops"] == repair.data["plans"][0]["ops"] and proposal.data["rank"] == 1 and proposal.snapshot == repair.snapshot
    assert traces.document(repair.snapshot) == before and traces.document(rollback.snapshot) == middle and rollback.data["undone"] == "proposal"
    assert {t.pack_hash for t in traces.traces()} == {hpu.pack_hash} and [t.head for t in traces.traces()] == [1, 2, 3]
    assert "somebody" not in "".join(map(str, traces.records()))


def test_decisions_about_memo_sentences_are_recorded(traces):
    from hpu import ingest_text
    from hpu.rules import data_file
    hpu = ingest_text(data_file("strategy_memo.md").read_text()).hpu(trace_store=traces)
    last = max(map(int, hpu.ingestion["source"]))
    for n in (last + 1, last + 2):
        hpu.ingestion["source"][str(n)] = "Something else."
        hpu.ingestion["review"].append({"sentence": n, "category": "review", "reason": "sent back", "text": "Something else."})
    hpu.dismiss([last + 1], note="a private note")
    hpu.adopt(last + 2, {"summary": "later", "ops": [{"op": "set", "id": hpu.store.ids("Action")[0], "values": {"due_date": "2027-09-30"}}]}, "another note")
    dismiss, adopt = traces.traces()
    assert (dismiss.kind, dismiss.data, dismiss.snapshot) == ("dismiss", {"sentences": [last + 1]}, None)
    assert adopt.kind == "adopt" and adopt.data["sentence"] == last + 2 and traces.document(adopt.snapshot) and " note" not in str(traces.records())


def test_a_persons_word_and_what_happened_are_labels(traces):
    hpu = HPU.from_document(shelf(3), packs=[PACK], trace_store=traces)
    assert hpu.store.derived.keys() == {"J1", "J2"}
    hpu.feedback("J1", "stale", "wrong")
    hpu.feedback("SH1", "warning", "missed")
    first = traces.records()[0].snapshot
    hpu.edit("J1", fed_on="2027-03-19")
    hpu.outcome("J2", "stale", True, first)
    hpu.outcome("J2", "stale", False)
    assert traces.records()[0].rules == ("T-HUNGRY",) and traces.document(first)["nodes"][0]["fed_on"] == "2027-03-03" and traces.document(first)["meta"]["packs"] == ["toy-jars"]
    assert labels(traces.records())[first] == {("J1", "stale"): False, ("SH1", "warning"): True, ("J2", "stale"): True}
    for call, match in ((lambda: hpu.feedback("J1", "stale", "wrong"), "not flagged"), (lambda: hpu.feedback("J9", "stale", "missed"), "unknown element"),
                        (lambda: hpu.feedback("J1", "stale", "odd"), "either wrong or missed"), (lambda: hpu.outcome("J1", "stale", True, "zz"), "no snapshot"),
                        (lambda: hpu.outcome("J9", "stale", True, first), "has no element")):
        with pytest.raises(StoreError, match=match):
            call()


def test_a_store_that_fails_does_not_undo_what_was_done(doc, tmp_path):
    (tmp_path / "t.db").write_text("not a database, and long enough to be looked at as one")
    hpu = HPU.from_document(doc, trace_store=TraceStore.open(tmp_path / "t.db"))
    r = hpu.edit_objective("O3", target_value="2x")
    with pytest.warns(UserWarning, match="not recorded for learning"):
        hpu.rollback(r.change_id)
    assert hpu.head == 2 and hpu.verify()


# ---- the gates ----
def test_a_better_threshold_passes_all_four_gates(traces):
    test = ten_plans(traces)
    report = test.run(LATER)
    assert report.passed and all(g.passed for g in report.gates.values()) and report.snapshots == 10 and not report.skipped_snapshots
    assert (report.before.recall, report.before.false_alarms) == (1, 3) and (report.after.recall, report.after.false_alarms) == (1, 0)
    assert len(report.fixed) == 3 and not report.broken and report.candidate_hash != report.base_hash == CTX.stack.pack_hash
    assert [x["change"] for x in report.unlabeled_drift] == ["goes away"] * 3 and {x["subject"] for x in report.unlabeled_drift} == {"J2"}
    text = report.to_text()
    assert "passed every check" in text and "T-HUNGRY: days from 7 to 9" in text and "False alarms: 0 of 6, was 3" in text and "J2 stale goes away" in text
    assert report.to_dict() == test.run(LATER).to_dict() and json.dumps(report.to_dict())


def test_gate_c_counts_misses_and_false_alarms(traces):
    test = ten_plans(traces)
    worse = test.run({"id": "T-HUNGRY", "params": {"days": 10}})
    assert not worse.passed and worse.gates["c"].passed is False and "3 of 4 real problems, was 4" in worse.gates["c"].why and worse.gates["b"].passed and worse.gates["d"].passed
    assert "J1 stale" in worse.to_text() and "Now MISSED" in worse.to_text() and "did NOT pass" in worse.to_text()
    noisy = test.run({"id": "T-HUNGRY", "params": {"days": 4}})
    assert noisy.gates["c"].passed is False and "5 false alarms, was 3" in noisy.gates["c"].why


def test_gate_c_needs_something_that_is_known(traces):
    traces.add(TraceRecord("rollback", "", "", snapshot=digest(shelf(12))), shelf(12))
    report = ShadowBacktester(traces, CTX.stack).run(LATER)
    assert not report.passed and "nothing can be said" in report.gates["c"].why and len(report.unlabeled_drift) == 2 and "too few" in report.to_text()


@pytest.mark.parametrize("bad,match", [
    ({"id": "T-FULL", "enabled": False}, "core heuristic and cannot be changed"),
    ({"id": "T-HUNGRY", "when": ["__import__('os').system('true')"]}, "not allowed|unknown function"),
    ({"id": "T-HUNGRY", "when": ["self.__class__"]}, "has no fields"),
    ({"id": "T-HUNGRY", "params": {"dayz": 1}}, "no parameter"),
    ({"id": "X", "kind": "evaluate", "target_type": "Jar", "when": ["nope(self)"], "then": {"level": "warning", "message": "x"}}, "unknown function"),
    ({"id": "X", "kind": "evaluate", "target_type": "Jar", "when": ["1 / 0 > 1"], "then": {"level": "warning", "message": "x"}}, "it fails on plan .*ZeroDivision"),
    ({"utility": {"edit": -1}}, "bad utility weights"), ({"id": 5}, "expected|needs an id")])
def test_gate_a_refuses_what_is_not_valid(traces, bad, match):
    import re
    report = ten_plans(traces).run(bad)
    assert not report.passed and report.gates["a"].passed is False and re.search(match, report.gates["a"].why), report.gates["a"].why
    assert report.gates["c"].passed is None and "Gate (a)" in report.to_text()


def test_gate_b_refuses_a_rule_that_looks_where_nobody_sees(traces):
    """A primitive that reads the plan behind the Reader's back: nothing says to judge the jar again."""
    peek = lambda r, jar: r._s.g.nodes["SH2"]["fields"]["holds"]
    ctx = build((replace(PACK, primitives={**PACK.primitives, "peek": (peek, True)}),))
    ten_plans(traces)
    rule = {"id": "X", "kind": "evaluate", "target_type": "Jar", "when": ["peek(self) > 10"], "then": {"level": "warning", "message": "x"}}
    report = ShadowBacktester(traces, ctx.stack).run(rule)
    assert not report.passed and report.gates["b"].passed is False and "another answer after 'set SH2" in report.gates["b"].why


@pytest.mark.parametrize("when,match", [
    ([{"let": {"xs": "[a for a in nodes('Jar') for b in nodes('Jar') for c in nodes('Jar') for d in nodes('Jar')]"}}, "len([1 for a in xs for b in xs for c in xs for d in xs]) > 0"], "more than 3,000,000 steps"),
    ([{"let": {f"x{k}": f"x{k - 1} + x{k - 1}" if k else "'abc'"}} for k in range(60)], "more than 1,000,000 parts")])
def test_gate_d_stops_a_runaway_rule(traces, when, match):
    before = sys.getprofile()
    report = ten_plans(traces).run({"id": "X", "kind": "evaluate", "target_type": "Shelf", "when": when, "then": {"level": "warning", "message": "x"}})
    assert not report.passed and report.gates["d"].passed is False and match in report.gates["d"].why and sys.getprofile() is before


def test_many_plans_share_the_edits_and_get_different_ones():
    from hpu.metalearn.backtest import probes
    from hpu.impact import Engine
    hpu = HPU.from_document(shelf(3), packs=[PACK])
    engine = Engine(hpu.store, hpu.stack.rules)
    engine.run(full=True)
    tried = [{str(ops[0]) for ops in probes(hpu.store, engine, {"Jar"}, 5, turn)} for turn in range(20)]
    every = {str(ops[0]) for ops in probes(hpu.store, engine, {"Jar"}, 1000)}
    assert all(len(t) == 5 for t in tried) and set().union(*tried) == every and len(every) > 15


def test_gate_d_has_a_clock_as_well(traces):
    ten_plans(traces)
    slow = {"id": "X", "kind": "evaluate", "target_type": "Jar", "when": ["len([1 for a in nodes('Jar') for b in nodes('Jar') for c in nodes('Jar') for d in nodes('Jar') for e in nodes('Jar') for f in nodes('Jar') for g in nodes('Jar') for h in nodes('Jar')]) > 0"],
            "then": {"level": "warning", "message": "x"}}
    report = ShadowBacktester(traces, CTX.stack, Limits(steps=10**9, seconds=0.0001)).run(slow)
    assert not report.passed and (report.gates["d"].passed is False or report.skipped_snapshots)


def test_plans_that_cannot_be_used_are_named(tmp_path, doc):
    traces = TraceStore.open(tmp_path / "t.jsonl")
    ten_plans(traces)
    traces.add(TraceRecord("rollback", "", "", snapshot="0" * 64))
    traces.add(TraceRecord("rollback", "", "", snapshot=digest(doc)), doc)
    broken = {**shelf(3), "nodes": [{"id": "J1", "node": "Jar"}]}
    traces.add(TraceRecord("rollback", "", "", snapshot=digest(broken)), broken)
    text = traces.path.read_text().replace('"label":"jar 3"', '"label":"jar x"')
    traces.path.write_text(text + "{broken\n")
    report = ShadowBacktester(traces, CTX.stack).run(LATER)
    whys = " | ".join(s["why"] for s in report.skipped_snapshots)
    assert report.passed and report.snapshots == 9 and len(report.skipped_snapshots) == 5
    assert "1 record could not be read" in whys and whys.count("missing or damaged") == 2 and "strategy-plans, not toy-jars" in whys and "cannot be opened" in whys


def test_without_a_single_usable_plan_it_fails(traces):
    traces.add(TraceRecord("rollback", "", "", snapshot="0" * 64))
    report = ShadowBacktester(traces, CTX.stack).run(LATER)
    assert not report.passed and "no past plan" in report.gates["c"].why and report.skipped_snapshots


def test_a_candidate_is_laid_over_what_was_learned_before(traces):
    ten_plans(traces)
    base = CTX.stack.learn([WHALE])
    report = ShadowBacktester(traces, base).run(LATER)
    assert report.base_hash == base.pack_hash and report.candidate_hash == CTX.stack.learn([WHALE, LATER]).pack_hash and report.before.caught == 0


def test_the_built_in_domain(doc, traces):
    hpu = HPU.from_document(doc, trace_store=traces)
    hpu.edit("A12", due_date="2027-06-10")
    late = [n for n, fs in hpu.store.derived.items() if any(f["rule"] == "A-SCHEDULE" for f in fs)][0]
    hpu.feedback(late, "stale", "wrong")
    report = ShadowBacktester(traces).run({"id": "A-SCHEDULE", "enabled": False})
    assert report.gates["b"].passed and int(report.gates["b"].why.split()[0]) > 30 and report.gates["a"].passed and report.gates["d"].passed
    assert report.passed and (report.before.false_alarms, report.after.false_alarms) == (1, 0)
    worse = ShadowBacktester(traces).run({"id": "C-VIOLATED", "salience": 1})
    assert worse.gates["a"].passed is False


def test_the_command_line(doc, tmp_path, capsys):
    (tmp_path / "plan.json").write_text(json.dumps(doc))
    common = ["--db", str(tmp_path / "p.db"), "--traces", str(tmp_path / "t.jsonl")]
    (tmp_path / "off.json").write_text(json.dumps({"id": "A-SCHEDULE", "enabled": False}))
    (tmp_path / "core.json").write_text(json.dumps({"id": "C-VIOLATED", "enabled": False}))
    assert main(["init", "--seed", str(tmp_path / "plan.json"), *common]) == 0
    assert main(["change", "--element", "A12", "--set", "due_date=2027-06-10", *common]) == 0
    assert not (tmp_path / "t.jsonl").exists()  # an ordinary edit is no signal
    assert main(["backtest", str(tmp_path / "off.json"), *common]) == 2
    assert main(["label", "A13", "stale", "wrong", *common]) == 0
    assert main(["label", "A13", "stale", "did-not-happen", *common]) == 0
    capsys.readouterr()
    assert main(["backtest", str(tmp_path / "off.json"), "--json", *common]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert main(["backtest", str(tmp_path / "core.json"), *common]) == 1
    assert "did NOT pass" in capsys.readouterr().out
    assert main(["backtest", str(tmp_path / "off.json"), "--db", str(tmp_path / "p.db")]) == 2 and "--traces" in capsys.readouterr().err
    assert HPU.load(tmp_path / "p.db").stack.pack_hash == DEFAULT_STACK.pack_hash
