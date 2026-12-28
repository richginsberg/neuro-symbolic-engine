"""Core, domain and learned heuristics, exceptions between them, and the hash that pins the set."""
import copy
import json
import random
import warnings

import pytest

from conftest import by_rule
from hpu import HPU, HeuristicError, StoreError
from hpu.rules import DEFAULT_STACK, RULES, RuleStack
from test_equivalence import attempt, random_edit

# A domain fact read straight from the plan: this action starts late enough, or has the slack, to absorb a late predecessor.
BUFFERED = {"id": "A-BUFFERED", "kind": "derive", "target_type": "Action", "params": {"slack": 60},
            "when": [{"let": {"left": "[days_between(get(self, 'due_date'), get(o, 'deadline')) for o in out(self, 'supports')]"}},
                     "left and min(left) >= params.slack"],
            "then": {"fact": "buffer_verified", "value": "True", "because": "{min(left)} days before its goal is due"}}
WHALE = {"id": "W-SCHEDULE", "kind": "evaluate", "target_type": "Action", "salience": 65, "certainty": 0.9,
         "supersedes": ["A-SCHEDULE"], "suppress": True, "requires_facts": ["buffer_verified"],
         "when": [{"edge": "self -depends_on-> ?b"}, "get(b, 'due_date') != None",
                  "days_between(get(self, 'start_date'), get(b, 'due_date')) <= 14"],
         "then": {"level": "warning", "message": "starts up to two weeks before {b} is ready, which its buffer absorbs",
                  "covers": "f.data.upstream == b"}}
REFINE = {**WHALE, "suppress": False}


def stack(*more):
    return RuleStack(DEFAULT_STACK.core, [*DEFAULT_STACK.domain, BUFFERED, *more], DEFAULT_STACK.utility)


def plan(doc, *learned, mode="incremental", **options):
    return HPU.from_document(copy.deepcopy(doc), mode=mode, rules=stack(), heuristics=list(learned), **options)


def late(hpu, days="2027-05-28"):
    """A13 waits for A12; finishing A12 this late breaks A13's start date."""
    return hpu.edit("A12", due_date=days)


def deadline(hpu, date):
    goals = [o for o, _ in hpu.store.out("A13", "supports")]
    return [hpu.edit_objective(o, deadline=date) for o in goals][-1]


# ---- layers ----
def test_the_core_cannot_be_touched(hpu):
    core = [k for k, x in RULES.items() if x.spec["layer"] == 0]
    assert core == ["C-VIOLATED", "C-CONFLICT", "R-OVERALLOCATED"]
    before = hpu.pack_hash
    for rec in ({"id": "C-VIOLATED", "enabled": False}, {"id": "R-OVERALLOCATED", "salience": 1}, {"id": "C-CONFLICT", "when": []}):
        with pytest.raises(HeuristicError, match="core heuristic and cannot be changed"):
            hpu.load_heuristics(rec)
    with pytest.raises(HeuristicError, match="belongs to layer 2"):
        hpu.load_heuristics({**WHALE, "layer": 0})
    with pytest.raises(HeuristicError, match="can be locked"):
        hpu.load_heuristics({"id": "A-OVERDUE", "locked": True})
    assert hpu.pack_hash == before and hpu.engine.rules is RULES and not hpu.history()


def test_a_domain_can_lock_its_own_heuristics(doc):
    locked = RuleStack(DEFAULT_STACK.core, [*DEFAULT_STACK.domain, {"id": "A-OVERDUE", "locked": True}], DEFAULT_STACK.utility)
    hpu = HPU.from_document(doc, rules=locked)
    with pytest.raises(HeuristicError, match="a locked heuristic"):
        hpu.load_heuristics({"id": "A-OVERDUE", "enabled": False})
    with pytest.raises(HeuristicError, match="core heuristic"):
        RuleStack(DEFAULT_STACK.core, [*DEFAULT_STACK.domain, {"id": "C-VIOLATED", "enabled": False}], DEFAULT_STACK.utility)


def test_tuning_keeps_the_layer_and_rewriting_does_not(hpu):
    hpu.load_heuristics([{"id": "A-OVERDUE", "salience": 46}, {"id": "A-SCHEDULE", "when": [*RULES["A-SCHEDULE"].spec["when"], "True"]}])
    assert hpu.engine.rules["A-OVERDUE"].spec["layer"] == 1 and hpu.engine.rules["A-SCHEDULE"].spec["layer"] == 2


def test_parameters_can_be_tuned_by_name(doc):
    hpu = plan(doc)
    fact = lambda: "buffer_verified" in hpu.engine.facts.get("A13", {})
    was = fact()
    hpu.load_heuristics({"id": "A-BUFFERED", "params": {"slack": 100000 if was else -100000}})
    assert fact() != was and hpu.engine.rules["A-BUFFERED"].spec["layer"] == 1
    with pytest.raises(HeuristicError, match="no parameter slak"):
        hpu.load_heuristics({"id": "A-BUFFERED", "params": {"slak": 1}})


# ---- exceptions ----
def test_an_exception_hides_a_finding_only_while_the_deeper_fact_holds(doc):
    hpu = plan(doc, WHALE)
    deadline(hpu, "2028-06-30")
    r = late(hpu)
    assert not by_rule(r, "A13", "A-SCHEDULE") and not by_rule(r, "A13", "W-SCHEDULE") and hpu.store.derived.get("A13", []) == []
    (hidden,) = [f for f in r.suppressed if f["subject"] == "A13"]
    assert hidden["rule"] == "A-SCHEDULE" and hidden["by"] == "W-SCHEDULE" and hidden["basis"][0][0] == "A-BUFFERED"
    assert "Hidden by exceptions" in r.to_text() and r.semantic()["suppressed"]
    r = deadline(hpu, "2027-07-01")  # the buffer is gone: an edit to the goal alone brings the finding back
    assert by_rule(r, "A13", "A-SCHEDULE") and not r.suppressed and "A13:stale" in r.new and hpu.verify()
    r = deadline(hpu, "2028-06-30")
    assert not by_rule(r, "A13", "A-SCHEDULE") and r.suppressed and hpu.verify()


def test_an_exception_can_replace_a_finding_and_keeps_its_reasons(doc):
    hpu = plan(doc, REFINE)
    deadline(hpu, "2028-06-30")
    r = late(hpu)
    (f,) = by_rule(r, "A13", "W-SCHEDULE")
    assert not by_rule(r, "A13", "A-SCHEDULE") and not r.suppressed and f["level"] == "warning"
    assert [t[0] for t in f["trace"]] == ["W-SCHEDULE", "A-BUFFERED", "A-SCHEDULE", "DATE"]


def test_switching_the_deeper_heuristic_off_restores_the_finding(doc):
    hpu = plan(doc, WHALE)
    deadline(hpu, "2028-06-30")
    assert not by_rule(late(hpu), "A13", "A-SCHEDULE")
    assert by_rule(hpu.load_heuristics({"id": "A-BUFFERED", "enabled": False}), "A13", "A-SCHEDULE")
    assert not by_rule(hpu.load_heuristics({"id": "A-BUFFERED", "enabled": True}), "A13", "A-SCHEDULE")


def test_an_exception_says_nothing_without_a_finding_to_cover(doc):
    hpu = plan(doc, {**REFINE, "when": [], "then": {"level": "warning", "message": "x"}})
    assert not [f for f in hpu.status().findings if f["rule"] == "W-SCHEDULE"]


def two_late(hpu):
    """A13 waits for two things: A12 is a little late, A11 is very late."""
    deadline(hpu, "2028-06-30")
    late(hpu)
    if hpu.store.edge("A13", "depends_on", "A11") is None:
        hpu.link_dependency("A13", "A11")
    return hpu.status()


def test_one_exception_does_not_hide_a_second_problem(doc):
    r = two_late(plan(doc, WHALE))
    assert [f["data"]["upstream"] for f in by_rule(r, "A13", "A-SCHEDULE")] == ["A11"]
    vague = copy.deepcopy(WHALE)
    del vague["then"]["covers"]  # it cannot say which of the two it means, so both stay
    r = two_late(plan(doc, vague))
    assert len(by_rule(r, "A13", "A-SCHEDULE")) == 2 and not r.suppressed


def test_a_hidden_finding_no_longer_reaches_dependants(doc):
    plain, whale = plan(doc), plan(doc, WHALE)
    for hpu in (plain, whale):
        deadline(hpu, "2028-06-30")
        late(hpu)
    chain = lambda h: {n for n, fs in h.store.derived.items() for f in fs if any(t[1] == "A13" for t in f["trace"])}
    assert chain(whale) < chain(plain)


LEARNED_FACT = {**BUFFERED, "id": "A-SELF-MADE", "params": {"slack": -99999}, "then": {**BUFFERED["then"], "fact": "looks_fine"}}


@pytest.mark.parametrize("records,match", [
    ([{**WHALE, "salience": 50}], "salience above the 50"),
    ([{**WHALE, "supersedes": ["A-NOPE"]}], "not an evaluate heuristic"),
    ([{**WHALE, "supersedes": ["O-COVERAGE"]}], "not an evaluate heuristic for Action"),
    ([{**WHALE, "target_type": "Resource", "supersedes": ["R-OVERALLOCATED"], "salience": 99, "requires_facts": ["slack"]}], "no heuristic derives"),
    ([{k: v for k, v in WHALE.items() if k != "requires_facts"}], "needs requires_facts"),
    ([{**WHALE, "requires_facts": ["nothing"]}], "no heuristic derives"),
    ([{**WHALE, "requires_facts": ["doubt"]}], "derives it from findings"),
    ([LEARNED_FACT, {**WHALE, "requires_facts": ["looks_fine"]}], "must come from core or domain"),
    ([{**BUFFERED, "when": BUFFERED["when"][:1]}, WHALE], "must come from core or domain"),
    ([WHALE, {**WHALE, "id": "W-2", "supersedes": ["W-SCHEDULE"], "salience": 70}], "itself an exception"),
    ([{**{k: v for k, v in WHALE.items() if k not in ("supersedes", "requires_facts")}}], "suppress needs supersedes")])
def test_bad_exceptions_are_refused_and_the_old_set_stays(doc, records, match):
    hpu = plan(doc)
    before = hpu.pack_hash, json.dumps(hpu.store.derived)
    with pytest.raises(HeuristicError, match=match):
        hpu.load_heuristics(records)
    assert before == (hpu.pack_hash, json.dumps(hpu.store.derived)) and hpu.verify()


def test_the_core_cannot_be_superseded(doc):
    fact = {**BUFFERED, "id": "R-FACT", "target_type": "Resource", "when": [], "params": {}, "then": {"fact": "agreed", "value": "True"}}
    hpu = HPU.from_document(doc, rules=stack(fact))
    with pytest.raises(HeuristicError, match="may not supersede R-OVERALLOCATED"):
        hpu.load_heuristics({**WHALE, "target_type": "Resource", "supersedes": ["R-OVERALLOCATED"], "salience": 99, "requires_facts": ["agreed"],
                             "when": [], "then": {"level": "warning", "message": "x"}})


@pytest.mark.parametrize("whale", [WHALE, REFINE])
def test_incremental_equals_full_with_exceptions(doc, whale):
    """Short runs from a fresh plan: in a long one the random edits soon remove what the exception is about."""
    applied, flips = 0, 0
    for seed in range(12):
        fast, slow = (plan(doc, whale, mode=m) for m in ("incremental", "full"))
        rng, was = random.Random(seed), False
        for h in (fast, slow):
            deadline(h, "2028-06-30")
            late(h)
        for k in range(8):
            if k in (2, 5):
                for h in (fast, slow):
                    deadline(h, "2027-07-01" if k == 2 else "2028-06-30")
            edit = random_edit(rng, fast)
            a, b = attempt(edit, fast), attempt(edit, slow)
            assert a == b and fast.engine.facts == slow.engine.facts and fast.engine.suppressed == slow.engine.suppressed
            applied += isinstance(a, dict)
            now = bool(fast.engine.suppressed) or any(f["rule"] == "W-SCHEDULE" for fs in fast.store.derived.values() for f in fs)
            flips, was = flips + (now != was), now
        assert fast.verify()
    assert applied > 60 and flips > 24  # it came and went at least twice per run


# ---- the hash ----
def test_the_hash_names_what_the_heuristics_do(doc):
    other = {"id": "A-OVERDUE", "salience": 46}
    a, b = plan(doc, WHALE, other), plan(doc, other, WHALE)
    assert a.pack_hash == b.pack_hash != plan(doc, WHALE).pack_hash and len(a.pack_hash) == 64
    assert plan(doc, {**WHALE, "note": "why"}, other).pack_hash == a.pack_hash
    assert plan(doc, {**WHALE, "salience": 65.0}, other).pack_hash == a.pack_hash
    assert plan(doc, {**WHALE, "certainty": 0.91}, other).pack_hash != a.pack_hash
    assert HPU.from_document(doc).pack_hash == DEFAULT_STACK.pack_hash != HPU.from_document(doc, heuristics={"utility": {"edit": 7}}).pack_hash


def test_the_hash_is_on_the_log_and_in_exports(hpu, tmp_path):
    first = hpu.pack_hash
    hpu.edit("A12", due_date="2027-06-10")
    hpu.load_heuristics({"id": "A-SCHEDULE", "enabled": False})
    assert [e["pack_hash"] for e in hpu.history()] == [first, hpu.pack_hash] and first != hpu.pack_hash
    hpu.save(tmp_path / "p.json")
    assert json.loads((tmp_path / "p.json").read_text())["meta"]["pack_hash"] == hpu.pack_hash
    assert HPU.load(tmp_path / "p.json").store.to_document() == hpu.store.to_document()


def test_a_strict_replay_uses_the_heuristics_the_plan_was_saved_with(doc, tmp_path):
    hpu = plan(doc, WHALE)
    deadline(hpu, "2028-06-30")
    late(hpu)
    hpu.save(tmp_path / "p.db")
    again = HPU.load(tmp_path / "p.db", strict_replay=True)
    assert again.pack_hash == hpu.pack_hash == again.pinned and again.status().semantic() == hpu.status().semantic()
    assert again.store.derived == hpu.store.derived and again.engine.facts == hpu.engine.facts and again.save() == []
    r = again.upgrade_rules(stack({"id": "A-OVERDUE", "enabled": False}))
    assert again.custom == [WHALE] and again.pack_hash != hpu.pack_hash and "moved from" in r.summary
    again.save()
    assert HPU.load(tmp_path / "p.db", strict_replay=True).pack_hash == again.pack_hash
    with pytest.raises(StoreError, match="do not give others"):
        HPU.load(tmp_path / "p.db", strict_replay=True, heuristics=[])
    with pytest.raises(StoreError, match="needs the database"):
        hpu.save(tmp_path / "p.json")
        HPU.load(tmp_path / "p.json", strict_replay=True)


def edit_kv(path, change):
    import sqlite3
    con = sqlite3.connect(path)
    kv = dict(con.execute("SELECT k, v FROM kv"))
    new = change(dict(kv))
    con.executemany("DELETE FROM kv WHERE k = ?", [(k,) for k in kv])
    con.executemany("INSERT INTO kv VALUES (?, ?)", new.items())
    con.commit()
    con.close()


def test_a_plan_saved_before_this_loads_and_is_pinned_by_the_next_save(hpu, tmp_path):
    hpu.edit("A12", due_date="2027-06-10")
    hpu.save(tmp_path / "p.db")
    old = json.dumps({"heuristics": [{"id": "C-VIOLATED", "enabled": False}, {"id": "A-OVERDUE", "salience": 46}], "utility": {}})
    edit_kv(tmp_path / "p.db", lambda kv: {**{k: v for k, v in kv.items() if not k.startswith("rule")}, "heuristics": old})
    with pytest.raises(StoreError, match="saved without its heuristics"):
        HPU.load(tmp_path / "p.db", strict_replay=True)
    with pytest.warns(UserWarning, match="C-VIOLATED no longer apply"):
        again = HPU.load(tmp_path / "p.db")
    assert again.pinned is None and again.custom == [{"id": "A-OVERDUE", "salience": 46}] and again.engine.rules["C-VIOLATED"].enabled
    again.save()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert HPU.load(tmp_path / "p.db", strict_replay=True).pack_hash == HPU.load(tmp_path / "p.db").pack_hash == again.pack_hash


def test_names_bound_together_survive_saving(hpu, tmp_path):
    """`a` uses `z`, and stored JSON has its keys sorted."""
    rec = {"id": "X", "kind": "evaluate", "target_type": "Action", "when": [{"let": {"z": "1", "a": "z + 1"}}, {"none": [{"let": {"y": "a", "b": "y"}}, "b > 2"]}],
           "then": {"level": "warning", "message": "{a}"}}
    hpu.load_heuristics(rec)
    hpu.save(tmp_path / "p.db")
    for strict in (False, True):
        again = HPU.load(tmp_path / "p.db", strict_replay=strict)
        assert again.store.derived == hpu.store.derived and again.pack_hash == hpu.pack_hash and again.save() == []


def test_altered_heuristics_are_not_replayed(hpu, tmp_path):
    hpu.save(tmp_path / "p.db")
    edit_kv(tmp_path / "p.db", lambda kv: {k: v.replace('"salience":45', '"salience":44') for k, v in kv.items()})
    with pytest.raises(StoreError, match="altered"):
        HPU.load(tmp_path / "p.db", strict_replay=True)


def test_the_heuristics_are_stored_once_per_set(hpu, tmp_path):
    hpu.save(tmp_path / "p.db")
    batches = []
    storage = hpu.storage
    write = type(storage).write
    try:
        type(storage).write = lambda self, b: (batches.append(b), write(self, b))[1]
        hpu.edit("A12", due_date="2027-06-10")
        hpu.save()
        hpu.load_heuristics({"id": "A-SCHEDULE", "enabled": False})
        hpu.save()
    finally:
        type(storage).write = write
    assert [sum(k.startswith("rules:") for k in b.kv) for b in batches] == [0, 1]
    assert set(hpu.storage.read().kv) >= {f"rules:{DEFAULT_STACK.pack_hash}", f"rules:{hpu.pack_hash}"}
