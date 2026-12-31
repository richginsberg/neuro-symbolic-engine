"""Trying changed heuristics on past plans, in the shadow: no plan and no store is changed.

A candidate has to pass four gates. (a) It is valid, leaves the core alone and runs without an error. (b) Judging step by step gives what judging from
scratch gives. (c) On what is known to be right or wrong it misses no more and raises no more false alarms than the present heuristics.
(d) It stays within a budget of steps and time on every plan."""
from __future__ import annotations

import copy
import datetime as dt
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from ..heuristics import repairs
from ..hif import HeuristicError, render
from ..impact import Engine
from ..interpreter import Reader, RuleStack, read_heuristics
from ..packs.registry import DEFAULT
from ..search import check_weights
from ..store import Op, Store, natural
from .traces import TraceStore, labels

GATES = {"a": "valid, and leaves the core alone", "b": "step by step equals from scratch", "c": "no worse on what is known", "d": "within its budget"}
FEW = 10  # labels below which a result is called thin


class OverBudget(Exception):
    """Not a ValueError, so that nothing in the interpreter mistakes it for a rule's own error."""


@dataclass(frozen=True)
class Limits:
    steps: int = 3_000_000       # calls made while judging one plan once; the same on every machine. Three times what the present set needs, if that is more
    seconds: float = 30.0        # a backstop for what steps do not see
    size: int = 1_000_000        # the longest text or list an expression may build
    probes: int = 40             # edits tried on each plan for gate (b)
    probes_in_all: int = 400     # shared out over many plans, at least 5 each; every plan gets other edits


class Meter:
    """Counts the calls Python makes while it is on, and stops the work when there are too many. A rule cannot loop without making calls."""

    def __init__(self, limits: Limits, most: float | None = None):
        self.limits, self.steps, self.most = limits, 0, limits.steps if most is None else most

    def __enter__(self) -> "Meter":
        self.steps, self._until, self._before = 0, time.monotonic() + self.limits.seconds, sys.getprofile()
        sys.setprofile(self._on)
        return self

    def __exit__(self, *_: Any) -> None:
        sys.setprofile(self._before)

    def _on(self, frame: Any, event: str, arg: Any) -> None:
        if event == "return":
            if type(arg) in (str, list) and len(arg) > self.limits.size:
                raise OverBudget(f"it builds a value of more than {self.limits.size:,} parts")
        elif event == "call" or event == "c_call":
            self.steps += 1
            if self.steps > self.most:
                raise OverBudget(f"it needs more than {self.most:,} steps")
            if not self.steps % 2000 and time.monotonic() > self._until:
                raise OverBudget(f"it needs more than {self.limits.seconds:g} seconds")


@dataclass
class Gate:
    id: str
    passed: bool | None = None   # None: not reached
    why: str = "not reached"

    @property
    def name(self) -> str:
        return GATES[self.id]


@dataclass
class Score:
    real: int = 0                # labelled problems that were real
    caught: int = 0              # and flagged
    unreal: int = 0              # labelled as no problem
    false_alarms: int = 0        # and flagged all the same

    @property
    def recall(self) -> float | None:
        return round(self.caught / self.real, 6) if self.real else None


@dataclass
class EvidenceCard:
    """The result for somebody who has to decide, and has not read any code."""
    title: str
    changes: list[str]
    evidence: list[str]
    cautions: list[str]

    def to_text(self) -> str:
        part = lambda name, lines: [f"\n{name}", *(f"  - {x}" for x in lines)] if lines else []
        return "\n".join([self.title, *part("What it changes", self.changes), *part("Evidence", self.evidence), *part("Keep in mind", self.cautions)])


@dataclass
class BacktestReport:
    candidate: dict[str, Any]
    base_hash: str
    candidate_hash: str | None = None
    gates: dict[str, Gate] = field(default_factory=lambda: {k: Gate(k) for k in GATES})
    snapshots: int = 0
    skipped_snapshots: list[dict[str, str]] = field(default_factory=list)
    before: Score = field(default_factory=Score)
    after: Score = field(default_factory=Score)
    fixed: list[dict[str, Any]] = field(default_factory=list)     # labelled cases that come out right only with the candidate
    broken: list[dict[str, Any]] = field(default_factory=list)    # and only without it
    unlabeled_drift: list[dict[str, Any]] = field(default_factory=list)  # other findings that come or go; nobody has said which is right
    steps: dict[str, int] = field(default_factory=lambda: {"before": 0, "after": 0})  # the most on any one plan
    described: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates.values())

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed, "gates": {k: {**asdict(g), "name": g.name} for k, g in self.gates.items()},
                "before": {**asdict(self.before), "recall": self.before.recall}, "after": {**asdict(self.after), "recall": self.after.recall}}

    def card(self) -> EvidenceCard:
        a, b, known = self.after, self.before, self.after.real + self.after.unreal
        lines = [f"Gate ({k}) {g.name}: {'passed' if g.passed else 'not reached' if g.passed is None else 'FAILED'}" + (f". {g.why}" if g.why and g.passed is not None else "")
                 for k, g in self.gates.items()]
        if self.snapshots:
            lines.append(f"Tried on {_many(self.snapshots, 'past plan')}, with {_many(known, 'finding')} known to be right or wrong")
        if a.real:
            lines.append(f"Real problems found: {a.caught} of {a.real}, was {b.caught}")
        if a.unreal:
            lines.append(f"False alarms: {a.false_alarms} of {a.unreal}, was {b.false_alarms}")
        lines += [f"Now {'found' if x['real'] else 'no longer a false alarm'}: {x['subject']} {x['level']}" for x in self.fixed[:5]]
        lines += [f"Now {'MISSED' if x['real'] else 'a FALSE ALARM'}: {x['subject']} {x['level']}" for x in self.broken[:5]]
        cautions = []
        if self.snapshots and known < FEW:
            cautions.append(f"Only {_many(known, 'finding')} could be checked, which is too few to be sure of anything")
        if self.unlabeled_drift:
            some = ", ".join(f"{x['subject']} {x['level']} {x['change']}" for x in self.unlabeled_drift[:3])
            cautions.append(f"{_many(len(self.unlabeled_drift), 'other finding')} would come or go, and nobody has said which is right: {some}" + (" and more" if len(self.unlabeled_drift) > 3 else ""))
        if self.skipped_snapshots:
            cautions.append(f"{_many(len(self.skipped_snapshots), 'past plan')} could not be used: {self.skipped_snapshots[0]['why']}")
        return EvidenceCard("This change passed every check" if self.passed else "This change did NOT pass", self.described or ["nothing"], lines, cautions)

    def to_text(self) -> str:
        return self.card().to_text()


def _many(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 's'}"


Flags = set[tuple[str, str]]


class ShadowBacktester:
    """`base` is the set in force, with what the workspace has learned; a candidate is laid over it just as `HPU.load_heuristics` would."""

    def __init__(self, traces: TraceStore, base: RuleStack | None = None, limits: Limits = Limits()):
        if base is None:
            from ..packs.registry import default_context
            base = default_context().stack
        self.traces, self.base, self.limits = traces, base, limits

    def lay(self, candidate: Any) -> tuple[RuleStack, dict[str, Any]]:
        """The rule set with the candidate in it. Raises HeuristicError if it may not be."""
        from ..api import check_merge
        doc = read_heuristics(candidate)
        utility = check_merge(self.base.learned_utility, doc["utility"], self.base.utility)
        check_weights(utility, self.base.utility)
        return self.base.learn(self.base.learned + doc["heuristics"], utility), doc

    def run(self, candidate: Any) -> BacktestReport:
        report = BacktestReport({}, self.base.pack_hash)
        gates = report.gates

        def fail(gate: str, why: str) -> BacktestReport:
            gates[gate] = Gate(gate, False, why)
            return report
        try:
            stack, report.candidate = self.lay(candidate)
            report.candidate_hash = stack.pack_hash
        except (HeuristicError, RecursionError) as err:
            return fail("a", str(err))
        report.described = describe(self.base, stack, report.candidate)
        records = self.traces.records()
        known = labels(records)
        names = list(dict.fromkeys([r.snapshot for r in records if r.snapshot]))
        if self.traces.damaged:
            report.skipped_snapshots.append({"snapshot": "", "why": f"{_many(self.traces.damaged, 'record')} could not be read"})
        types = {stack.rules[r["id"]].node_type for r in report.candidate["heuristics"]}
        fixes = {r["id"]: stack.rules[r["id"]] for r in report.candidate["heuristics"] if stack.rules[r["id"]].kind == "repair"}
        judges = [r for r in report.candidate["heuristics"] if r["id"] not in fixes]  # what can change a finding
        probed, share = 0, min(self.limits.probes, max(5, self.limits.probes_in_all // max(1, len(names)))) if types else 0
        for turn, name in enumerate(names):
            store, why = self._open(name)
            if store is None:
                report.skipped_snapshots.append({"snapshot": name, "why": why})
                continue
            meter = Meter(self.limits, math.inf)
            try:
                with meter:
                    old = Engine(store, self.base.rules)
                    old.run(full=True)
            except (HeuristicError, OverBudget, RecursionError) as err:
                report.skipped_snapshots.append({"snapshot": name, "why": f"the present heuristics cannot judge it: {err}"})
                continue
            report.steps["before"] = max(report.steps["before"], meter.steps)
            was, most = flags(store), max(self.limits.steps, 3 * meter.steps)
            meter = Meter(self.limits, most)
            try:
                with meter:
                    new = Engine(store, stack.rules)
                    new.run(full=True)
                report.steps["after"] = max(report.steps["after"], meter.steps)
                now = flags(store)
                with meter:
                    self._repair(store, new, fixes)
                tried, wrong = self._probe(store, new, types, most, share, turn)
            except OverBudget as err:
                return fail("d", f"{err} on plan {name[:12]}")
            except (HeuristicError, RecursionError) as err:
                return fail("a", f"it fails on plan {name[:12]}: {err}")
            if wrong:
                return fail("b", f"{wrong} on plan {name[:12]}")
            probed += tried
            report.snapshots += 1
            self._compare(report, name, store, was, now, known.get(name, {}))
        if not report.snapshots:
            return fail("c", "there is no past plan to try it on")
        gates["a"] = Gate("a", True, "")
        gates["b"] = Gate("b", True, f"{_many(probed, 'edit')} tried" if types else "the heuristics are the same")
        gates["d"] = Gate("d", True, f"{report.steps['after']:,} steps at most, was {report.steps['before']:,}")
        a, b = report.after, report.before
        worse = [w for w, is_so in ((f"it finds {a.caught} of {a.real} real problems, was {b.caught}", a.caught < b.caught),
                                    (f"it raises {a.false_alarms} false alarms, was {b.false_alarms}", a.false_alarms > b.false_alarms)) if is_so]
        if not a.real + a.unreal and judges:
            return fail("c", "no finding on these plans is known to be right or wrong, so nothing can be said")
        gates["c"] = Gate("c", not worse, "; ".join(worse) or ("" if judges else "only repairs or what they cost change, so no finding does"))
        return report

    def _open(self, name: str) -> tuple[Store | None, str]:
        doc = self.traces.document(name)
        if doc is None:
            return None, "the copy of the plan is missing or damaged"
        ctx = self.base.ctx
        try:
            packs = doc["meta"].get("packs") or [DEFAULT]
            if list(packs) != list(ctx.names):
                return None, f"it uses {' and '.join(map(str, packs))}, not {' and '.join(ctx.names)}"
            store = Store(ctx)
            store.load_document(doc)
            return store, ""
        except (ValueError, KeyError, TypeError, AttributeError) as err:
            return None, f"the plan cannot be opened: {err}"

    def _compare(self, report: BacktestReport, name: str, store: Store, was: Flags, now: Flags, known: dict[tuple[str, str], bool]) -> None:
        for key, real in known.items():
            if key[0] not in store:
                continue
            for score, there in ((report.before, key in was), (report.after, key in now)):
                score.real += real
                score.caught += real and there
                score.unreal += not real
                score.false_alarms += there and not real
            if (key in was) != (key in now):
                (report.fixed if (key in now) == real else report.broken).append({"snapshot": name, "subject": key[0], "level": key[1], "real": real})
        for key in sorted(was ^ now, key=lambda k: (natural(k[0]), k[1])):
            if key not in known:
                report.unlabeled_drift.append({"snapshot": name, "subject": key[0], "level": key[1], "change": "appears" if key in now else "goes away"})

    def _repair(self, store: Store, engine: Engine, fixes: dict[str, Any]) -> None:
        """Judging a plan never runs a repair, so do that here: it must not fail on anything that is flagged."""
        if fixes:
            repairs(fixes, Reader(store, store.derived, engine.facts), sorted(store.derived, key=natural), store.next_id)

    # ---- gate (b) ----
    def _probe(self, store: Store, engine: Engine, types: set[str], most: int, share: int, turn: int) -> tuple[int, str]:
        """Edit the plan here and there, and undo it. (edits tried, what went wrong)."""
        tried, start = 0, state(store, engine)
        for ops in probes(store, engine, types, share, turn):
            try:
                delta = store.execute(ops)
            except (ValueError, TypeError):
                continue
            try:
                with Meter(self.limits, most):
                    engine.run(delta["keys"])
                kept = state(store, engine)
                fresh = Engine(store, engine.rules)
                fresh.run(full=True)  # what the edit reaches has just been judged within the budget, and the rest before it
            except HeuristicError:
                if not self._base_fails(store):
                    raise
                store.revert(delta["before"])  # the present heuristics cannot judge this edit either, so it says nothing about the candidate
                engine.run(full=True)
                continue
            tried += 1
            if kept != state(store, fresh):
                return tried, f"judging again only what changed gives another answer after '{ops[0]}'"
            undo = store.revert(delta["before"])
            engine.run(undo["keys"])
            if state(store, engine) != start:
                return tried, f"undoing '{ops[0]}' does not bring the old answer back"
        return tried, ""

    def _base_fails(self, store: Store) -> bool:
        try:
            with Meter(self.limits, math.inf):
                Engine(store, self.base.rules).run(full=True)
        except (HeuristicError, OverBudget):
            return True
        return False


def flags(store: Store) -> Flags:
    return {(n, f["level"]) for n, fs in store.derived.items() for f in fs}


def state(store: Store, engine: Engine) -> tuple:
    return copy.deepcopy((store.derived, engine.facts, engine.suppressed))


def probes(store: Store, engine: Engine, types: set[str], most: int, turn: int = 0) -> list[list[Op]]:
    """Edits to try: half on what the changed heuristics looked at, half spread over the whole plan, in case a primitive looks at more than it says."""
    near = {k for n in engine.reads if n in store and store.node(n)["type"] in types for k in engine.reads[n]}
    nodes = store.ids()
    everything = [k for n in nodes for k in (("f", n, "retired"), *(("f", n, f) for f in sorted(store.node(n)["fields"])))]
    everything += [("o", n, e) for n in nodes for e in store.ctx.edge_types if store.out(n, e)] + [("m", "as_of")]
    order = lambda k: (k[0], *map(natural, k[1:]))
    half = most // 2
    chosen = dict.fromkeys(_spread([e for k in sorted(near, key=order) if (e := _edit(store, k))], half, turn))
    rest = [e for k in everything if (e := _edit(store, k)) and e not in chosen]
    chosen |= dict.fromkeys(_spread(rest, most - len(chosen), turn))
    return [[Op(op, i, t, d, dict(v))] for op, i, t, d, v in chosen]


def _spread(items: Iterable[Any], most: int, turn: int = 0) -> list[Any]:
    """Evenly over the list, starting one further on each turn."""
    items = list(items)
    return [items[(k * len(items) // most + turn) % len(items)] for k in range(most)] if len(items) > most else items


def _edit(store: Store, key: tuple) -> tuple | None:
    """A small edit of what a fact key stands for, as a hashable op."""
    make = lambda op, i, t="", d="", **v: (op, i, t, d, tuple(v.items()))
    if key[0] == "m":
        old = store.meta.get(key[1])
        return make("set_meta", key[1], value=_later(old)) if old else None
    if key[0] in ("t", "d", "x") or key[1] not in store or store.node(key[1])["retired"]:
        return None
    if key[0] in ("o", "i"):
        ends = (store.out if key[0] == "o" else store.inn)(key[1], key[2])
        if not ends:
            return None
        src, dst = (key[1], ends[0][0]) if key[0] == "o" else (ends[0][0], key[1])
        return make("remove_edge", src, key[2], dst)
    if key[2] == "retired":
        return make("retire", key[1])
    old = store.node(key[1])["fields"].get(key[2])
    if isinstance(old, bool):
        return make("set", key[1], **{key[2]: not old})
    if isinstance(old, (int, float)):
        return make("set", key[1], **{key[2]: old * 2 or 1})
    return make("set", key[1], **{key[2]: new}) if isinstance(old, str) and (new := _later(old)) else None


def _later(date: str) -> str | None:
    try:
        return (dt.date.fromisoformat(date) + dt.timedelta(days=45)).isoformat()
    except (ValueError, OverflowError):
        return None


def describe(base: RuleStack, stack: RuleStack, candidate: dict[str, Any]) -> list[str]:
    """What the candidate does to each heuristic and weight."""
    out = []
    for name in dict.fromkeys(r["id"] for r in candidate["heuristics"]):
        old, new = base.rules.get(name), stack.rules[name]
        if old is None:
            out.append("adds " + render(new.spec))
            continue
        for k in [k for k in new.spec if k not in ("layer", "note") and new.spec[k] != old.spec.get(k)]:
            a, b = old.spec.get(k), new.spec[k]
            if k == "params":
                out += [f"{name}: {p} from {a.get(p)} to {v}" for p, v in b.items() if a.get(p) != v]
            elif isinstance(b, (bool, int, float)):
                out.append(f"{name}: {k} from {a} to {b}")
            else:
                out.append(f"{name}: rewrites '{k}'")
    flat = lambda w: {**{k: v for k, v in w.items() if k != "unresolved"}, **{f"unresolved {k}": v for k, v in w.get("unresolved", {}).items()}}
    was, now = (flat(check_weights(s.learned_utility, s.utility)) for s in (base, stack))
    return out + [f"what a repair costs: {k.replace('_', ' ')} from {was[k]} to {now[k]}" for k in now if was[k] != now[k]]


__all__ = ["BacktestReport", "EvidenceCard", "Limits", "OverBudget", "ShadowBacktester"]
