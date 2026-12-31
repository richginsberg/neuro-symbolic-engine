"""Tuning numbers that heuristics already have: how certain they are, their named thresholds, and what repairs cost.

It runs offline over recorded traces, writes no rules and applies nothing: the result is a set of patches to put through `hpu backtest`, which `calibrate`
does by itself. Every number stays close to where it was, moves a limited way per cycle, and stays put when fewer than `min_samples` cases bear on it.

Two losses are made smaller. For certainties and thresholds: the squared distance between how sure the engine was of a problem and whether it was real.
For costs: how unlikely it made the repair that people chose among those they were offered. There is no randomness, so the same traces give the same bytes."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

from ..hif import HeuristicError
from ..impact import Engine
from ..interpreter import RuleStack, is_fixed, overlay
from ..search import Evaluator, check_weights
from ..store import Change, Op, Store, canonical
from .backtest import BacktestReport, ShadowBacktester
from .traces import TraceStore, labels


@dataclass(frozen=True)
class CalibrationConfig:
    min_samples: int = 10        # fewer cases than this say nothing
    max_delta: float = 0.2       # how far a certainty may move in one cycle; thresholds and costs, as a share of what they are
    lowest: float = 0.1          # certainties stay between this and 1
    pull: float = 0.25           # what a move of max_delta costs, in units of the loss: the larger, the closer things stay to where they were
    temperature: float = 5.0     # points of utility that make a plan e times as likely to be chosen


@dataclass
class Tuned:
    what: str                    # such as 'A-OVERDUE certainty', 'C-STRAIN params.full' or 'costs edit'
    before: float
    after: float
    samples: int                 # cases that bear on it


@dataclass
class Calibration:
    bundle: dict[str, Any] = field(default_factory=lambda: {"heuristics": [], "utility": {}})
    tuned: list[Tuned] = field(default_factory=list)
    samples: dict[str, int] = field(default_factory=lambda: {"labels": 0, "choices": 0})
    loss: dict[str, list[float]] = field(default_factory=dict)  # name -> [before, after], both on the cases it was tuned on
    notes: list[str] = field(default_factory=list)
    report: BacktestReport | None = None

    @property
    def changes(self) -> bool:
        return bool(self.tuned)

    def to_json(self) -> str:
        """The bundle as a heuristics file."""
        return json.dumps(self.bundle, indent=1, sort_keys=True, ensure_ascii=False) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {**{k: v for k, v in asdict(self).items() if k != "report"}, "report": self.report.to_dict() if self.report else None}

    def to_text(self) -> str:
        lines = [f"Looked at {self.samples['labels']} findings known to be right or wrong, and {self.samples['choices']} choices between repairs"]
        lines += [f"  {t.what}: {t.before:g} -> {t.after:g}  ({t.samples} cases)" for t in self.tuned] or ["Nothing to change."]
        lines += [f"  fit of {k}: {a:g} -> {b:g} (lower is better, and it was tuned on these same cases)" for k, (a, b) in self.loss.items()]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines) + (f"\n\n{self.report.to_text()}" if self.report else "")


class Tier1Calibrator:
    def __init__(self, traces: TraceStore, base: RuleStack | None = None, config: CalibrationConfig = CalibrationConfig()):
        self.tester = ShadowBacktester(traces, base)
        self.traces, self.base, self.config = traces, self.tester.base, config

    def calibrate(self, check: bool = True) -> Calibration:
        """With `check`, the result has been through the backtest: see its `report`."""
        out = Calibration()
        self._rules(out)
        self._costs(out)
        if out.changes and check:
            out.report = self.tester.run(out.bundle)
        return out

    # ---- certainties and thresholds ----
    def _rules(self, out: Calibration) -> None:
        c, plans = self.config, []
        for name, known in sorted(labels(self.traces.records()).items()):
            store, _ = self.tester._open(name)
            known = {k: v for k, v in known.items() if store is not None and k[0] in store}
            if known:
                try:
                    plans.append(_Plan(store, self.base, known))
                except HeuristicError:
                    continue
        n = out.samples["labels"] = sum(len(p.known) for p in plans)
        if n < c.min_samples:
            out.notes.append(f"certainties and thresholds are left alone: {n} known findings, and {c.min_samples} are needed")
            return
        now: dict[tuple[str, str], float] = {}
        knobs = list(self._knobs({r for p in plans for r in p.at_work()}))
        bearing: dict[tuple[str, str], int] = {}

        def loss(key: tuple[str, str] | None = None, value: float = 0.0) -> float:
            """With one number changed. The plans stay as they are then, until the next call."""
            values = {**now, **({key: value} if key else {})}
            rules = overlay(self.base.rules, _patches(self.base, values), ctx=self.base.ctx) if values else self.base.rules
            early = {k: x.early for k, x in self.base.rules.items()}  # numbers never change which facts are needed first
            rules = {k: _early(x, early[k]) for k, x in rules.items()}
            try:
                fit = math.fsum(p.loss(rules) for p in plans)
            except HeuristicError:  # a threshold that makes no sense
                return math.inf
            return fit + c.pull * math.fsum((((v - k.was) / k.reach) ** 2) for k in knobs if (v := values.get(k.key)) is not None)
        first = loss()
        for k in list(knobs):
            start = [p.said() for p in plans]
            felt: set[tuple[int, tuple]] = set()
            for v in sorted({k.low, k.high} - {k.was}):
                if loss(k.key, v) < math.inf:
                    felt |= {(i, key) for i, p in enumerate(plans) for key, x in p.said().items() if x != start[i][key]}
            loss()
            # A threshold is a line between cases: those far from it bear on it too, though moving it a little does not change them.
            near = felt if k.key[1] == "certainty" else {(i, key) for i, p in enumerate(plans) for key in p.known if p.concerns(self.base.rules[k.key[0]], key)}
            if felt and len(near | felt) >= c.min_samples:
                bearing[k.key] = len(near | felt)
            else:
                knobs.remove(k)
        best = _descend(knobs, now, loss, first)
        for k in knobs:
            if now.get(k.key, k.was) != k.was:
                out.tuned.append(Tuned(f"{k.key[0]} {k.key[1]}", k.was, now[k.key], bearing[k.key]))
        moved = {t: v for t, v in now.items() if any(k.key == t and v != k.was for k in knobs)}
        out.bundle["heuristics"] = _patches(self.base, moved)
        if moved:
            out.loss["findings"] = [round(first, 6), round(best, 6)]

    def _knobs(self, at_work: set[str]) -> Iterable["_Knob"]:
        c = self.config
        for name in sorted(at_work):
            x = self.base.rules[name]
            if is_fixed(x) or x.kind == "repair":
                continue
            was = x.spec["certainty"]
            if c.lowest <= was <= 1:
                yield _Knob((name, "certainty"), was, max(c.lowest, round(was - c.max_delta, 6)), min(1.0, round(was + c.max_delta, 6)), c.max_delta)
        for name, x in sorted(self.base.rules.items()):  # a threshold can keep a heuristic silent, so these need not have been at work
            if is_fixed(x) or x.kind == "repair" or not x.enabled:
                continue
            for p, was in sorted(x.spec.get("params", {}).items()):
                reach = abs(was) * c.max_delta
                if isinstance(was, int):
                    reach = math.floor(reach)
                if reach:
                    yield _Knob((name, f"params.{p}"), was, was - reach, was + reach, reach)

    # ---- what repairs cost ----
    def _costs(self, out: Calibration) -> None:
        c = self.config
        choices = list(self._choices())
        n = out.samples["choices"] = len(choices)
        if n < c.min_samples:
            out.notes.append(f"the costs of repairs are left alone: {n} choices between several repairs, and {c.min_samples} are needed")
            return
        base = _flat(check_weights(self.base.learned_utility, self.base.utility))
        now: dict[tuple[str, str], float] = {}

        def loss(key: tuple[str, str] | None = None, value: float = 0.0) -> float:
            w = {**base, **{k[1]: v for k, v in now.items()}, **({key[1]: value} if key else {})}
            total = 0.0
            for chosen, offered in choices:
                costs = [math.fsum(f[k] * w[k] for k in f) / c.temperature for f in offered]
                low = min(costs)
                total += costs[chosen] - low + math.log(math.fsum(math.exp(low - x) for x in costs))
            return total + c.pull * math.fsum(((w[k] - v) / (v * c.max_delta)) ** 2 for k, v in base.items() if v)
        knobs = []
        for k, was in sorted(base.items()):
            bears = sum(1 for _, offered in choices if len({f[k] for f in offered}) > 1)
            if was and bears >= c.min_samples:
                knobs.append((_Knob(("costs", k), was, was * (1 - c.max_delta), was * (1 + c.max_delta), was * c.max_delta), bears))
        first = loss()
        best = _descend([k for k, _ in knobs], now, loss, first)
        moved = {}
        for k, bears in knobs:
            if (v := now.get(k.key, k.was)) != k.was:
                out.tuned.append(Tuned(f"costs {k.key[1]}", k.was, v, bears))
                moved[k.key[1]] = v
        if moved:
            out.bundle["utility"] = {**{k: v for k, v in moved.items() if not k.startswith("unresolved.")},
                                     **({"unresolved": lv} if (lv := {k.split(".")[1]: v for k, v in moved.items() if k.startswith("unresolved.")}) else {})}
            check_weights(out.bundle["utility"], self.base.utility)
            out.loss["choices"] = [round(first, 6), round(best, 6)]
            out.notes.append("people see the best-rated repair first and may take it for that reason, so choices favour the costs they were made under")

    def _choices(self) -> Iterable[tuple[int, list[dict[str, float]]]]:
        """(which was chosen, what each offered plan costs per unit of each weight), without choices that were undone later."""
        offers: dict[tuple, dict] = {}
        records = self.traces.traces("repair", "proposal", "rollback")
        ops = lambda r: canonical(r.data.get("ops"))
        undone = {(r.data.get("change_id"), ops(r)) for r in records if r.kind == "rollback"}
        for r in records:
            if r.kind == "repair":
                offers[(r.snapshot, r.pack_hash)] = r.data
            elif r.kind == "proposal" and (r.data.get("change_id"), ops(r)) not in undone and (offer := offers.get((r.snapshot, r.pack_hash))):
                plans = offer.get("plans", [])
                chosen = [i for i, p in enumerate(plans) if canonical(p["ops"]) == ops(r)]
                if len(chosen) == 1 and len(plans) > 1 and (costs := self._features(r.snapshot, offer)):
                    yield chosen[0], costs

    def _features(self, name: str, offer: dict[str, Any]) -> list[dict[str, float]] | None:
        """None when the plan cannot be opened, or the costs do not add up to what was shown: the heuristics or costs were others then."""
        from ..api import HPU
        store, _ = self.tester._open(name)
        if store is None:
            return None
        try:
            hpu = HPU(store, rules=self.base)
            price = (store.ctx.packs[0].evaluator or Evaluator)(hpu, set(offer["problems"]))
            real, out = price.w, []
            zero = {k: {x: 0 for x in v} if isinstance(v, dict) else 0 for k, v in real.items()}
            for plan in offer["plans"]:
                per: dict[str, float] = {}

                def probe(delta: dict, _: Any) -> None:
                    for k in _flat(real):
                        a, _, b = k.partition(".")
                        price.w = {**zero, a: {**zero[a], b: 1} if b else 1}
                        per[k] = math.fsum(price.breakdown(delta, len(plan["heuristics"]), plan["assumptions"])[0].values())
                hpu.preview(Change("", [Op(**o) for o in plan["ops"]]), probe)
                price.w = real
                if not per or abs(100 - math.fsum(per[k] * w for k, w in _flat(real).items()) - plan["utility"]) > 0.5:
                    return None
                out.append(per)
            return out
        except (ValueError, KeyError, TypeError):
            return None


@dataclass(frozen=True)
class _Knob:
    key: tuple[str, str]         # (heuristic, 'certainty' or 'params.NAME'), or ('costs', weight)
    was: float
    low: float
    high: float
    reach: float


class _Plan:
    """One past plan, kept judged. A change of numbers re-judges only the nodes it can matter to, and what follows from them."""

    def __init__(self, store: Store, base: RuleStack, known: dict[tuple[str, str], bool]):
        self.store, self.known, self.engine = store, known, Engine(store, base.rules)
        self.engine.run(full=True)
        self.expects = next((p.outcome_evaluator for p in store.ctx.packs if p.outcome_evaluator), None)

    def at_work(self) -> set[str]:
        """Heuristics that said something here."""
        return {f["rule"] for fs in self.store.derived.values() for f in fs} | {f["by"] for fs in self.engine.suppressed.values() for f in fs} | {
            i["rule"] for facts in self.engine.facts.values() for v in facts.values() for i in v["from"]}

    def where(self, rule: str) -> set[str]:
        """Nodes that the heuristic says something about now."""
        e = self.engine
        return {n for n, fs in self.store.derived.items() if any(f["rule"] == rule for f in fs)} | {
            n for n, fs in e.suppressed.items() if any(rule in (f["rule"], f["by"]) for f in fs)} | {
            n for n, facts in e.facts.items() if any(i["rule"] == rule for v in facts.values() for i in v["from"])}

    def concerns(self, rule: Any, key: tuple[str, str]) -> bool:
        if self.store.node(key[0])["type"] != rule.node_type:
            return False
        then = rule.spec["then"] if isinstance(rule.spec["then"], list) else [rule.spec["then"]]
        return any("level" not in b or "{" in b["level"] or b["level"] == key[1] for b in then)

    def said(self) -> dict[tuple[str, str], tuple[float, float | None]]:
        """How sure the engine is of each labelled problem: by its findings, and by the pack's graded facts if it has any."""
        return {(n, level): (max((f["confidence"] for f in self.store.derived.get(n, []) if f["level"] == level), default=0.0),
                             self.expects(self.store, self.engine.facts, n, level) if self.expects else None) for n, level in sorted(self.known)}

    def loss(self, rules: dict[str, Any]) -> float:
        old, nodes = self.engine.rules, set()
        for k, x in rules.items():
            if x.spec is not old[k].spec and x.spec != old[k].spec:
                # Another certainty matters only where the heuristic speaks; another threshold may make it speak elsewhere.
                nodes.update(self.where(k) if x.spec.get("params") == old[k].spec.get("params") else self.store.ids(x.node_type))
        self.engine.rules = rules
        try:
            self.engine.run([("f", n, "") for n in sorted(nodes)])
        except HeuristicError:
            self.engine.rules = old
            self.engine.run(full=True)
            raise
        return math.fsum((p - self.known[k]) ** 2 for k, both in self.said().items() for p in both if p is not None)


def _descend(knobs: list[_Knob], now: dict[tuple[str, str], float], loss: Callable[..., float], best: float) -> float:
    """One number at a time, in steps that get smaller, until a round changes nothing. Ties keep the present value."""
    for share in (0.5, 0.2, 0.05):
        for _ in range(4):
            moved = False
            for k in knobs:
                whole = isinstance(k.was, int) and k.key[1].startswith("params.")
                step = max(1, round(k.reach * share)) if whole else k.reach * share
                at = now.get(k.key, k.was)
                for v in (at - step, at + step):
                    v = min(k.high, max(k.low, v if whole else round(v, 4)))
                    if v != at and (new := loss(k.key, v)) < best - 1e-9:
                        best, at, moved = new, v, True
                        now[k.key] = v
            if not moved:
                break
    loss()
    return best


def _early(rule: Any, early: bool) -> Any:
    from dataclasses import replace
    return rule if rule.early == early else replace(rule, early=early)


def _patches(base: RuleStack, values: dict[tuple[str, str], float]) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for (name, what), v in sorted(values.items()):
        rec = out.setdefault(name, {"id": name})
        if what == "certainty":
            rec["certainty"] = v
        else:
            rec.setdefault("params", {})[what.partition(".")[2]] = v
    return [out[k] for k in sorted(out)]


def _flat(w: dict[str, Any]) -> dict[str, float]:
    return {**{k: v for k, v in w.items() if k != "unresolved"}, **{f"unresolved.{k}": v for k, v in w["unresolved"].items()}}
