"""Bounded trade-off search: ranked repair plans of one to three moves.

The moves are not defined here. They are the `repair` instructions that match whatever state the
search has reached. `HPU.preview` applies a candidate, lets `probe` score it and collect the
next moves, and undoes it, so the plan is never left changed.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from . import expr
from .heuristics import Proposal, Verdict, repairs
from .impact import problem_keys
from .rules import HARD, UTILITY, HeuristicError, consumers, num, progress
from .store import Change, canonical, natural

if TYPE_CHECKING:
    from .api import HPU


def check_weights(given: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    """`base` with `given` laid over it. Unknown names and bad numbers are refused."""
    base = UTILITY if base is None else base
    good = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
    levels = given.get("unresolved", {})
    unknown = (set(given) - set(UTILITY)) | (set(levels) - set(UTILITY["unresolved"]))
    values = [v for k, v in given.items() if k != "unresolved"] + list(levels.values())
    if unknown or not all(map(good, values)):
        raise HeuristicError(f"bad utility weights: {', '.join(sorted(unknown)) or 'must be numbers >= 0'}")
    return {**base, **given, "unresolved": {**base["unresolved"], **levels}}


class UtilityFunction:
    """100 minus what a state costs. `breakdown` keeps every component, so a ranking can be argued with."""

    def __init__(self, hpu: "HPU", focus: set[str], weights: dict[str, Any] | None = None):
        self.hpu, self.w = hpu, check_weights(weights or {}, hpu.utility)
        self.focus = {label.rpartition(":")[0] for label in focus}
        self.objectives = hpu.store.ids("Objective")
        self.start_risk = {o: self._risk(o) for o in self.objectives}
        self.reader = hpu.reader()
        # A budget inside a larger one is left out: its spending already counts there.
        self.start_use = {r: self._use(r) for r in hpu.store.ids("Resource")
                          if hpu.store.node(r)["fields"]["type"] == "budget" and not hpu.store.out(r, "part_of")}

    def _risk(self, o: str) -> float:
        fact = self.hpu.engine.facts.get(o, {}).get("risk")
        return fact["value"] if fact else 0.0

    def _use(self, res: str) -> float:
        return sum(q for _, q in consumers(self.reader, res))

    def _weight(self, n: str) -> float:
        node = self.hpu.store.node(n)
        return 1 / math.sqrt(node["fields"]["priority"]) if node["type"] == "Objective" else 1.0

    def _cuts(self, delta: dict) -> list[float]:
        """For each action that goes on with less money, the share it loses. A cut assumes the action still delivers what it
        did: at half the money each dollar must do twice as much, at a tenth ten times. s / (1 - s) is that extra."""
        store, money = self.hpu.store, {}
        for key in sorted(delta["before"]["edges"]):
            a, kind, r = key.split("|")
            if kind != "consumes" or store.node(r)["fields"]["type"] != "budget" or store.node(a)["retired"]:
                continue
            was, now = money.get(a, (0, 0))  # over all budgets, so that moving money from one to another is no cut
            old, new = delta["before"]["edges"][key] or {}, delta["after"]["edges"][key] or {}
            money[a] = was + old.get("amount", 0), now + new.get("amount", 0)
        return [min(0.99, 1 - now / was) for was, now in money.values() if now < was]

    def breakdown(self, delta: dict, moves: int, assumptions: int) -> tuple[dict[str, float], bool]:
        """(cost per component, does it give up a goal, a limit or work). The second does not depend on
        the weights: a concession is still one when it is priced at zero."""
        w, store = self.w, self.hpu.store
        cost = dict.fromkeys(("unresolved findings", "goal changed", "target loosened", "deadline slip", "limits raised",
                              "work dropped", "budget cut", "risk to other objectives", "budget used", "edits", "assumptions"), 0.0)
        gave_up = False
        worst: dict[tuple[str, str], float] = {}
        for n, found in store.derived.items():
            for f in found:
                key = (n, f["level"])
                worst[key] = max(worst.get(key, 0), w["unresolved"][f["level"]] * self._weight(n)
                                 * f["confidence"] * (0.5 + 0.5 * f["degree"]))
        cost["unresolved findings"] = math.fsum(worst[k] for k in sorted(worst))
        for n, old in delta["before"]["nodes"].items():
            new = delta["after"]["nodes"][n]
            if old is None or new is None or old == new:
                continue
            a, b = old["fields"], new["fields"]
            if old["type"] == "Objective":
                target, slip = loosened(self.reader, n, a, b), max(0, _months(a["deadline"], b["deadline"]))
                dropped = new["retired"] or (a["status"] == "active" != b["status"])
                if target or slip or dropped or b["priority"] > a["priority"]:
                    gave_up = True
                    cost["goal changed"] += w["goal_changed"] * self._weight(n)
                cost["target loosened"] += w["target_loosened"] * (1 if dropped else target) * self._weight(n)
                cost["deadline slip"] += w["deadline_month"] * slip * self._weight(n)
            elif old["type"] == "Resource" and b["capacity"] > a["capacity"]:
                gave_up = True
                cost["limits raised"] += w["limit_raised"] + w["limit_raised_share"] * (b["capacity"] / max(a["capacity"], 1e-9) - 1)
            elif old["type"] == "Constraint" and (a["expression"], a["severity"]) != (b["expression"], b["severity"]) or \
                    old["type"] == "Constraint" and new["retired"]:
                gave_up = True
                x, y = expr.parse(a["expression"]), expr.parse(b["expression"])
                numeric = isinstance(x.right, float) and isinstance(y.right, float) and x.left == y.left and x.right
                cost["limits raised"] += w["limit_raised"] + w["limit_raised_share"] * (abs(y.right / x.right - 1) if numeric else 1)
            elif old["type"] == "Action" and (new["retired"] or b.get("candidate") and not a.get("candidate")):
                gave_up = True
                cost["work dropped"] += w["work_dropped"]
        cuts = self._cuts(delta)
        cost["budget cut"] = w["budget_cut"] * math.fsum(s / (1 - s) for s in cuts)
        gave_up = gave_up or any(s > 0.5 + 1e-9 for s in cuts)  # with most of its money gone, it is hardly the same work
        for o in self.objectives:
            if o not in self.focus and (rise := self._risk(o) - self.start_risk[o]) > 1e-9:
                cost["risk to other objectives"] += w["risk_moved"] * rise * self._weight(o)
        for r, before in self.start_use.items():
            cost["budget used"] += w["budget_used"] * max(0, self._use(r) - before) / max(store.node(r)["fields"]["capacity"], 1e-9)
        cost["edits"], cost["assumptions"] = w["edit"] * moves, w["assumption"] * assumptions
        return {k: round(v, 4) for k, v in cost.items()}, gave_up


def _months(a: str, b: str) -> float:
    from .rules import days_between
    return days_between(a, b) / 30


def loosened(reader, o: str, old: dict, new: dict) -> float:
    """Share of the movement this objective originally asked for that an edit gives up, 0..1."""
    if old["target_value"] == new["target_value"] and old["target_basis"] == new["target_basis"]:
        return 0.0
    now = progress(reader, o)  # the edit is applied while this runs
    if now is None:
        return 0.0
    if old["target_basis"] == new["target_basis"] == "delta":
        was = old["target_value"]
    else:
        sign = 1 if reader.get(now["metric"], "direction") == "up" else -1
        was = (old["target_value"] - reader.get(now["metric"], "current_value")) * sign
    return min(1.0, max(0.0, (was - now["needed"]) / max(abs(was), 1e-9)))


@dataclass
class RepairPlan:
    title: str
    utility: float
    breakdown: dict[str, float]       # what each component costs; zero components are left out
    tradeoffs: list[str]
    assumes: list[str]
    heuristics: list[str]             # ids of the repair instructions used, in order
    change: dict[str, Any]
    verdict: dict[str, Any]
    complete: bool                    # clears every hard problem it was asked about
    concedes: bool                    # loosens a goal, raises a limit, or drops work or most of its budget
    doubts: list[str] = field(default_factory=list)  # claims a decision model found unrealistic

    def proposal(self) -> Proposal:
        return Proposal(self.title, "; ".join(self.tradeoffs), self.change, self.verdict, "search",
                        " + ".join(self.heuristics), "; ".join(self.assumes) or None)


@dataclass
class SearchResult:
    plans: list[RepairPlan]
    do_nothing: float
    best_goal_loosening: float | None  # utility of the best single-step fix that loosens a goal or limit
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def acceptable(self) -> bool:
        """Clears every hard problem, and is worth more than leaving the plan alone."""
        return bool(self.plans) and self.plans[0].complete and self.plans[0].utility > self.do_nothing


@dataclass
class _State:
    moves: list[dict]
    ops: list
    utility: float = 0.0
    breakdown: dict[str, float] = field(default_factory=dict)
    verdict: Verdict | None = None
    next: list[dict] = field(default_factory=list)
    signature: str = ""
    concedes: bool = False


def hard_problems(hpu: "HPU") -> set[str]:
    return {f"{n}:{level}" for n, level in problem_keys(hpu.store.derived) if level in HARD}


class Search:
    def __init__(self, hpu: "HPU", focus: set[str] | None = None, weights: dict[str, Any] | None = None):
        self.hpu = hpu
        self.focus = hard_problems(hpu) if focus is None else set(focus)
        self.utility = UtilityFunction(hpu, self.focus, weights)
        self.flagged = set(hpu.store.derived)
        names = {label.rpartition(":")[0] for label in self.focus}
        # Work on the problems asked about, whatever they trace to, and whatever traces to them.
        self.related = names | {t[1] for n in names for f in hpu.store.derived.get(n, []) for t in f["trace"]} | {
            n for n, fs in hpu.store.derived.items() if any(t[1] in names for f in fs for t in f["trace"])}

    def evaluate(self, moves: list[dict], expand: bool = True) -> _State:
        state = _State(moves, [op for m in moves for op in m["ops"]])
        hpu = self.hpu

        def probe(delta: dict, verdict: Verdict) -> None:
            state.breakdown, state.concedes = self.utility.breakdown(delta, len(moves), sum(m.get("claims", bool(m["assumes"])) for m in moves))
            state.utility = round(100 - math.fsum(state.breakdown.values()), 4)
            state.signature = canonical(delta["after"])
            if expand:
                nodes = sorted((n for n in hpu.store.derived if n in self.related or n not in self.flagged), key=natural)
                state.next = repairs(hpu.engine.rules, hpu.reader(), nodes, hpu.store.next_id)
        state.verdict = hpu.preview(Change(" + ".join(m["title"] for m in moves), state.ops), probe)
        return state

    def _undoes(self, moves: list[dict]) -> bool:
        """Raises what an action uses and then cuts it, or the reverse. Such a plan would keep what the extra was to bring
        and give the extra back."""
        store, now, ways = self.hpu.store, {}, {}
        for op in (op for m in moves for op in m["ops"] if op.type == "consumes" and op.op == "set_edge" and "amount" in (op.values or {})):
            key, new = (op.id, op.dst), op.values["amount"]
            known = op.id in store and op.dst in store
            old = now.get(key, ((store.edge(op.id, "consumes", op.dst) if known else None) or {}).get("amount", new))
            if new != old:
                ways.setdefault(key, set()).add(new > old)
            now[key] = new
        return any(len(w) > 1 for w in ways.values())

    def solves(self, s: _State) -> bool:
        return s.verdict.ok and self.focus <= set(s.verdict.resolves)

    def run(self, depth: int = 3, beam: int = 8, max_states: int = 400, top: int = 3) -> SearchResult:
        if min(depth, beam, max_states, top) < 1:
            raise ValueError("depth, beam, max_states and top must be at least 1")
        started = time.perf_counter()
        root = self.evaluate([])
        frontier, done, partial = [root], [], []
        tried, seen = set(), {root.signature}
        explored, loosening = 0, None
        pruned = {"invalid": 0, "duplicate": 0, "harmful": 0, "contradictory": 0, "beam": 0}
        stopped = False
        for level in range(1, depth + 1):
            children = []
            for parent in frontier:
                for move in parent.next:
                    moves = parent.moves + [move]
                    key = frozenset(_key(m) for m in moves)
                    if len(key) < len(moves) or key in tried:
                        pruned["duplicate"] += 1
                        continue
                    if self._undoes(moves):
                        pruned["contradictory"] += 1
                        continue
                    if explored >= max_states:
                        stopped = True
                        break
                    tried.add(key)
                    s = self.evaluate(moves, expand=level < depth)
                    explored += 1
                    if not s.signature:
                        pruned["invalid"] += 1
                        continue
                    if s.signature in seen:
                        pruned["duplicate"] += 1
                        continue
                    seen.add(s.signature)
                    children.append(s)
                    if self.solves(s):
                        done.append(s)
                        if level == 1 and s.concedes:
                            loosening = max(loosening or -math.inf, s.utility)
                    elif s.verdict.ok:
                        partial.append(s)
                    else:  # may still be fixed by a later move, but is never an answer itself
                        pruned["harmful"] += 1
            children.sort(key=_rank)
            pruned["beam"] += max(0, len(children) - beam)
            frontier = children[:beam]
        chosen: list[_State] = []
        for s in sorted(done, key=_rank) or sorted((p for p in partial if p.utility > root.utility), key=_rank):
            mine = {_key(m) for m in s.moves}
            # Skip a better plan plus padding, and the same idea with slightly different amounts.
            if not any({_key(m) for m in c.moves} < mine or _idea(c) == _idea(s) for c in chosen):
                chosen.append(s)
            if len(chosen) == top:
                break
        plans = [self._describe(s) for s in chosen]
        return SearchResult(plans, root.utility, loosening, {
            "states_explored": explored, "pruned": pruned, "complete_plans": len(done), "depth": depth, "beam": beam,
            "stopped_early": stopped, "elapsed_ms": (time.perf_counter() - started) * 1000})

    def _describe(self, s: _State) -> RepairPlan:
        store, lines = self.hpu.store, []
        start = {o: self.hpu.engine.facts.get(o, {}).get("coverage", {}).get("value") for o in self.utility.objectives}

        def probe(delta: dict, verdict: Verdict) -> None:
            before, after = delta["before"]["nodes"], delta["after"]["nodes"]
            for o in sorted(self.utility.focus, key=natural):
                if o in store and store.node(o)["type"] == "Objective" and o not in before:
                    f = store.node(o)["fields"]
                    lines.append(f"keeps {o} at {num(f['target_value'])} by {f['deadline']}")
            for n in sorted(before, key=natural):
                if before[n] and after[n] and before[n] != after[n]:
                    if after[n]["retired"] or after[n]["fields"].get("candidate") and not before[n]["fields"].get("candidate"):
                        lines.append(f"drops {n}")
                        continue
                    a, b = before[n]["fields"], after[n]["fields"]
                    lines.append(f"{n}: " + ", ".join(f"{k} {_show(a[k])} -> {_show(b[k])}" for k in b if a[k] != b[k]))
                elif before[n] is None and after[n]:
                    lines.append(f"adds {n}")
            for key in sorted(delta["before"]["edges"]):
                old, new = delta["before"]["edges"][key], delta["after"]["edges"][key]
                src, etype, dst = key.split("|")
                name = {"consumes": "amount", "supports": "contribution"}.get(etype)
                if name and src in before and before[src] is None:
                    continue  # part of an added action
                if name and old != new:
                    a, b = (old or {}).get(name, 0), (new or {}).get(name, 0)
                    lines.append(f"{src} {'uses' if name == 'amount' else 'adds'} {num(b)} instead of {num(a)} "
                                 f"{'of' if name == 'amount' else 'toward'} {dst}")
            for o in self.utility.objectives:
                now = self.hpu.engine.facts.get(o, {}).get("coverage", {}).get("value")
                if o not in self.utility.focus and None not in (now, start[o]) and now < start[o] - 0.0005:
                    lines.append(f"{o} expected coverage falls from {start[o]:.1%} to {now:.1%}")
            soft = sorted(n for n, fs in store.derived.items() if n not in self.flagged and any(f["level"] == "violated_soft" for f in fs))
            lines.extend(f"goes past soft limit {n}: {store.node(n)['fields'].get('statement') or store.node(n)['fields']['expression']}" for n in soft)
        change = Change(" + ".join(m["title"] for m in s.moves), s.ops)
        self.hpu.preview(change, probe)
        return RepairPlan(change.summary, s.utility, {k: v for k, v in s.breakdown.items() if v}, lines,
                          list(dict.fromkeys(m["assumes"] for m in s.moves if m["assumes"])), [m["heuristic"] for m in s.moves],
                          change.to_dict(), asdict(s.verdict), self.solves(s), s.concedes)


def _key(move: dict) -> str:
    return json.dumps([asdict(o) for o in move["ops"]], sort_keys=True)


def _idea(s: _State) -> set[tuple]:
    """Which instructions a plan uses on which elements, whatever the amounts and order."""
    return {(m["heuristic"], *sorted({x for o in m["ops"] for x in (o.id, o.dst) if x})) for m in s.moves}


def _rank(s: _State) -> tuple:
    return (-s.utility, len(s.moves), sorted(_key(m) for m in s.moves))


def _show(v: Any) -> str:
    return num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
