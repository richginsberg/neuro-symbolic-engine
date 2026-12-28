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

from .heuristics import Proposal, Verdict, repairs
from .impact import problem_keys
from .rules import HARD, UTILITY, HeuristicError, num
from .store import Change, canonical, natural

if TYPE_CHECKING:
    from .api import HPU


def check_weights(given: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    """`base` with `given` laid over it. Unknown names and bad numbers are refused."""
    base = UTILITY if base is None else base
    good = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
    levels = given.get("unresolved", {})
    unknown = (set(given) - set(base)) | (set(levels) - set(base["unresolved"]))
    values = [v for k, v in given.items() if k != "unresolved"] + list(levels.values())
    if unknown or not all(map(good, values)):
        raise HeuristicError(f"bad utility weights: {', '.join(sorted(unknown)) or 'must be numbers >= 0'}")
    return {**base, **given, "unresolved": {**base["unresolved"], **levels}}


class Evaluator:
    """100 minus what a state costs. `breakdown` keeps every component, so a ranking can be argued with. A pack may extend this one."""

    def __init__(self, hpu: "HPU", focus: set[str], weights: dict[str, Any] | None = None):
        self.hpu, self.w = hpu, check_weights(weights or {}, hpu.utility)
        self.focus = {label.rpartition(":")[0] for label in focus}

    def _weight(self, n: str) -> float:
        return 1.0

    def unresolved(self) -> float:
        """What is still flagged, each level once per node."""
        worst: dict[tuple[str, str], float] = {}
        for n, found in self.hpu.store.derived.items():
            for f in found:
                key = (n, f["level"])
                worst[key] = max(worst.get(key, 0), self.w["unresolved"][f["level"]] * self._weight(n)
                                 * f["confidence"] * (0.5 + 0.5 * f["degree"]))
        return math.fsum(worst[k] for k in sorted(worst))

    def breakdown(self, delta: dict, moves: int, assumptions: int) -> tuple[dict[str, float], bool]:
        """(cost per component, does it give up something that matters in itself)."""
        cost = {"unresolved findings": self.unresolved(), "edits": self.w["edit"] * moves, "assumptions": self.w["assumption"] * assumptions}
        return {k: round(v, 4) for k, v in cost.items()}, False

    def snapshot(self) -> Any:
        """Whatever `tradeoffs` wants to compare with, taken before the change is in place."""

    def tradeoffs(self, delta: dict, start: Any, flagged: set[str]) -> list[str]:
        """What a plan changes, in words. Runs while the change is in place."""
        lines, before, after = [], delta["before"]["nodes"], delta["after"]["nodes"]
        for n in sorted(before, key=natural):
            if before[n] is None or after[n] is None:
                lines += [f"adds {n}"] if after[n] else []
            elif after[n]["retired"] and not before[n]["retired"]:
                lines.append(f"drops {n}")
            elif before[n] != after[n]:
                lines.append(f"{n}: " + changed(before[n]["fields"], after[n]["fields"]))
        for key in sorted(delta["before"]["edges"]):
            old, new = delta["before"]["edges"][key], delta["after"]["edges"][key]
            if old != new:
                src, etype, dst = key.split("|")
                lines.append(f"{src} {etype} {dst}: " + ("removed" if new is None else "added" if old is None else changed(old, new)))
        return lines


def changed(a: dict[str, Any], b: dict[str, Any]) -> str:
    return ", ".join(f"{k} {_show(a.get(k))} -> {_show(b.get(k))}" for k in {**a, **b} if a.get(k) != b.get(k))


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
        self.utility = (hpu.store.ctx.packs[0].evaluator or Evaluator)(hpu, self.focus, weights)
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
        start, lines = self.utility.snapshot(), []

        def probe(delta: dict, verdict: Verdict) -> None:
            lines.extend(self.utility.tradeoffs(delta, start, self.flagged))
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
