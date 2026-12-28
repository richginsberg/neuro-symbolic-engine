"""Reasoning = applying heuristics (instructions) to knowledge (the graph).

No business rule lives in this file. The rules are records in `data/heuristics.json`; here are
the `Reader` they see the graph through, the graph primitives they may call, and the one
interpreter that runs them.

A `Reader` records every fact it looks at. Those records are the reverse dependency index, so
a new heuristic is incremental with no extra work. Derived results flow one way:
    Constraint, Resource  ->  Action (-> upstream Action)  ->  Plan  ->  Objective
and the Reader refuses to look the other way, so there is always exactly one fixpoint.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from . import expr, hif
from .hif import LEVELS, HeuristicError
from .store import Store, canonical, natural

RANK = {"Constraint": 0, "Resource": 0, "Assumption": 0, "Metric": 0, "Dependency": 0,
        "Intent": 0, "Strategy": 0, "Action": 1, "Plan": 2, "Objective": 3}
HARD = ("invalid", "uncovered", "violated", "conflict")  # levels a proposal may not introduce
EPS = 1e-9


def data_file(name: str) -> Path:
    """Data files sit beside the package in a checkout and inside it once installed."""
    here = Path(__file__).resolve().parent
    return next((p for p in (here.parent / "data" / name, here / "data" / name) if p.exists()),
                here.parent / "data" / name)


@dataclass(frozen=True)
class Finding:
    rule: str
    subject: str
    level: str      # one of hif.LEVELS
    message: str
    trace: tuple[tuple[str, str, str], ...] = ()  # (rule, node, explanation), root cause last
    data: dict[str, Any] = field(default_factory=dict, hash=False)
    confidence: float = 1.0  # how sure: rule certainty x confidence of its cause
    degree: float = 1.0      # how bad: 0 is barely, 1 is completely
    order: str = "L1_RULES"  # reasoning order that produced it
    salience: float = 50
    suggest: str | None = None
    covers: Callable[[dict], Any] | None = field(default=None, hash=False, compare=False)  # an exception's test for the findings it applies to

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "subject": self.subject, "level": self.level,
                "message": self.message, "trace": [list(t) for t in self.trace], "data": self.data,
                "confidence": self.confidence, "degree": self.degree, "order": self.order,
                "salience": self.salience, "suggest": self.suggest}


class Reader:
    """Read access to authored facts and derived results, recording each key it touches.

    `subject` is the node being evaluated; derived reads are then limited to lower strata."""

    def __init__(self, store: Store, derived: dict[str, list[dict]],
                 facts: dict[str, dict] | None = None, subject: str | None = None):
        self._s, self._derived, self._facts = store, derived, facts or {}
        self.subject, self.reads = subject, set()
        self.own: list[dict] | None = None       # the subject's findings, once they are known
        self.own_facts: dict[str, dict] = {}
        self.early: Iterable[str] = ()           # the subject's facts that may be read before its findings are known

    def type_of(self, node: str) -> str | None:
        return self._s.g.nodes[node]["type"] if node in self._s.g else None  # never changes

    def get(self, node: str, name: str) -> Any:
        self.reads.add(("f", node, name))
        return self._s.g.nodes[node]["fields"].get(name) if node in self._s.g else None

    def alive(self, node: str) -> bool:
        """Is it part of the plan? Removed elements are not, and neither is work that is only a candidate."""
        self.reads |= {("f", node, "retired"), ("f", node, "candidate")}
        n = self._s.g.nodes.get(node)
        return n is not None and not n["retired"] and not n["fields"].get("candidate")

    def candidate(self, node: str) -> bool:
        """Work that nobody has decided to do yet."""
        self.reads |= {("f", node, "retired"), ("f", node, "candidate")}
        n = self._s.g.nodes.get(node)
        return n is not None and not n["retired"] and bool(n["fields"].get("candidate"))

    def out(self, node: str, etype: str) -> list[tuple[str, dict]]:
        self.reads.add(("o", node, etype))
        return self._s.out(node, etype)

    def inn(self, node: str, etype: str) -> list[tuple[str, dict]]:
        self.reads.add(("i", node, etype))
        return self._s.inn(node, etype)

    def all(self, node_type: str) -> list[str]:
        self.reads.add(("t", node_type))
        return self._s.ids(node_type)

    def meta(self, name: str) -> Any:
        self.reads.add(("m", name))
        return self._s.meta.get(name)

    def _check_stratum(self, node: str) -> None:
        g, me = self._s.g, self.subject
        if me is None or node not in g:
            return
        mine, theirs = RANK[g.nodes[me]["type"]], RANK[g.nodes[node]["type"]]
        if theirs < mine:
            return
        self.reads.add(("o", me, "depends_on"))
        if not g.has_edge(me, node, "depends_on"):
            raise HeuristicError(f"{me} may not read results of {node}: results flow from constraints "
                                 "and resources to actions (along depends_on), plans, then objectives")

    def findings(self, node: str) -> list[dict]:
        if node == self.subject:
            if self.own is None:
                raise HeuristicError(f"an evaluate heuristic cannot read findings of its own node {node}")
            return self.own
        self._check_stratum(node)
        self.reads.add(("d", node))
        return self._derived.get(node, [])

    def fact(self, node: str, name: str, default: Any = None) -> Any:
        """A graded result such as fact(A3, 'doubt')."""
        if node == self.subject:
            if self.own is None and name not in self.early:
                raise HeuristicError(f"{name!r} cannot be read here: an evaluate heuristic sees facts of its own node {node} only if requires_facts names them")
            facts = self.own_facts
        else:
            self._check_stratum(node)
            self.reads.add(("x", node))
            facts = self._facts.get(node, {})
        return facts[name]["value"] if name in facts else default

    # ---- shared derived views ----
    def state(self, node: str) -> str:
        levels = {f["level"] for f in self.findings(node)}
        return "invalid" if "invalid" in levels else "stale" if "stale" in levels else "ok"

    def worst(self, node: str) -> dict | None:
        """Conflict resolution among a node's findings: most serious, then highest salience."""
        rank = {"invalid": 0, "stale": 1}
        return min(self.findings(node), key=lambda f: (rank.get(f["level"], 9), -f["salience"]), default=None)


# ---- graph primitives heuristics may call ------------------------------------------------------------
def num(x: float) -> str:
    return f"{x:,.4f}".rstrip("0").rstrip(".")


def days(date: str, n: int) -> str:
    return (dt.date.fromisoformat(date) + dt.timedelta(days=n)).isoformat()


def is_active(r: Reader, o: str) -> bool:
    return r.alive(o) and r.get(o, "status") == "active"


def parts(r: Reader, res: str) -> list[str]:
    """The budgets directly inside this one."""
    return [b for b, _ in r.inn(res, "part_of") if r.alive(b)]


def larger(r: Reader, res: str) -> list[str]:
    """The budgets this one is inside of, nearest first."""
    out = [b for b, _ in r.out(res, "part_of") if r.alive(b)]
    return out + [x for b in out for x in larger(r, b)]


def drawn(r: Reader, a: str) -> list[str]:
    """What an action uses, including the larger budgets that its budgets are part of."""
    own = [x for x, _ in r.out(a, "consumes")]
    return list(dict.fromkeys(own + [y for x in own for y in larger(r, x)]))


def _entered(r: Reader, res: str) -> dict[str, dict[str, float]]:
    """action -> {this budget or one inside it: the amount entered against it}"""
    out: dict[str, dict[str, float]] = {}
    for a, e in r.inn(res, "consumes"):
        if r.alive(a) and r.get(a, "status") != "invalidated":
            out.setdefault(a, {})[res] = e["amount"]
    for b in parts(r, res):
        for a, given in _entered(r, b).items():
            out.setdefault(a, {}).update(given)
    return out


def _total(r: Reader, res: str, given: dict[str, float]) -> float:
    """What one action takes from a budget. An amount entered against the larger budget is the whole, so money entered at both levels counts once."""
    inside = [_total(r, b, given) for b in parts(r, res)]
    return max(given.get(res, 0), math.fsum(inside)) if inside else given.get(res, 0)


def consumers(r: Reader, res: str) -> list[tuple[str, float]]:
    return [(a, _total(r, res, given)) for a, given in _entered(r, res).items()]


def cuts(r: Reader, res: str, over: list[str], cut: float) -> list[list]:
    """[action, budget, amount now]: where taking `cut` away brings use of `res` down by as much. Offers the action that fits last and the one that
    uses most. The money comes out of a smaller budget when that is where it was entered."""
    entered = {a: given for a, given in _entered(r, res).items() if r.get(a, "status") != "done"}
    late, uses = [a for a in over if a in entered], {a: _total(r, res, given) for a, given in entered.items()}
    out = []
    for a in sorted({*late[-1:], *([max(uses, key=uses.__getitem__)] if uses else [])}, key=natural):
        works = [(x, n) for x, n in entered[a].items() if n > cut and _total(r, res, {**entered[a], x: n - cut}) <= uses[a] - cut + EPS]
        if works:
            out.append([a, *max(works, key=lambda w: w[1])])
    return out


def entered_once(r: Reader, a: str, res: str) -> bool:
    """False for a larger budget when the action also spends from one inside it: its amount there repeats that."""
    return not any(res in larger(r, x) for x, _ in r.out(a, "consumes"))


def peak(r: Reader, users: list[tuple[str, float]]) -> tuple[float, str | None]:
    """Highest concurrent use and the first day it occurs."""
    best, when = 0.0, None
    for day in sorted({r.get(a, "start_date") for a, _ in users}):
        load = sum(q for a, q in users if r.get(a, "start_date") <= day <= r.get(a, "due_date"))
        if load > best + EPS:
            best, when = load, day
    return best, when


def usage(r: Reader, res: str, users: list[tuple[str, float]], concurrent: bool) -> float:
    return peak(r, users)[0] if concurrent else sum(q for _, q in users)


def overflow(r: Reader, res: str, limit: float, concurrent: bool, strict: bool = False) -> list[str]:
    """Which consumers do not fit. Capacity is granted by (done first, most important
    objective, start date, id); whoever would push use past the limit is over."""
    def order(item):
        a = item[0]
        prio = min((r.get(o, "priority") for o, _ in r.out(a, "supports") if is_active(r, o)),
                   default=99)
        return (r.get(a, "status") != "done", prio, r.get(a, "start_date"), natural(a))

    admitted, over = [], []
    for item in sorted(consumers(r, res), key=order):
        load = usage(r, res, admitted + [item], concurrent)
        if item[1] > 0 and (load > limit + EPS or (strict and load >= limit - EPS)):
            over.append(item[0])
        else:
            admitted.append(item)
    return over


def term_value(r: Reader, t: expr.Term) -> Any:
    if t.fn in ("usage", "peak"):
        return usage(r, t.ref, consumers(r, t.ref), t.fn == "peak")
    fieldname = {"capacity": "capacity", "metric": "current_value", "target": "target_value",
                 "finish": "due_date", "start": "start_date", "deadline": "deadline",
                 "holds": "holds"}[t.fn]
    return r.get(t.ref, fieldname)


def show(v: Any) -> str:
    return num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def check(r: Reader, text: str) -> tuple[bool, str]:
    """Evaluate an expression: (is it satisfied, explanation)."""
    e = expr.parse(text)
    if any(r.candidate(t.ref) for t in (e.left, e.right) if isinstance(t, expr.Term)):
        return True, f"{text} does not apply to work that is only a candidate"
    if not r.alive(e.left.ref):
        return False, f"{e.left.ref} was removed, so {text} cannot be met"
    left = term_value(r, e.left)
    if e.op is None:
        return bool(left), f"{e.left.ref} no longer holds: {r.get(e.left.ref, 'statement')}"
    if isinstance(e.right, expr.Term):
        if not r.alive(e.right.ref):
            return True, f"{e.right.ref} was removed, so {text} no longer applies"
        right = term_value(r, e.right)
    else:
        right = e.right
    if e.op in ("<=", ">=", "==") and isinstance(left, (int, float)):
        ok = abs(left - right) <= EPS or expr.OPS[e.op](left, right)
    else:
        ok = expr.OPS[e.op](left, right)
    return ok, f"{text} fails: {e.left} is {show(left)}" + (
        f", {e.right} is {show(right)}" if isinstance(e.right, expr.Term) else "")


def _disjoint(a, b) -> bool:
    (op1, v1), (op2, v2) = a, b
    if op1 == "==":
        return not expr.OPS[op2](v1, v2)
    if op2 == "==":
        return not expr.OPS[op1](v2, v1)
    if op1[0] == op2[0]:
        return False  # both upper or both lower bounds
    high, low = (v1, v2) if op1[0] == "<" else (v2, v1)
    strict = "=" not in op1 or "=" not in op2
    return high < low or (high == low and strict)


def unmet(r: Reader, text: str) -> str | None:
    """Why a constraint expression is not satisfied, or None when it is."""
    ok, why = check(r, text)
    return None if ok else why


def excess(r: Reader, text: str) -> float:
    """How far past its limit an expression is, relative to the limit (dates: in months of 30
    days). Zero is exactly at the limit; negative means there is room left."""
    e = expr.parse(text)
    if any(r.candidate(t.ref) for t in (e.left, e.right) if isinstance(t, expr.Term)):
        return -1.0
    if not r.alive(e.left.ref):
        return 1.0
    left = term_value(r, e.left)
    if e.op is None:
        return -1.0 if left else 1.0
    if isinstance(e.right, expr.Term) and not r.alive(e.right.ref):
        return -1.0
    right = term_value(r, e.right) if isinstance(e.right, expr.Term) else e.right
    if isinstance(left, str):
        gap = days_between(right, left) / 30
    else:
        gap = (left - right) / max(abs(right), abs(left) if right == 0 else 0, EPS)
    if e.op == "==":
        return round(abs(gap), 6)
    if e.op[0] == ">":
        gap = -gap
    return round(max(gap, 0.01) if check(r, text)[0] is False else gap, 6)


def bound(text: str) -> dict | None:
    """The parts of `term OP constant`; None for any other form."""
    e = expr.parse(text)
    if e.op is None or isinstance(e.right, expr.Term):
        return None
    return {"fn": e.left.fn, "ref": e.left.ref, "op": e.op, "limit": e.right}


def conflicts(a: str, b: str) -> bool:
    """Do two bounds on the same quantity leave no possible value?"""
    x, y = expr.parse(a), expr.parse(b)
    return x.left == y.left and None not in (x.op, y.op) and not isinstance(x.right, expr.Term) \
        and not isinstance(y.right, expr.Term) and _disjoint((x.op, x.right), (y.op, y.right))


def overrun(r: Reader, text: str) -> list[str] | None:
    """Consumers that do not fit under a usage or peak limit; None for any other expression."""
    e = expr.parse(text)
    if e.left.fn not in ("usage", "peak") or e.op not in ("<=", "<"):
        return None
    limit = term_value(r, e.right) if isinstance(e.right, expr.Term) else e.right
    return overflow(r, e.left.ref, limit, e.left.fn == "peak", e.op == "<")


def demand(r: Reader, res: str, concurrent: bool) -> dict:
    users = consumers(r, res)
    load, when = peak(r, users) if concurrent else (sum(q for _, q in users), None)
    return {"load": load, "when": when}


def headroom(r: Reader, res: str) -> float:
    """Budget left under the capacity and every hard usage limit on it, and on any larger budget it is part of."""
    limits = [r.get(res, "capacity")]
    for c, _ in r.out(res, "constrained_by"):
        b = bound(r.get(c, "expression")) if r.alive(c) and r.get(c, "severity") == "hard" else None
        if b and (b["fn"], b["ref"]) == ("usage", res) and b["op"][0] == "<":
            limits.append(b["limit"])
    return min([min(limits) - usage(r, res, consumers(r, res), False), *(headroom(r, b) for b, _ in r.out(res, "part_of") if r.alive(b))])


def spare(r: Reader, res: str, start: str, due: str, ignoring: str = "") -> float:
    """Capacity free throughout a period, leaving one consumer out of the count."""
    users = [(a, q) for a, q in consumers(r, res) if a != ignoring]
    days_ = {start} | {d for a, _ in users if start <= (d := r.get(a, "start_date")) <= due}
    load = max(sum(q for a, q in users if r.get(a, "start_date") <= d <= r.get(a, "due_date")) for d in days_)
    return r.get(res, "capacity") - load


def ready(r: Reader, a: str) -> str:
    """Earliest start its finish-to-start dependencies and the plan's date allow."""
    dates = [r.meta("as_of") or "0001-01-01"]
    for b, e in r.out(a, "depends_on"):
        due = r.get(b, "due_date")
        via = e.get("via")
        if due and r.alive(b) and r.get(b, "status") != "done" and \
                ((r.get(via, "kind") if via else None) or "finish_to_start") == "finish_to_start":
            dates.append(days(due, (r.get(via, "lag_days") if via else None) or 0))
    return max(dates)


def progress(r: Reader, o: str) -> dict | None:
    """{metric, needed}: movement still needed toward the target, or None when unmeasured."""
    for m, _ in r.out(o, "measured_by"):
        if r.alive(m):
            target, current = r.get(o, "target_value"), r.get(m, "current_value")
            if r.get(o, "target_basis") == "delta":
                return {"metric": m, "needed": target}
            return {"metric": m, "needed": (target - current) * (1 if r.get(m, "direction") == "up" else -1)}
    return None


# ---- graded arithmetic ---------------------------------------------------------------------------------
def days_between(a: str, b: str) -> int:
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days


def ramp(x: float, lo: float, hi: float) -> float:
    """Fuzzy membership: 0 up to `lo`, 1 from `hi`, straight in between."""
    return round(min(1.0, max(0.0, (x - lo) / (hi - lo))), 6)


def saturate(x: float) -> float:
    """Unbounded overshoot to 0..1: 15% over is 0.13, 100% over is 0.5."""
    return round(max(0.0, x) / (1 + max(0.0, x)), 6)


def combine(cfs: Iterable[float]) -> float:
    """MYCIN certainty factors in -1..1. Each sign is combined first (a + b - ab), then the two
    are merged, so the order of the evidence does not matter."""
    cfs = sorted(cfs)
    support = 1 - math.prod(1 - c for c in cfs if c > 0)
    against = 1 - math.prod(1 + c for c in cfs if c < 0)
    if support and against:
        rest = 1 - min(support, against)
        return round((support - against) / rest, 6) if rest > EPS else 0.0
    return round(support - against, 6)


def tidy(x: float) -> float | int:
    x = round(x, 6)
    return int(x) if float(x).is_integer() else x


def _ref(text: str) -> dict:
    e = expr.parse(text)
    return {"ref": e.left.ref, "fixed": e.right is not None and not isinstance(e.right, expr.Term)}


# name -> (function, takes the Reader). These are the interpreter's whole instruction vocabulary.
FUNCS: hif.Funcs = {
    **{name: (fn, True) for name, fn in {
        "get": Reader.get, "alive": Reader.alive, "candidate": Reader.candidate, "meta": Reader.meta, "nodes": Reader.all,
        "findings": Reader.findings, "fact": Reader.fact, "state": Reader.state, "worst": Reader.worst,
        "links_out": Reader.out, "links_in": Reader.inn,
        "out": lambda r, n, t: [x for x, _ in r.out(n, t)], "inn": lambda r, n, t: [x for x, _ in r.inn(n, t)],
        "active": is_active, "unmet": unmet, "excess": excess, "overrun": overrun, "overflow": overflow,
        "demand": demand, "headroom": headroom, "drawn": drawn, "cuts": cuts, "entered_once": entered_once, "spare": spare, "ready": ready, "progress": progress}.items()},
    **{name: (fn, False) for name, fn in {
        "len": len, "sum": lambda xs: math.fsum(xs), "min": min, "max": max, "abs": abs, "round": round,
        "any": any, "all": all, "first": lambda xs: xs[0] if xs else None, "last": lambda xs: xs[-1] if xs else None,
        "unique": lambda xs: sorted(set(xs), key=natural), "join": lambda xs: ", ".join(map(str, xs)),
        "ceil": lambda x, step=1: tidy(math.ceil(round(x / step, 9)) * step),
        "floor": lambda x, step=1: tidy(math.floor(round(x / step, 9)) * step),
        "num": num, "show": show, "tidy": tidy, "days": days, "days_between": days_between, "bound": bound,
        "conflicts": conflicts, "subject_of": _ref, "ramp": ramp, "saturate": saturate, "combine": combine,
        "new": lambda *a: None}.items()},
}


# ---- the interpreter --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    """An executable heuristic. `fn` is compiled from `spec`; there is no other logic."""
    id: str
    node_type: str
    text: str
    fn: Callable[[Reader, str], Iterable[Any]]
    kind: str = "evaluate"
    salience: float = 50
    enabled: bool = True
    spec: dict[str, Any] = field(default_factory=dict, hash=False)
    early: bool = False  # a derive that runs before the findings, because some heuristic requires its fact


def compile_rule(spec: dict[str, Any]) -> Rule:
    """Turn one heuristic record into a runnable rule, or raise HeuristicError saying what is wrong."""
    s = hif.validate(spec)
    try:
        scope = {"self"} | ({"params"} if s.get("params") else set())
        steps = hif.compile_steps(s["when"], scope, FUNCS)
        distinct = hif.compile_expr(s["distinct"], scope, FUNCS) if "distinct" in s else None
        branches = []
        for b in s["then"] if isinstance(s["then"], list) else [s["then"]]:
            inner = set(scope)
            tests = hif.compile_steps(b.get("when", []), inner, FUNCS)
            branches.append((tests, _EMIT[s["kind"]](s, b, inner)))
    except HeuristicError as err:
        raise HeuristicError(f"{s['id']}: {err}") from None

    def fn(r: Reader, n: str, new: Callable[..., str] | None = None) -> Iterator[Any]:
        try:
            if not all(_holds(r.fact(n, name)) for name in s.get("requires_facts", ())):
                return
            seen = set()
            for env in hif.solve(steps, {"self": n, "$r": r, "$new": new, "params": s.get("params")}):
                if distinct:
                    key = distinct(env)
                    if key in seen:
                        continue
                    seen.add(key)
                for tests, emit in branches:
                    for e in hif.solve(tests, env):
                        yield emit(e, n)
        except HeuristicError as err:
            raise HeuristicError(f"{s['id']} on {n}: {err}") from None
        except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError) as err:
            raise HeuristicError(f"{s['id']} on {n}: {type(err).__name__}: {err}") from err
    return Rule(s["id"], s["target_type"], hif.render(s), fn, s["kind"], s["salience"], s["enabled"], s)


def _holds(value: Any) -> bool:
    """Is a required fact true? A graded one is when the evidence for it outweighs the evidence against."""
    return value > 0 if isinstance(value, (int, float)) else bool(value)


def _emit_finding(s: dict, b: dict, scope: set[str]) -> Callable:
    level, message, data = (hif.compile_template(b.get(k, d), scope, FUNCS)
                            for k, d in (("level", ""), ("message", ""), ("data", {})))
    # `cause` is an expression giving a finding, or a literal list of [rule, node, text] templates.
    cause = b.get("cause", [])
    trace = (hif.compile_template if isinstance(cause, list) else hif.compile_expr)(cause, scope, FUNCS)
    degree = hif.compile_expr(b.get("degree", "1"), scope, FUNCS)
    evidence = hif.compile_expr(b["evidence"], scope, FUNCS) if "evidence" in b else None
    suggest = hif.compile_template(b.get("suggest"), scope, FUNCS)
    covers = hif.compile_expr(b["covers"], scope | {"f"}, FUNCS) if "covers" in b else None

    def emit(env, n):
        why, text, kind = trace(env), str(message(env)), level(env)
        if kind not in LEVELS:
            raise HeuristicError(f"unknown level {kind!r}")
        sure = why["confidence"] if isinstance(why, dict) else 1.0
        if evidence:
            sure = evidence(env)
        steps = why["trace"] if isinstance(why, dict) else why or []
        return Finding(s["id"], n, kind, text, ((s["id"], n, text), *map(tuple, steps)), data(env),
                       round(min(1.0, max(0.0, s["certainty"] * sure)), 6),
                       round(min(1.0, max(0.0, degree(env))), 6), s["order"], s["salience"], suggest(env),
                       (lambda f: covers({**env, "f": f})) if covers else None)
    return emit


def _emit_fact(s: dict, b: dict, scope: set[str]) -> Callable:
    graded = "evidence" in b
    value = hif.compile_expr(b["evidence" if graded else "value"], scope, FUNCS)
    because = hif.compile_template(b.get("because", ""), scope, FUNCS)

    def emit(env, n):
        v = value(env)
        if graded:
            v = round(s["certainty"] * min(1.0, max(-1.0, v)), 6)
        return b["fact"], graded, v, str(because(env))
    return emit


def _emit_repair(s: dict, b: dict, scope: set[str]) -> Callable:
    title, rationale = (hif.compile_template(b[k], scope, FUNCS) for k in ("title", "rationale"))
    assumes = hif.compile_template(s.get("assumes"), scope, FUNCS)
    ops = []
    for t in b["ops"]:
        inner = set(scope)
        loop = hif.compile_steps([{"each": t["for"], "in": t["in"]}] if "for" in t else [], inner, FUNCS)
        loop += hif.compile_steps([t["if"]] if "if" in t else [], inner, FUNCS)
        ops.append((loop, hif.compile_template({k: v for k, v in t.items() if k not in ("for", "in", "if")},
                                               inner, FUNCS)))

    def emit(env, n):
        return {"heuristic": s["id"], "title": str(title(env)), "rationale": str(rationale(env)),
                "assumes": assumes(env), "certainty": s["certainty"], "salience": s["salience"],
                "ops": [op(e) for loop, op in ops for e in hif.solve(loop, env)]}
    return emit


_EMIT = {"evaluate": _emit_finding, "derive": _emit_fact, "repair": _emit_repair}


def evaluate(r: Reader, node: str, node_type: str, rules: dict[str, Rule] | None = None
             ) -> tuple[list[dict], dict[str, dict], list[dict]]:
    """(findings, facts, suppressed findings) for one node, in a stable order. Retired nodes and candidates have none."""
    if not r.alive(node):
        return [], {}, []
    mine = [x for x in (RULES if rules is None else rules).values() if x.node_type == node_type and x.enabled]
    derives = sorted((x for x in mine if x.kind == "derive"), key=lambda x: (-x.salience, x.id))
    facts = r.own_facts
    r.early = {b["fact"] for x in derives if x.early for b in _branches(x.spec)}
    _derive(r, node, [x for x in derives if x.early], facts)
    found = []
    for x in mine:
        if x.kind == "evaluate":
            r.early = x.spec.get("requires_facts", ())
            found += x.fn(r, node)
    found, suppressed = _except(sorted(found, key=_by_rule), {x.id: x.spec for x in mine if "supersedes" in x.spec}, facts)
    r.own = findings = [f.to_dict() for f in found]
    _derive(r, node, [x for x in derives if not x.early], facts)
    return findings, facts, suppressed


def _by_rule(f: Finding) -> tuple[str, str]:
    return f.rule, f.message


def _branches(spec: dict) -> list[dict]:
    return spec["then"] if isinstance(spec["then"], list) else [spec["then"]]


def _except(found: list[Finding], exceptions: dict[str, dict], facts: dict[str, dict]) -> tuple[list[Finding], list[dict]]:
    """Let exceptions hide or replace the findings they cover, highest salience first. An exception that covers nothing says nothing.
    One without `covers` applies only where the other heuristic found a single thing: it could not say which of several it means."""
    if not any(f.rule in exceptions for f in found):
        return found, []
    live, suppressed = [f for f in found if f.rule not in exceptions], []
    for e in sorted((f for f in found if f.rule in exceptions), key=lambda f: (-f.salience, *_by_rule(f))):
        s, hit = exceptions[e.rule], []
        for rule in dict.fromkeys(s["supersedes"]):
            same = [f for f in live if f.rule == rule]
            hit += [f for f in same if e.covers(f.to_dict())] if e.covers else same if len(same) == 1 else []
        if not hit:
            continue
        live = [f for f in live if not any(f is h for h in hit)]
        basis = [(i["rule"], e.subject, f"{name}: {i['because'] or i['value']}") for name in s["requires_facts"] for i in facts[name]["from"]]
        if s["suppress"]:
            suppressed += [{**h.to_dict(), "by": e.rule, "why": e.message, "basis": [list(b) for b in basis]} for h in hit]
        else:
            old = [step for h in hit for step in ((h.rule, e.subject, f"instead of: {h.message}"), *h.trace[1:])]
            live.append(replace(e, trace=(*e.trace, *basis, *old)))
    return sorted(live, key=_by_rule), sorted(suppressed, key=lambda f: (f["rule"], f["message"]))


def _derive(r: Reader, node: str, rules: list[Rule], facts: dict[str, dict]) -> None:
    for x in rules:
        for name, graded, value, because in list(x.fn(r, node)):
            old = facts.get(name)
            note = {"rule": x.id, "value": value, "because": because}
            if old is None:
                facts[name] = {"value": combine([value]) if graded else value, "from": [note], "graded": graded}
            elif graded and old["graded"]:
                notes = old["from"] + [note]
                facts[name] = {"value": combine(i["value"] for i in notes), "from": notes, "graded": True}
            # Otherwise the producer with the highest salience has already won.


# ---- rule sets ----------------------------------------------------------------------------------------------
def read_heuristics(source: str | Path | dict | list) -> dict[str, Any]:
    """{heuristics: [...], utility: {...}} from a file, a document, a list, or one record."""
    if isinstance(source, (str, Path)):
        try:
            source = json.loads(Path(source).read_text())
        except ValueError as err:
            raise HeuristicError(f"{source} is not JSON: {err}") from None
    if isinstance(source, dict) and "id" in source:
        source = [source]
    if isinstance(source, list):
        source = {"heuristics": source}
    if not isinstance(source, dict) or not isinstance(source.get("heuristics", []), list) \
            or set(source) - {"version", "utility", "heuristics", "note"}:
        raise HeuristicError("expected {\"heuristics\": [...]}, optionally with version, utility and note")
    return {"heuristics": source.get("heuristics", []), "utility": source.get("utility", {})}


class RuleLayer(IntEnum):
    """Where a heuristic comes from. Nothing to do with the reasoning orders L0 to L5."""
    CORE = 0     # what must always hold: nothing may change, disable or supersede it
    DOMAIN = 1   # how this kind of plan is judged
    LEARNED = 2  # one workspace's own additions and changes


INTERPRETER = 1  # raise it when a primitive or the interpreter gives another answer for the same heuristics: it is part of every pack hash
_TUNING = {"id", "enabled", "salience", "certainty", "params", "note", "layer"}  # patching anything else rewrites the heuristic


def overlay(rules: dict[str, Rule], records: list[dict[str, Any]], layer: RuleLayer = RuleLayer.LEARNED) -> dict[str, Rule]:
    """A new rule set: a known id is patched field by field, a new id is added. A heuristic that a higher layer rewrites, rather than
    tunes, belongs to that layer from then on."""
    out = dict(rules)
    for rec in records:
        if not isinstance(rec, dict) or not isinstance(rec.get("id"), str):
            raise HeuristicError(f"a heuristic needs an id: {rec!r}")
        name, old = rec["id"], out.get(rec["id"])
        if rec.get("layer", layer) != layer:
            raise HeuristicError(f"{name}: a heuristic loaded here belongs to layer {int(layer)}, not {rec['layer']!r}")
        if layer == RuleLayer.LEARNED and "locked" in rec:
            raise HeuristicError(f"{name}: only a core or domain heuristic can be locked")
        if old is None:
            out[name] = compile_rule({**rec, "layer": int(layer)})
            continue
        was = old.spec
        if was["layer"] < layer and is_fixed(old):
            raise HeuristicError(f"{name} is {'a core' if was['layer'] == 0 else 'a locked'} heuristic and cannot be changed or switched off")
        spec = {**was, **rec, "layer": was["layer"] if set(rec) <= _TUNING else int(layer)}
        if isinstance(rec.get("params"), dict):
            if unknown := sorted(set(rec["params"]) - set(was.get("params", {}))) if set(rec) <= _TUNING else []:
                raise HeuristicError(f"{name} has no parameter {', '.join(unknown)}")
            spec["params"] = {**was.get("params", {}), **rec["params"]}
        out[name] = compile_rule(spec)
    return out


def is_fixed(rule: Rule) -> bool:
    return rule.spec["layer"] == RuleLayer.CORE or rule.spec["locked"]


_OWN_FINDINGS = re.compile(r"\b(?:findings|state|worst)\(\s*self\s*\)")
_OWN_FACT = re.compile(r"\bfact\(\s*self\s*,\s*\\?['\"](\w+)")


def _link(rules: dict[str, Rule]) -> dict[str, Rule]:
    """Check what heuristics say about each other, and mark the derives that have to run before the findings."""
    makers: dict[tuple[str, str], list[Rule]] = {}
    for x in rules.values():
        if x.kind == "derive":
            for fact in dict.fromkeys(b["fact"] for b in _branches(x.spec)):
                makers.setdefault((x.node_type, fact), []).append(x)
    todo = []
    for x in rules.values():
        needs = x.spec.get("requires_facts", ()) if x.enabled else ()
        for name in needs:
            made = makers.get((x.node_type, name), [])
            if not made:
                raise HeuristicError(f"{x.id} requires the fact {name!r}, which no heuristic derives for {x.node_type}")
            if "supersedes" in x.spec and (own := [m.id for m in made if m.spec["layer"] == RuleLayer.LEARNED]):
                raise HeuristicError(f"{x.id} is an exception, so {name!r} must come from core or domain heuristics alone, not from {', '.join(own)}")
            todo.append((x.node_type, name, x.id))
        for target in x.spec.get("supersedes", ()) if x.enabled else ():
            t = rules.get(target)
            if t is None or t.kind != "evaluate" or t.node_type != x.node_type:
                raise HeuristicError(f"{x.id} supersedes {target}, which is not an evaluate heuristic for {x.node_type}")
            if is_fixed(t):
                raise HeuristicError(f"{x.id} may not supersede {target}, which is {'a core' if t.spec['layer'] == 0 else 'a locked'} heuristic")
            if "supersedes" in t.spec:
                raise HeuristicError(f"{x.id} supersedes {target}, itself an exception; supersede the original heuristic with a higher salience instead")
            if x.salience <= t.salience:
                raise HeuristicError(f"{x.id} needs a salience above the {t.salience} of {target}, which it supersedes")
    early: set[str] = set()
    seen = set()
    while todo:
        node_type, name, why = todo.pop()
        if (node_type, name) in seen:
            continue
        seen.add((node_type, name))
        for m in makers.get((node_type, name), []):
            text = json.dumps([m.spec["when"], m.spec["then"]])
            if _OWN_FINDINGS.search(text):
                raise HeuristicError(f"{why} needs the fact {name!r} before the findings are known, but {m.id} derives it from findings")
            early.add(m.id)
            todo += [(node_type, other, why) for other in [*(b["fact"] for b in _branches(m.spec)), *_OWN_FACT.findall(text)]]
    return {k: replace(x, early=True) if k in early else x for k, x in rules.items()} if early else rules


class RuleStack:
    """Core, domain and learned heuristics laid over each other, with the hash that names the result."""

    def __init__(self, core: list[dict], domain: list[dict], utility: dict[str, Any], learned: Iterable[dict] = (),
                 learned_utility: dict[str, Any] | None = None, _base: dict[str, Rule] | None = None):
        self.core, self.domain, self.utility = core, domain, utility
        self.learned, self.learned_utility = copy.deepcopy(list(learned)), copy.deepcopy(learned_utility or {})
        self.base = _link(overlay(overlay({}, core, RuleLayer.CORE), domain, RuleLayer.DOMAIN)) if _base is None else _base
        self.rules = _link(overlay({k: replace(x, early=False) for k, x in self.base.items()}, self.learned)) if self.learned else self.base

    @classmethod
    def of(cls, source: Any) -> "RuleStack":
        """From a file or document: records with layer 0 are the core, the others the domain."""
        doc = read_heuristics(source)
        core = [r for r in doc["heuristics"] if isinstance(r, dict) and r.get("layer") == 0]
        return cls(core, [r for r in doc["heuristics"] if not any(r is c for c in core)], doc["utility"])

    def learn(self, records: Iterable[dict], utility: dict[str, Any] | None = None) -> "RuleStack":
        """The same core and domain with these learned records in place of the present ones."""
        return RuleStack(self.core, self.domain, self.utility, records, utility, self.base)

    @cached_property
    def pack_hash(self) -> str:
        """SHA-256 over what the heuristics do: not over their notes, nor the order they were loaded in."""
        weights = {**self.utility, **self.learned_utility}
        weights["unresolved"] = {**self.utility.get("unresolved", {}), **self.learned_utility.get("unresolved", {})}
        specs = portable([{k: v for k, v in self.rules[i].spec.items() if k != "note"} for i in sorted(self.rules)])
        return hashlib.sha256(canonical(_plain({"interpreter": INTERPRETER, "rules": specs, "utility": weights})).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {"core": portable(self.core), "domain": portable(self.domain), "utility": self.utility, "learned": portable(self.learned), "learned_utility": self.learned_utility}


def portable(v: Any) -> Any:
    """The same records with each `let` of several names as several steps. Later names may use earlier ones, and stored JSON has its keys sorted."""
    if isinstance(v, dict):
        return {k: portable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [portable(y) for x in v for y in
                ([{"let": {k: t}} for k, t in x["let"].items()] if isinstance(x, dict) and set(x) == {"let"} and isinstance(x["let"], dict) else [x])]
    return v


def _plain(v: Any) -> Any:
    """1.0 and 1 are the same number, so they must hash alike."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return int(v) if isinstance(v, float) and v.is_integer() else v


DEFAULT_STACK = RuleStack.of(data_file("heuristics.json"))
RULES: dict[str, Rule] = DEFAULT_STACK.rules
UTILITY: dict[str, Any] = DEFAULT_STACK.utility
