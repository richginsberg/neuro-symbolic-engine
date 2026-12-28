"""What rules about business plans may ask of the graph: budgets, capacity, limits, dates and progress.

Every function is pure and sees the plan only through the Reader it is given."""
from __future__ import annotations

import math
from typing import Any

from ... import expr
from ...interpreter import EPS, Reader, days, days_between, num, show
from ...store import Store, natural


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


def _ref(text: str) -> dict:
    e = expr.parse(text)
    return {"ref": e.left.ref, "fixed": e.right is not None and not isinstance(e.right, expr.Term)}


def rank_risks(store: Store, facts: dict[str, dict]) -> list[dict]:
    """Objectives with any risk, by exposure (risk weighted by priority), then id."""
    out = []
    for o in store.ids("Objective"):
        f = facts.get(o, {})
        if "risk" in f:
            out.append({"id": o, "risk": f["risk"]["value"], "exposure": f["exposure"]["value"] if "exposure" in f else None,
                        "coverage": f["coverage"]["value"] if "coverage" in f else None,
                        "priority": store.node(o)["fields"]["priority"],
                        "because": [i["because"] for i in sorted(f["risk"]["from"], key=lambda i: -i["value"])]})
    return sorted(out, key=lambda r: (-(r["exposure"] or 0), natural(r["id"])))


# name -> (function, takes the Reader)
PRIMITIVES = {
    **{name: (fn, True) for name, fn in {
        "active": is_active, "unmet": unmet, "excess": excess, "overrun": overrun, "overflow": overflow,
        "demand": demand, "headroom": headroom, "drawn": drawn, "cuts": cuts, "entered_once": entered_once, "spare": spare, "ready": ready,
        "progress": progress}.items()},
    **{name: (fn, False) for name, fn in {"bound": bound, "conflicts": conflicts, "subject_of": _ref}.items()},
}
