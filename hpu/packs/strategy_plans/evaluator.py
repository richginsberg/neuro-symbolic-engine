"""What a repair costs a business plan: goals loosened, limits raised, work dropped, money moved."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ... import expr
from ...interpreter import days_between, num
from ...search import Evaluator, changed
from ...store import natural
from .primitives import consumers, progress

if TYPE_CHECKING:
    from ...api import HPU


class UtilityFunction(Evaluator):

    def __init__(self, hpu: "HPU", focus: set[str], weights: dict[str, Any] | None = None):
        super().__init__(hpu, focus, weights)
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
        cost["unresolved findings"] = self.unresolved()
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

    def snapshot(self) -> dict[str, Any]:
        return {o: self.hpu.engine.facts.get(o, {}).get("coverage", {}).get("value") for o in self.objectives}

    def tradeoffs(self, delta: dict, start: dict[str, Any], flagged: set[str]) -> list[str]:
        hpu, store, lines = self.hpu, self.hpu.store, []
        before, after = delta["before"]["nodes"], delta["after"]["nodes"]
        for o in sorted(self.focus, key=natural):
            if o in store and store.node(o)["type"] == "Objective" and o not in before:
                f = store.node(o)["fields"]
                lines.append(f"keeps {o} at {num(f['target_value'])} by {f['deadline']}")
        for n in sorted(before, key=natural):
            if before[n] and after[n] and before[n] != after[n]:
                if after[n]["retired"] or after[n]["fields"].get("candidate") and not before[n]["fields"].get("candidate"):
                    lines.append(f"drops {n}")
                    continue
                a, b = before[n]["fields"], after[n]["fields"]
                lines.append(f"{n}: " + changed(a, b))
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
        for o in self.objectives:
            now = hpu.engine.facts.get(o, {}).get("coverage", {}).get("value")
            if o not in self.focus and None not in (now, start[o]) and now < start[o] - 0.0005:
                lines.append(f"{o} expected coverage falls from {start[o]:.1%} to {now:.1%}")
        soft = sorted(n for n, fs in store.derived.items() if n not in flagged and any(f["level"] == "violated_soft" for f in fs))
        lines.extend(f"goes past soft limit {n}: {store.node(n)['fields'].get('statement') or store.node(n)['fields']['expression']}" for n in soft)
        return lines


def _months(a: str, b: str) -> float:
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
