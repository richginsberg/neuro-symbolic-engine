"""The Decision Engine inside the router: is what a repair plan claims believable?

The verifier checks that a plan is consistent. It cannot know whether two people can really do four people's work.
A plan's claims (an action done in less time, with less money or fewer people, or adding more, than now) are written out as plain sentences with the
action's people, budget and dates, and a decision model is asked about each one. It can only object: a plan the
verifier refused stays refused, whatever the judge thinks."""
from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

from .decision import REJECTED, UNREALISTIC, DecisionError
from .rules import consumers, larger
from .store import Change, natural

if TYPE_CHECKING:
    from .api import HPU


def _snapshot(hpu: "HPU", ids: set[str]) -> dict[str, dict]:
    store, r, out = hpu.store, hpu.reader(), {}
    label = lambda n: store.node(n)["fields"]
    for i in ids:
        if i in store.g and store.node(i)["type"] == "Action":
            f = label(i)
            out[i] = {"what": f["description"], "start": f["start_date"], "due": f["due_date"],
                      "money": _money(r, i),
                      "uses": {r: (e.get("amount") or 0, label(r)["name"], label(r)["type"]) for r, e in store.out(i, "consumes")},
                      "adds": {o: (e.get("contribution") or 0, _metric(store, o)) for o, e in store.out(i, "supports")}}
    return out


def _money(r: Any, action: str) -> float:
    """All it spends. Counted at the largest budgets, so that an amount entered at two levels is one amount."""
    tops = {(larger(r, b) or [b])[-1] for b, _ in r.out(action, "consumes") if r.get(b, "type") == "budget"}
    return sum(n for b in tops for a, n in consumers(r, b) if a == action)


def _metric(store: Any, objective: str) -> str:
    names = [store.node(m)["fields"]["name"].replace("_", " ") for m, _ in store.out(objective, "measured_by")]
    return names[0] if names else store.node(objective)["fields"]["statement"]


def _amount(use: tuple, old: float | None = None) -> str:
    amount, name, kind = use
    money = "$" if kind == "budget" else ""
    return f"{money}{amount:,}" + (f" instead of {money}{old:,}" if old is not None else "") + f" of {name} ({kind})"


def _days(a: dict) -> int:
    return (dt.date.fromisoformat(a["due"]) - dt.date.fromisoformat(a["start"])).days


def _less(old: dict, new: dict) -> bool:
    """Does it get by on less? Money is added up, so that moving it from one budget to another is no cut."""
    return new["money"] < old["money"] or any(new["uses"].get(r, (0,))[0] < n for r, (n, _, kind) in old["uses"].items() if kind != "budget")


def claims_of(hpu: "HPU", change: Change) -> dict[str, str]:
    """Action id -> what the change claims about it, in words. Moving an action without squeezing it claims nothing."""
    ids = {x for op in change.ops for x in (op.id, op.dst) if x}
    before, after = _snapshot(hpu, ids), {}
    hpu.preview(change, lambda *_: after.update(_snapshot(hpu, ids)))
    out = {}
    for i in sorted(after, key=natural):
        new, old = after[i], before.get(i)
        more = {o: v for o, v in new["adds"].items() if v[0] > (old["adds"].get(o, (0,))[0] if old else 0)}
        faster = old is not None and _days(new) < _days(old)
        less = old is not None and _less(old, new)
        if not more and not faster and not less:
            continue
        base = old or new
        text = (f"{'Action' if old else 'New action'}: {base['what']}, {base['start']} to {base['due']}, "
                f"{', '.join(_amount(u) for u in base['uses'].values()) or 'no people or budget assigned'}")
        if old and old["adds"]:
            text += "; expected to add " + " and ".join(f"{v:,} to {m}" for v, m in old["adds"].values())
        parts = []
        if old:
            changed = [_amount(u, old["uses"].get(r, (0,))[0]) for r, u in new["uses"].items() if u[0] != old["uses"].get(r, (0,))[0]]
            changed += [_amount((0, *u[1:]), u[0]) for r, u in old["uses"].items() if u[0] and r not in new["uses"]]
            parts.append("with " + " and ".join(changed) if changed else "with no extra resources")
        if faster:
            parts.append(f"it can finish by {new['due']} instead of {old['due']}" if new["start"] == old["start"]
                         else f"it can run {new['start']} to {new['due']} instead of {old['start']} to {old['due']}")
        elif less:
            parts.append(f"it still finishes by {new['due']}")
        if less:
            parts += [f"it still adds {v:,} to {m}" for o, (v, m) in new["adds"].items() if v and o not in more and v >= old["adds"].get(o, (0,))[0]]
        for o, (v, m) in more.items():
            was = old["adds"].get(o) if old else None
            parts.append(f"it adds {v:,}" + (f" instead of {was[0]:,}" if was else "") + f" to {m}")
        out[i] = f"A company's plan. {text}.\nClaim: {', '.join(parts)}."
    return out


def strain_of(hpu: "HPU", change: Change) -> dict[str, dict[str, Any]]:
    """Action id -> how many times as much each dollar, person or day has to do than now, by plain arithmetic: {"strain", "from"}. `from` names what is
    squeezed: money, people, time, or result if it only has to bring more. Left out: actions that are no worse off, and those with nothing to
    compare, such as a new action or one that gets its first people."""
    ids = {x for op in change.ops for x in (op.id, op.dst) if x}
    before, after, out = _snapshot(hpu, ids), {}, {}
    hpu.preview(change, lambda *_: after.update(_snapshot(hpu, ids)))
    for i in sorted(set(before) & set(after), key=natural):
        old, new = before[i], after[i]
        uses = lambda a: {"money": a["money"], **{r: n for r, (n, _, kind) in a["uses"].items() if kind != "budget"}}
        was, now = uses(old), uses(new)
        means = {k: now.get(k, 0) / was[k] for k in was if was[k] and now.get(k, 0) != was[k]}
        first = any(n and not was.get(k) for k, n in now.items())
        more = max([v / old["adds"][o][0] for o, (v, _) in new["adds"].items() if old["adds"].get(o, (0,))[0]], default=1.0)
        time = max(_days(new), 1) / max(_days(old), 1)
        least = min(means.values(), default=1.0)
        if first and least >= 1:
            continue
        strain = max(more, 0) / min(time, 1) / least if least else float("inf")
        if strain <= 1 + 1e-9:
            continue
        squeezed = (["money"] if means.get("money", 1) < 1 else []) + (["people"] if any(m < 1 for k, m in means.items() if k != "money") else []) + (["time"] if time < 1 else [])
        out[i] = {"strain": strain, "from": squeezed or ["result"]}
    return out


class Judge:
    """Remembers its answers, so a claim shared by several plans is asked about once."""

    def __init__(self, hpu: "HPU", decider: Any):
        self.hpu, self.decider, self.asked = hpu, decider, {}

    def doubts(self, change: Change) -> list[str]:
        """The change's claims that the model finds unrealistic."""
        out = []
        for i, text in claims_of(self.hpu, change).items():
            if text not in self.asked:
                try:
                    self.asked[text] = float(self.decider.probability(text, UNREALISTIC))
                except DecisionError:
                    raise
                except Exception as err:  # never mistake a broken judge for a plan without doubts
                    raise DecisionError(f"decision model: {err!r}") from err
            if self.asked[text] >= REJECTED:
                out.append(f"{i}: {text.partition('Claim: ')[2].rstrip('.')} ({self.asked[text]:.0%} likely unrealistic)")
        return out

    def summary(self) -> dict[str, Any]:
        return {"claims": len(self.asked), "rejected": sum(p >= REJECTED for p in self.asked.values()), "threshold": REJECTED,
                "scores": {t: round(p, 4) for t, p in self.asked.items()}}
