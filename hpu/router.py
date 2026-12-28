"""Reasoning-order router: settle each request with the least reasoning that is enough.

L0 to L2 share one engine pass, so for an edit the order says what was *needed* to settle it. For
a repair the tiers really are separate steps, run one after another until one is enough.
"""
from __future__ import annotations

import enum
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from .compiler import CompileError
from .decision import DecisionError
from .judge import Judge
from .heuristics import LLMCompiler, LLMError, LLMProposer, Proposal
from .impact import telemetry_text
from .rules import num
from .search import RepairPlan, Search
from .store import canonical, natural

if TYPE_CHECKING:
    from .api import HPU


class Order(enum.IntEnum):
    L0_BOOLEAN = 0
    L1_RULES = 1
    L2_GRADED = 2
    L3_SEARCH = 3
    L4_MODEL = 4
    L5_LLM = 5

    @classmethod
    def parse(cls, value: "Order | str | int") -> "Order":
        if isinstance(value, int):
            return cls(value)
        for o in cls:
            if str(value).upper() in (o.name, o.name[:2]):
                return o
        raise ValueError(f"unknown reasoning order {value!r} (known: {', '.join(o.name for o in cls)})")


# Nominal scale of each order, in the brief's terms. Not measured; telemetry carries counts beside it.
SCALE = {Order.L0_BOOLEAN: "10^0", Order.L1_RULES: "10^5", Order.L2_GRADED: "10^5-10^7",
         Order.L3_SEARCH: "10^9-10^12", Order.L4_MODEL: "10^12-10^13", Order.L5_LLM: "10^14-10^17"}


def subgraph_bits(hpu: "HPU", nodes) -> int:
    """Size of these nodes, their outgoing edges and their results, as compact JSON."""
    g, total = hpu.store.g, 0
    for n in nodes:
        if n in g:
            links = [[k, v, a] for _, v, k, a in g.out_edges(n, keys=True, data=True)]
            total += len(canonical([n, g.nodes[n]["type"], g.nodes[n]["fields"], links,
                                    hpu.store.derived.get(n, []), hpu.engine.facts.get(n, {})]).encode())
    return total * 8


def telemetry(order: Order, escalations: list[dict], *, bits: int = 0, chunks: int = 0, nodes: int = 0,
              fact_reads: int = 0, elapsed_ms: float = 0.0, unresolved: str | None = None, **extra) -> dict[str, Any]:
    return {"order_used": order.name, "escalations": escalations, "estimated_compute_order": SCALE[order],
            "representation_bits": bits, "chunks_rewritten": chunks, "nodes_evaluated": nodes,
            "fact_reads": fact_reads, "elapsed_ms": elapsed_ms, "unresolved": unresolved, **extra}


def step(a: Order, b: Order, why: str) -> dict[str, str]:
    return {"from": a.name, "to": b.name, "why": why}


def classify(fresh: list[dict], ceiling: Order) -> tuple[Order, list[dict], str | None]:
    """(order, escalations, what was left unsettled) for an edit, from the findings it caused."""
    path: list[dict] = []
    if not fresh:
        return Order.L0_BOOLEAN, path, None
    chained = [f for f in fresh if f["order"] != "L0_BOOLEAN"]
    grey = [f for f in fresh if f["level"] in ("violated_soft", "warning") or (f["level"] == "uncovered" and f["degree"] < 1)]
    goals = {f["subject"] for f in fresh if f["level"] == "uncovered"}
    levels: dict[str, set] = {}
    for f in fresh:
        levels.setdefault(f["subject"], set()).add(f["level"])
    split = sorted((n for n, v in levels.items() if len(v) > 1), key=natural)
    if chained:
        first = chained[0]
        why1 = f"{len(chained)} findings follow only by chaining rules, such as {first['subject']} {first['level']} [{first['rule']}]"
    else:
        why1 = "a limit is broken, and its consequences have to be derived"
    why2 = []
    if grey:
        why2.append(f"{grey[0]['subject']} is a matter of degree ({grey[0]['level']}, degree {grey[0]['degree']:.2f})")
    if len(goals) > 1:
        why2.append(f"{len(goals)} objectives are hit and need ranking")
    if split:
        why2.append(f"{split[0]} has competing findings")
    order = Order.L0_BOOLEAN
    for target, why in ((Order.L1_RULES, why1), (Order.L2_GRADED, "; ".join(why2))):
        if why and target <= ceiling:
            path.append(step(order, target, why))
            order = target
        elif why:
            return order, path, f"{target.name} is above the ceiling of {ceiling.name}, though {why}"
    return order, path, None


@dataclass
class RepairReport:
    problems: list[str]                # "node:level" labels it was asked to clear
    plans: list[RepairPlan]
    telemetry: dict[str, Any]
    do_nothing: float
    best_goal_loosening: float | None = None
    proposals: list[Proposal] = field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return not self.problems or bool(self.plans and self.plans[0].complete and self.plans[0].utility > self.do_nothing
                                         and not self.plans[0].doubts)

    def to_dict(self) -> dict[str, Any]:
        return {"problems": self.problems, "resolved": self.resolved, "utility_of_doing_nothing": self.do_nothing,
                "best_goal_loosening": self.best_goal_loosening, "plans": [asdict(p) for p in self.plans],
                "telemetry": self.telemetry}

    def to_text(self) -> str:
        if not self.problems:
            return "Nothing to repair: no hard problems.\n" + telemetry_text(self.telemetry)
        lines = [f"Repairing {', '.join(self.problems)}",
                 f"Doing nothing scores {self.do_nothing:.1f}" + (
                     f"; the best single step that gives up a goal or raises a limit scores {self.best_goal_loosening:.1f}"
                     if self.best_goal_loosening is not None else "")]
        for k, p in enumerate(self.plans, 1):
            lines.append(f"\n{k}. {p.title}\n   utility {p.utility:.1f}" + ("" if p.complete else "  PARTIAL: hard problems remain")
                         + ("  concedes a goal, a limit or work" if p.concedes else ""))
            lines += [f"   - {t}" for t in p.tradeoffs]
            lines += [f"   assumes: {a}" for a in p.assumes]
            lines += [f"   DOUBTED {d}" for d in p.doubts]
            lines.append("   costs: " + ", ".join(f"{name} {v:.1f}" for name, v in sorted(p.breakdown.items(), key=lambda x: -x[1])))
        if not self.plans:
            lines.append("\nNo plan found.")
        elif not self.resolved:
            lines.append("\nNone of these is acceptable: " + (self.telemetry["unresolved"] or "hard problems remain"))
        if s := self.telemetry.get("search"):
            lines.append(f"\nSearch: {s['states_explored']} states explored, {s['complete_plans']} complete plans, pruned "
                         + ", ".join(f"{v} {k}" for k, v in s["pruned"].items()) + f", {s['elapsed_ms']:.0f} ms")
        lines.append(telemetry_text(self.telemetry))
        return "\n".join(lines)


def claims(hpu: "HPU", ops: list) -> tuple[list[str], list[str]]:
    """What a model's plan asserts that the graph cannot support: (refused, assumed).

    A model may not say what work adds: any gap could be closed that way. It may only scale a figure the plan has, by no more than it scales
    a resource the action already uses. That, and an earlier finish, is shown with the plan and costs utility."""
    refused, assumed, backed = [], [], set()
    grown: dict[str, float] = {}  # action -> how many times as much of a resource it gets, at best
    for op in {(op.id, op.dst): op for op in ops if op.type == "consumes"}.values():  # the last word on each
        if op.op != "remove_edge" and (amount := (op.values or {}).get("amount") or 0) > (old := _now(hpu, op, "amount")):
            backed.add(op.id)
            if old > 0:
                grown[op.id] = max(grown.get(op.id, 1.0), amount / old)
    for op in ops:
        values = op.values or {}
        node = hpu.store.node(op.id) if op.id in hpu.store.g else None
        kind = node["type"] if node else op.type if op.op == "add_node" else None
        if op.op == "add_node" and op.type == "Resource":
            refused.append(f"{op.id} is a resource the company does not have")
        if (kind == "Metric" and op.op in ("add_node", "set", "retire")) or op.type == "measured_by":
            refused.append(f"{op.id} changes how a goal is measured or where it stands today, which is a fact and not a repair")
        if op.type == "part_of":
            refused.append(f"{op.id} changes which budget is part of which, which is a fact and not a repair")
        if op.type == "supports" and op.op in ("add_edge", "set_edge"):
            if bool(values.get("realized", (edge := _edge(hpu, op)).get("realized"))) != bool(edge.get("realized")):
                refused.append(f"{op.id} changes whether its result is already counted, which is a fact and not a repair")
            new, old = values.get("contribution") or 0, _now(hpu, op, "contribution")
            most = old * grown.get(op.id, 1.0)
            if new > old and not old:
                refused.append(f"{op.id} is said to add {new:,} toward {op.dst}, but the plan has no figure for that and you must not make one up")
            elif new > most * (1 + 1e-6):
                refused.append(f"{op.id} is said to add {new:,} toward {op.dst} instead of {old:,}, but " + (
                    f"what it already uses grows by enough for {num(most)} at most" if op.id in grown else "gets no more of the people or budget it already uses"))
            elif new > old:
                assumed.append(f"{op.id} really adds {new:,} toward {op.dst} (the model's figure, was {old:,})")
        if op.op == "set" and "due_date" in values and op.id in hpu.store.g and op.id not in backed:
            due = hpu.store.node(op.id)["fields"].get("due_date")
            if due and str(values["due_date"]) < due:
                assumed.append(f"{op.id} can finish by {values['due_date']} instead of {due} with no extra resources")
    return refused, assumed


def marked(hpu: "HPU", change: Any) -> Any:
    """The change with every contribution the model raised marked as an estimate, whatever the model says about it."""
    for op in change.ops:
        if op.type == "supports" and op.op in ("add_edge", "set_edge"):
            op.values = {k: v for k, v in (op.values or {}).items() if k != "estimated"}
            if (op.values.get("contribution") or 0) > _now(hpu, op, "contribution"):
                op.values["estimated"] = True
    return change


def more_means(hpu: "HPU", ops: list) -> str:
    """How to put more behind the actions a change touches, spelled out: the ops to write and what is in use now."""
    store, now = hpu.store, []
    for i in sorted({op.id for op in ops if op.id in store.g and store.node(op.id)["type"] == "Action"}, key=natural):
        now += [f"{i} uses {e.get('amount') or 0:,} of {r}" for r, e in store.out(i, "consumes")]
    return ("To put more people or budget behind an action that already uses a resource, include a set_edge op of type consumes "
            f"with the larger new total ({'; '.join(now) or 'none is in use now'}). Its contribution may grow in the same proportion and no more. "
            "Or claim less, or find another way. If only an unknown figure is missing, reply with an empty array: people have to supply it")


def _edge(hpu: "HPU", op: Any) -> dict[str, Any]:
    return (hpu.store.edge(op.id, op.type, op.dst) if op.id in hpu.store.g and op.dst in hpu.store.g else None) or {}


def _now(hpu: "HPU", op: Any, name: str) -> Any:
    """The attribute's present value on the edge this op writes, or 0."""
    g = hpu.store.g
    data = g.get_edge_data(op.id, op.dst) if op.id in g and op.dst in g else None
    return max((e.get(name) or 0 for e in _attrs(data)), default=0)


def _attrs(data: Any) -> list[dict]:
    """Edge attribute dicts, however deeply the graph library nests them."""
    if not isinstance(data, dict):
        return []
    return [data] + [d for v in data.values() if isinstance(v, dict) for d in _attrs(v)]


def gap(hpu: "HPU", change: Any, left: list[str]) -> str:
    """The remaining findings' own words, so the model knows how far short it is."""
    said: list[str] = []

    def probe(*_: Any) -> None:
        said.extend(f["message"] for x in left for f in hpu.store.derived.get(x.rpartition(":")[0], [])
                    if f["level"] == x.rpartition(":")[2])
    hpu.preview(change, probe)
    return f" ({'; '.join(said[:3])})" if said else ""


class Router:
    """`clients` maps L4_MODEL and L5_LLM to objects with complete(system, user). A missing one
    means that order is not configured. The environment is never consulted."""

    def __init__(self, hpu: "HPU", clients: dict[Order, Any] | None = None, decider: Any = None):
        self.hpu, self.clients = hpu, {**dict(hpu.clients), **(clients or {})}
        if (self.clients or decider is not None) and not hpu.store.ctx.has("strategy-plans"):
            raise ValueError(f"models can only be asked about strategy-plans, not {' and '.join(hpu.store.ctx.names)}")
        self.judge = Judge(hpu, decider) if decider is not None else None

    def client(self, order: Order) -> Any:
        """The model for this order, or None when none is configured."""
        return self.clients.get(order)

    # ---- queries -------------------------------------------------------------------------------------
    def ask(self, about: str = "state", node: str | None = None, max_order: "Order | str | None" = None) -> dict[str, Any]:
        """state (L0): what is flagged. why (L1): the derivation. risk (L2): how much, and which first."""
        need = {"state": Order.L0_BOOLEAN, "why": Order.L1_RULES, "risk": Order.L2_GRADED}
        if about not in need:
            raise ValueError(f"ask about one of {', '.join(need)}")
        order, ceiling = need[about], self.ceiling(max_order)
        if order > ceiling:
            raise ValueError(f"{about!r} needs {order.name}, above the ceiling of {ceiling.name}")
        started, hpu = time.perf_counter(), self.hpu
        if node is not None:
            hpu.store.node(node)  # raises if unknown
        nodes = [node] if node else sorted(hpu.store.derived, key=natural)
        if about == "state":
            answer: Any = {n: sorted({f["level"] for f in hpu.store.derived.get(n, [])}) or ["ok"] for n in nodes}
        elif about == "why":
            answer = {n: [{"message": f["message"], "because": f["trace"][1:]} for f in hpu.store.derived.get(n, [])] for n in nodes}
        elif node:
            answer = hpu.engine.facts.get(node, {})
        else:
            answer = hpu.store.ctx.risks(hpu.store, hpu.engine.facts)
        return {"answer": answer, "telemetry": telemetry(order, [], bits=subgraph_bits(hpu, nodes),
                                                         elapsed_ms=(time.perf_counter() - started) * 1000)}

    def ceiling(self, max_order: "Order | str | None") -> Order:
        return self.hpu.max_order if max_order is None else Order.parse(max_order)

    # ---- language --------------------------------------------------------------------------------------
    def compile(self, text: str, max_order: "Order | str | None" = None):
        """Text to a Change: the built-in grammar first, a model only if that fails and the ceiling allows."""
        try:
            return self.hpu.compile_text(text), []
        except CompileError as err:
            last, path, at = err, [], Order.L1_RULES
        for order in (Order.L4_MODEL, Order.L5_LLM):
            if order > self.ceiling(max_order) or (client := self.client(order)) is None:
                continue
            path.append(step(at, order, str(last)))
            at = order
            try:
                return self.hpu.compile_text(text, LLMCompiler(client)), path
            except (CompileError, LLMError) as err:
                last = err
        raise last

    # ---- repairs ----------------------------------------------------------------------------------------
    def repair(self, order: "Order | str | None" = None, max_order: "Order | str | None" = None,
               focus: set[str] | None = None, top: int = 3, weights: dict[str, Any] | None = None, concede: bool = True, **limits) -> RepairReport:
        """Clear the hard problems. `order` runs exactly one tier; `max_order` caps escalation. With `concede=False`, a model's
        plan that gives up a goal, a limit or work goes back to it: the search finds those without help."""
        hpu, started = self.hpu, time.perf_counter()
        evaluated, reads = hpu.engine.total_evaluated, hpu.engine.total_reads
        only = Order.parse(order) if order is not None else None
        ceiling = only if only is not None else self.ceiling(max_order)
        search = Search(hpu, focus, weights)
        problems = sorted(search.focus, key=lambda x: natural(x.rpartition(":")[0]))
        path: list[dict] = []
        at, why, extra, plans = Order.L0_BOOLEAN, "", {}, []
        loosening = None
        root = search.evaluate([])

        def finish(unresolved: str | None = None) -> RepairReport:
            if self.judge:
                extra["judge"] = self.judge.summary()
            report = RepairReport(problems, plans[:top], telemetry(
                at, path, bits=subgraph_bits(hpu, search.related), nodes=hpu.engine.total_evaluated - evaluated,
                fact_reads=hpu.engine.total_reads - reads, elapsed_ms=(time.perf_counter() - started) * 1000,
                unresolved=unresolved, **extra), root.utility, loosening)
            report.proposals = [p.proposal() for p in report.plans]
            return report

        if not problems:
            return finish()
        tiers: list[tuple[Order, Callable[[], str]]] = []
        singles: list = []

        def rules() -> str:
            """One matching instruction that clears everything without giving anything up."""
            nonlocal loosening
            states = [s for s in (search.evaluate([m], expand=False) for m in root.next) if s.signature]
            fixes = [s for s in states if search.solves(s)]
            singles[:] = [s for s in fixes if not s.concedes and s.utility > root.utility]
            given = [s.utility for s in fixes if s.concedes]
            loosening = max(given, default=None)
            extra["single_step"] = {"matched": len(states), "clear_everything": len(fixes), "without_concession": len(singles)}
            if len(singles) == 1:
                plans[:] = [search._describe(singles[0])]
                return ""
            if singles:
                return f"{len(singles)} single-step repairs would work, so they have to be weighed"
            return ("every single-step repair that works gives up a goal, a limit or work" if fixes
                    else "no single-step repair clears every hard problem")

        def graded() -> str:
            """Conflict resolution among the single-step repairs, by utility."""
            if only is not None:
                rules()
            if singles:
                singles.sort(key=lambda s: (-s.utility, -s.moves[0]["salience"], s.moves[0]["title"]))
                plans[:] = [search._describe(s) for s in singles[:top]]
                return ""
            return "graded scoring has no acceptable single step to choose from"

        def searching() -> str:
            nonlocal loosening
            result = search.run(top=top * 3 if self.judge else top, **limits)  # spares, in case some are doubted
            extra["search"] = result.stats
            plans[:] = result.plans
            loosening = result.best_goal_loosening if result.best_goal_loosening is not None else loosening
            if result.acceptable:
                return ""
            if result.stats["complete_plans"]:
                return "every plan that clears the hard problems costs more than leaving them"
            return f"no combination of up to {result.stats['depth']} moves clears every hard problem"

        def doubted() -> str:
            """Believable plans first. If there is none, that is a reason to think harder."""
            if not self.judge or not plans:
                return ""
            for p in plans:
                p.doubts = self.judge.doubts(hpu.typed(p.change))
            plans.sort(key=lambda p: bool(p.doubts))
            return f"the decision model finds every plan unrealistic, such as {plans[0].doubts[0]}" if plans[0].doubts else ""

        def model(which: Order) -> Callable[[], str]:
            def ask() -> str:
                client = self.client(which)
                if client is None:
                    return f"no model is configured for {which.name}"
                def score(title: str, change) -> Any:
                    return search.evaluate([{"title": title, "ops": change.ops, "assumes": "; ".join(claims(hpu, change.ops)[1]) or None, "claims": len(claims(hpu, change.ops)[1]),
                                             "heuristic": which.name, "salience": 0}], expand=False)

                def short(change) -> str:
                    if refused := claims(hpu, change.ops)[0]:
                        return f"{'; '.join(refused)}. {more_means(hpu, change.ops)}"
                    s = score("", change)
                    if left := sorted(search.focus - set(s.verdict.resolves)):
                        return f"valid, but on its own it leaves {', '.join(left)}{gap(hpu, change, left)}; add the ops that clear it to this same change"
                    if s.concedes and not concede:
                        return f"it gives up a goal, a limit or work, which is not wanted here. {more_means(hpu, change.ops)}"
                    if s.utility <= root.utility:
                        return "it gives up more than the problem costs"
                    if self.judge and (doubts := self.judge.doubts(change)):
                        return f"not believable: {'; '.join(doubts)}. {more_means(hpu, change.ops)}"
                    return ""

                try:
                    found = LLMProposer(client, rounds=5, require=short).propose(hpu.context())
                except DecisionError:
                    raise
                except LLMError as err:
                    return str(err)
                changes = [(p.title, marked(hpu, hpu.typed(p.change))) for p in found]
                states = [score(title, c) for title, c in changes if not claims(hpu, c.ops)[0]]
                good = [s for s in states if s.signature and search.solves(s) and s.utility > root.utility and (concede or not s.concedes)]
                good.sort(key=lambda s: -s.utility)
                if good:
                    plans[:] = [search._describe(s) for s in good[:top]]
                    return ""
                return f"{which.name} proposed nothing that passes the verifier"
            return ask

        tiers = [(Order.L1_RULES, rules), (Order.L2_GRADED, graded), (Order.L3_SEARCH, searching),
                 (Order.L4_MODEL, model(Order.L4_MODEL)), (Order.L5_LLM, model(Order.L5_LLM))]
        why = f"{len(problems)} hard problems are flagged: {', '.join(problems[:4])}"
        for tier, attempt in tiers:
            if only is not None and tier is not only:
                continue
            if tier > ceiling:
                return finish(f"{why}; {tier.name} is above the ceiling of {ceiling.name}")
            if tier >= Order.L4_MODEL and self.client(tier) is None:
                why = f"{why}; no model is configured for {tier.name}" if "no model" not in why else why
                continue
            path.append(step(at, tier, why if only is None else "requested by the caller"))
            at = tier
            why = attempt() or doubted()
            if not why:
                return finish()
        return finish(why)
