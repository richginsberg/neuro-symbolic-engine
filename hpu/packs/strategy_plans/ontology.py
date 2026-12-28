"""What a business plan is made of. The dataclasses are the schema."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...schema import OntologyError, field_of

if TYPE_CHECKING:
    from ...store import Op, Store


@dataclass
class Intent:
    """Why the business exists."""
    statement: str = field_of("str")
    horizon: str = field_of("str", None)


@dataclass
class Strategy:
    """Chosen approach to realize intent."""
    statement: str = field_of("str")
    owner: str = field_of("str", None)


@dataclass
class Objective:
    """Measurable goal. Its target metric is the `measured_by` edge.

    target_basis: `absolute` = the metric should reach target_value;
    `delta` = the objective should add target_value on top of the metric's current value.
    """
    statement: str = field_of("str")
    target_value: float = field_of("number")
    deadline: str = field_of("date")
    target_basis: str = field_of("enum", "absolute", ("absolute", "delta"))
    priority: int = field_of("int", 3, minimum=1)  # 1 is most important
    status: str = field_of("enum", "active", ("active", "achieved", "paused", "cancelled"))


@dataclass
class Plan:
    """HTN-style decomposition of an objective. `assumptions` are checkable expressions;
    prose assumptions are Assumption nodes linked by `assumes`."""
    name: str = field_of("str")
    owner: str = field_of("str", None)
    status: str = field_of("enum", "active", ("draft", "active", "done", "cancelled"))
    assumptions: list = field_of("exprs", [])


@dataclass
class Action:
    """Executable commitment. `preconditions` are checkable expressions.
    A candidate is work somebody may still decide to do. Nothing counts it, and it may lack dates until then."""
    description: str = field_of("str")
    start_date: str = field_of("date")
    due_date: str = field_of("date")
    owner: str = field_of("str", None)
    status: str = field_of("enum", "planned", ("planned", "in_progress", "done", "invalidated", "stale"))
    preconditions: list = field_of("exprs", [])
    standalone: bool = field_of("bool", False)  # a person decided it needs no goal, such as reporting
    candidate: bool = field_of("bool", False)   # nobody has decided to do it yet


@dataclass
class Constraint:
    expression: str = field_of("expr")
    severity: str = field_of("enum", "hard", ("hard", "soft"))
    scope: str = field_of("str", None)
    statement: str = field_of("str", None)


@dataclass
class Resource:
    """`budget` is used up in total; every other type is limited by peak concurrent use."""
    name: str = field_of("str")
    type: str = field_of("enum", "people", ("people", "budget", "system", "vendor"))
    capacity: float = field_of("number", 1, minimum=0)
    availability_window: list = field_of("window", None)  # [start, end] or None


@dataclass
class Metric:
    name: str = field_of("str")
    unit: str = field_of("str")
    current_value: float = field_of("number")
    direction: str = field_of("enum", "up", ("up", "down"))


@dataclass
class Dependency:
    """Reified semantics of a `depends_on` edge, which points here through its `via`."""
    kind: str = field_of("enum", "finish_to_start", ("finish_to_start", "requires", "supports"))
    lag_days: int = field_of("int", 0, minimum=0)


@dataclass
class Assumption:
    statement: str = field_of("str")
    holds: bool = field_of("bool", True)


NODE_TYPES = {c.__name__: c for c in (Intent, Strategy, Objective, Plan, Action, Constraint,
                                      Resource, Metric, Dependency, Assumption)}
ID_PREFIX = {"Intent": "I", "Strategy": "S", "Objective": "O", "Plan": "P", "Action": "A",
             "Constraint": "C", "Resource": "R", "Metric": "M", "Dependency": "D",
             "Assumption": "H"}

ANY = tuple(NODE_TYPES)
PEOPLE_ONLY = {"standalone", "candidate", "estimated", "part_of"}  # fields and links that record a person's judgement: models are not told of them
# edge type -> (allowed (source, target) pairs, {attr: (kind, required)})
EDGE_TYPES: dict[str, tuple[set[tuple[str, str]], dict[str, tuple[str, bool]]]] = {
    "realizes": ({("Strategy", "Intent")}, {}),
    "pursues": ({("Objective", "Strategy")}, {}),
    # planned_* record what the plan was designed for, so drift can be detected.
    "decomposed_into": ({("Objective", "Plan"), ("Plan", "Action")},
                        {"planned_target": ("number", False), "planned_deadline": ("date", False)}),
    "depends_on": ({("Action", "Action"), ("Action", "Resource")}, {"via": ("str", False)}),
    "constrained_by": ({(t, "Constraint") for t in ANY if t != "Constraint"}, {}),
    "measured_by": ({("Objective", "Metric")}, {}),
    "consumes": ({("Action", "Resource")}, {"amount": ("amount", True)}),
    # A budget inside a larger one: what is spent from it counts toward the larger one too.
    "part_of": ({("Resource", "Resource")}, {}),
    # contribution: planned movement toward the target, in metric units, always positive.
    # realized: already included in the metric's current_value, so not counted again.
    # estimated: the contribution is somebody's estimate, or was worked out, rather than stated in the plan's source.
    "supports": ({("Action", "Objective")},
                 {"contribution": ("amount", False), "realized": ("bool", False), "estimated": ("bool", False)}),
    "assumes": ({("Plan", "Assumption")}, {}),
}
# Results flow from lower to higher, and between actions along depends_on.
RANK = {"Constraint": 0, "Resource": 0, "Assumption": 0, "Metric": 0, "Dependency": 0,
        "Intent": 0, "Strategy": 0, "Action": 1, "Plan": 2, "Objective": 3}

# term of the constraint language -> (node type of its argument, value kind)
TERMS = {
    "usage": ("Resource", "number"), "peak": ("Resource", "number"),
    "capacity": ("Resource", "number"), "metric": ("Metric", "number"),
    "target": ("Objective", "number"), "finish": ("Action", "date"),
    "start": ("Action", "date"), "deadline": ("Objective", "date"),
    "holds": ("Assumption", "bool"),
}


# ---- what the field kinds cannot say -------------------------------------------------------------------
def may_lack(node_type: str, values: dict[str, Any]) -> set[str]:
    """A candidate needs no dates until somebody decides to do it."""
    return {"start_date", "due_date"} if node_type == "Action" and values.get("candidate") is True else set()


def check_fields(node_type: str, f: dict[str, Any]) -> str | None:
    if node_type == "Action" and f["start_date"] and f["due_date"] and f["start_date"] > f["due_date"]:
        return f"start_date {f['start_date']} is after due_date {f['due_date']}"
    return None


def check_link(store: "Store", src: str, etype: str, dst: str, attrs: dict[str, Any]) -> None:
    from ...storage import StoreError
    if via := attrs.get("via"):
        if via not in store or store.node(via)["type"] != "Dependency":
            raise OntologyError(f"{src} -{etype}-> {dst}: via {via!r} is not a Dependency")
    if etype == "part_of":
        if other := [n for n in (src, dst) if store.node(n)["fields"]["type"] != "budget"]:
            raise OntologyError(f"{src} -part_of-> {dst}: {other[0]} is not a budget")
        if others := [b for b, _ in store.out(src, "part_of") if b != dst]:
            raise StoreError(f"{src} is already part of {others[0]}")
        store.check_acyclic(src, dst, "part_of")


def place(store: "Store", new: dict[str, str], links: list[tuple[str, str, str, dict]]) -> dict[str, str]:
    """A home chunk for each new node: an objective has its own, with whatever serves only it."""
    from ...store import CORE, CROSS
    homes: dict[str, str] = {}
    for n, t in new.items():
        if t in ("Intent", "Strategy"):
            homes[n] = CORE
        elif t == "Objective":
            homes[n] = f"obj:{n}"

    def home(n: str) -> str | None:
        return homes.get(n) or (store.node(n)["chunk"] if n in store else None)

    def settle(types: set[str], users) -> None:
        for n in [n for n, t in new.items() if t in types]:
            found = {home(u) for u in users(n)} - {None}
            homes[n] = found.pop() if len(found) == 1 else CROSS

    settle({"Plan"}, lambda n: [s for s, k, d, _ in links if k == "decomposed_into" and d == n])
    settle({"Action"}, lambda n: [s for s, k, d, _ in links if k == "decomposed_into" and d == n])
    settle({"Metric", "Resource", "Assumption"}, lambda n: [s for s, k, d, _ in links if d == n])
    settle({"Constraint"}, lambda n: [s for s, k, d, _ in links if d == n])
    settle({"Dependency"}, lambda n: [x for s, k, d, a in links if a.get("via") == n
                                      for x in (s, d)])
    return homes
