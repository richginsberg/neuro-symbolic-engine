"""Reasoning = applying heuristics (instructions) to knowledge (the graph).

No rule about any subject lives in this file. The rules are records that come with a domain pack; here are
the `Reader` they see the graph through, the primitives that every pack may call, and the one
interpreter that runs them. Which node types there are, and what else rules may call, is in the pack's DomainContext.

A `Reader` records every fact it looks at. Those records are the reverse dependency index, so
a new heuristic is incremental with no extra work. Derived results flow one way, from types of a lower rank to
types of a higher one, and within a rank only along a link that cannot form a loop. For business plans:
    Constraint, Resource  ->  Action (-> upstream Action)  ->  Plan  ->  Objective
The Reader refuses to look the other way, so there is always exactly one fixpoint.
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
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator

from . import hif
from .hif import LEVELS, HeuristicError
from .store import Store, canonical, natural

if TYPE_CHECKING:
    from .packs.protocol import DomainContext

HARD = ("invalid", "uncovered", "violated", "conflict")  # levels a proposal may not introduce
EPS = 1e-9


def data_file(name: str) -> Path:
    """Data files sit beside the package in a checkout and inside it once installed."""
    here = Path(__file__).resolve().parent
    return next((p for p in (here.parent / "data" / name, here / "data" / name, here / "packs" / "strategy_plans" / name) if p.exists()),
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
        ctx = self._s.ctx
        mine, theirs = ctx.rank[g.nodes[me]["type"]], ctx.rank[g.nodes[node]["type"]]
        if theirs < mine:
            return
        for etype in ctx.chains:
            self.reads.add(("o", me, etype))
            if g.has_edge(me, node, etype):
                return
        raise HeuristicError(f"{me} may not read results of {node}: {ctx.words['flow']}")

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


# ---- values --------------------------------------------------------------------------------------------
def num(x: float) -> str:
    return f"{x:,.4f}".rstrip("0").rstrip(".")


def days(date: str, n: int) -> str:
    return (dt.date.fromisoformat(date) + dt.timedelta(days=n)).isoformat()


def show(v: Any) -> str:
    return num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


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


# name -> (function, takes the Reader). What rules of every domain may call; a pack adds its own primitives to these.
CORE_FUNCS: hif.Funcs = {
    **{name: (fn, True) for name, fn in {
        "get": Reader.get, "alive": Reader.alive, "candidate": Reader.candidate, "meta": Reader.meta, "nodes": Reader.all,
        "findings": Reader.findings, "fact": Reader.fact, "state": Reader.state, "worst": Reader.worst,
        "links_out": Reader.out, "links_in": Reader.inn,
        "out": lambda r, n, t: [x for x, _ in r.out(n, t)], "inn": lambda r, n, t: [x for x, _ in r.inn(n, t)]}.items()},
    **{name: (fn, False) for name, fn in {
        "len": len, "sum": lambda xs: math.fsum(xs), "min": min, "max": max, "abs": abs, "round": round,
        "any": any, "all": all, "first": lambda xs: xs[0] if xs else None, "last": lambda xs: xs[-1] if xs else None,
        "unique": lambda xs: sorted(set(xs), key=natural), "join": lambda xs: ", ".join(map(str, xs)),
        "ceil": lambda x, step=1: tidy(math.ceil(round(x / step, 9)) * step),
        "floor": lambda x, step=1: tidy(math.floor(round(x / step, 9)) * step),
        "num": num, "show": show, "tidy": tidy, "days": days, "days_between": days_between, "ramp": ramp, "saturate": saturate, "combine": combine,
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


def _default() -> "DomainContext":
    from .packs.registry import default_context
    return default_context()


def compile_rule(spec: dict[str, Any], ctx: "DomainContext | None" = None) -> Rule:
    """Turn one heuristic record into a runnable rule, or raise HeuristicError saying what is wrong."""
    funcs = (ctx or _default()).funcs
    s = hif.validate(spec, funcs.node_types)
    try:
        scope = {"self"} | ({"params"} if s.get("params") else set())
        steps = hif.compile_steps(s["when"], scope, funcs)
        distinct = hif.compile_expr(s["distinct"], scope, funcs) if "distinct" in s else None
        branches = []
        for b in s["then"] if isinstance(s["then"], list) else [s["then"]]:
            inner = set(scope)
            tests = hif.compile_steps(b.get("when", []), inner, funcs)
            branches.append((tests, _EMIT[s["kind"]](s, b, inner, funcs)))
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


def _emit_finding(s: dict, b: dict, scope: set[str], funcs: hif.Funcs) -> Callable:
    level, message, data = (hif.compile_template(b.get(k, d), scope, funcs)
                            for k, d in (("level", ""), ("message", ""), ("data", {})))
    # `cause` is an expression giving a finding, or a literal list of [rule, node, text] templates.
    cause = b.get("cause", [])
    trace = (hif.compile_template if isinstance(cause, list) else hif.compile_expr)(cause, scope, funcs)
    degree = hif.compile_expr(b.get("degree", "1"), scope, funcs)
    evidence = hif.compile_expr(b["evidence"], scope, funcs) if "evidence" in b else None
    suggest = hif.compile_template(b.get("suggest"), scope, funcs)
    covers = hif.compile_expr(b["covers"], scope | {"f"}, funcs) if "covers" in b else None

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


def _emit_fact(s: dict, b: dict, scope: set[str], funcs: hif.Funcs) -> Callable:
    graded = "evidence" in b
    value = hif.compile_expr(b["evidence" if graded else "value"], scope, funcs)
    because = hif.compile_template(b.get("because", ""), scope, funcs)

    def emit(env, n):
        v = value(env)
        if graded:
            v = round(s["certainty"] * min(1.0, max(-1.0, v)), 6)
        return b["fact"], graded, v, str(because(env))
    return emit


def _emit_repair(s: dict, b: dict, scope: set[str], funcs: hif.Funcs) -> Callable:
    title, rationale = (hif.compile_template(b[k], scope, funcs) for k in ("title", "rationale"))
    assumes = hif.compile_template(s.get("assumes"), scope, funcs)
    ops = []
    for t in b["ops"]:
        inner = set(scope)
        loop = hif.compile_steps([{"each": t["for"], "in": t["in"]}] if "for" in t else [], inner, funcs)
        loop += hif.compile_steps([t["if"]] if "if" in t else [], inner, funcs)
        ops.append((loop, hif.compile_template({k: v for k, v in t.items() if k not in ("for", "in", "if")},
                                               inner, funcs)))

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
    mine = [x for x in (r._s.ctx.stack.rules if rules is None else rules).values() if x.node_type == node_type and x.enabled]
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


def overlay(rules: dict[str, Rule], records: list[dict[str, Any]], layer: RuleLayer = RuleLayer.LEARNED,
            ctx: "DomainContext | None" = None) -> dict[str, Rule]:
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
            out[name] = compile_rule({**rec, "layer": int(layer)}, ctx)
            continue
        was = old.spec
        if was["layer"] < layer and is_fixed(old):
            raise HeuristicError(f"{name} is {'a core' if was['layer'] == 0 else 'a locked'} heuristic and cannot be changed or switched off")
        spec = {**was, **rec, "layer": was["layer"] if set(rec) <= _TUNING else int(layer)}
        if isinstance(rec.get("params"), dict):
            if unknown := sorted(set(rec["params"]) - set(was.get("params", {}))) if set(rec) <= _TUNING else []:
                raise HeuristicError(f"{name} has no parameter {', '.join(unknown)}")
            spec["params"] = {**was.get("params", {}), **rec["params"]}
        out[name] = compile_rule(spec, ctx)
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
                 learned_utility: dict[str, Any] | None = None, _base: dict[str, Rule] | None = None,
                 ctx: "DomainContext | None" = None):
        self.ctx = ctx or _default()
        self.core, self.domain, self.utility = core, domain, utility
        self.learned, self.learned_utility = copy.deepcopy(list(learned)), copy.deepcopy(learned_utility or {})
        self.base = _link(overlay(overlay({}, core, RuleLayer.CORE, self.ctx), domain, RuleLayer.DOMAIN, self.ctx)) if _base is None else _base
        self.rules = _link(overlay({k: replace(x, early=False) for k, x in self.base.items()}, self.learned, ctx=self.ctx)) if self.learned else self.base

    @classmethod
    def of(cls, source: Any, ctx: "DomainContext | None" = None) -> "RuleStack":
        """From a file or document: records with layer 0 are the core, the others the domain."""
        doc = read_heuristics(source)
        core = [r for r in doc["heuristics"] if isinstance(r, dict) and r.get("layer") == 0]
        return cls(core, [r for r in doc["heuristics"] if not any(r is c for c in core)], doc["utility"], ctx=ctx)

    def learn(self, records: Iterable[dict], utility: dict[str, Any] | None = None) -> "RuleStack":
        """The same core and domain with these learned records in place of the present ones."""
        return RuleStack(self.core, self.domain, self.utility, records, utility, self.base, self.ctx)

    @cached_property
    def pack_hash(self) -> str:
        """SHA-256 over what the heuristics do and the versions of the packs they run in: not over their notes, nor the order they were loaded in."""
        weights = {**self.utility, **self.learned_utility}
        weights["unresolved"] = {**self.utility.get("unresolved", {}), **self.learned_utility.get("unresolved", {})}
        specs = portable([{k: v for k, v in self.rules[i].spec.items() if k != "note"} for i in sorted(self.rules)])
        # The built-in pack at its first version is left out, so that plans saved before there were packs keep their hash.
        packs = {n: v for n, v in self.ctx.versions.items() if (n, v) != ("strategy-plans", "1")}
        return hashlib.sha256(canonical(_plain({"interpreter": INTERPRETER, **({"packs": packs} if packs else {}), "rules": specs, "utility": weights})).encode()).hexdigest()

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
