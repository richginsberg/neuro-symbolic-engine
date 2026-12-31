"""Saying once what several learned heuristics each say for themselves, without changing a single answer. No model takes part.

`MotifMiner` looks for learned heuristics of one node type that open with the same tests. Those tests become one derive heuristic with a name of its own, and the
others ask for its fact. Only the opening is moved: the tests then run in the same order on the same elements, so none fails that did not fail before.
`Tier3Compressor` checks that on past plans, and on edits of them: one finding, fact or reason that differs, and the whole proposal is dropped.

What stays as it is, and is named with the reason:
- an opening that goes along a link or over a list, since it can hold several times and a fact is there once
- one shared by heuristics of different node types, which are judged at different ranks
- exceptions, which may rest on core and domain facts only, and anything else with `requires_facts`
- repairs, which also run on removed elements, and those have no facts"""
from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from ..heuristics import repairs
from ..hif import _EDGE, _SLOT, HeuristicError, render
from ..impact import Engine
from ..interpreter import Reader, RuleLayer, RuleStack, portable
from ..store import Store, canonical, natural
from .backtest import Limits, Meter, OverBudget, ShadowBacktester, _many, probes, state
from .propose import Candidate
from .traces import TraceStore

FIRST = 100  # the salience of a shared fact: it has to be there before anything asks for it
_WORD = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class Motif:
    """The opening that some heuristics share."""
    node_type: str
    fact: str
    steps: list[Any]
    rules: tuple[str, ...]
    saves: int                   # words and signs fewer in the whole set

    @property
    def text(self) -> str:
        return "; ".join(s if isinstance(s, str) else json.dumps(s, ensure_ascii=False) for s in self.steps)


# ---- the same test in other words ----
class _Rename(ast.NodeTransformer):
    """Variables by the order they appear in; names of functions, `self` and `params` stay."""

    def __init__(self, names: dict[str, str]):
        self.names = names

    def visit_Name(self, t: ast.Name) -> ast.Name:
        return ast.Name(self.names.get(t.id, t.id), t.ctx)

    def visit_Call(self, t: ast.Call) -> ast.Call:
        return ast.Call(t.func, [self.visit(a) for a in t.args], t.keywords)

    def _comprehension(self, t: Any) -> Any:
        outer, gens = self.names, []
        for g in t.generators:
            source = self.visit(g.iter)
            for n in ast.walk(g.target):
                if isinstance(n, ast.Name):
                    self.names = {**self.names, n.id: f"${len(self.names)}"}
            gens.append(ast.comprehension(self.visit(g.target), source, [self.visit(c) for c in g.ifs], 0))
        out = type(t)(self.visit(t.elt), gens)
        self.names = outer
        return out
    visit_ListComp = visit_GeneratorExp = _comprehension


def _expr(text: str, names: dict[str, str]) -> str:
    return ast.dump(_Rename(names).visit(ast.parse(text.strip(), mode="eval").body))


def _same(step: Any, names: dict[str, str]) -> Any:
    """What a step says whatever its variables are called and however it is spaced. `names` gains what it binds."""
    if isinstance(step, str):
        return _expr(step, names)
    bind = lambda n: names.__setitem__(n, f"${len(names)}") or names[n]
    if "let" in step:
        (name, text), = step["let"].items()  # `portable` leaves one name per step
        value = _expr(text, names)
        return ["let", bind(name), value]
    if "each" in step:
        source = _expr(step["in"], names)
        return ["each", [bind(n.strip()) for n in step["each"].split(",")], source]
    if "edge" in step:
        a, kind, b = _EDGE.fullmatch(step["edge"]).groups()
        ends = [bind(e[1:]) + "?" if e.startswith("?") else names.get(e, e) for e in (a, b)]
        return ["edge", kind, ends, bind(step["as"]) if "as" in step else None]
    if "expr" in step:
        return ["expr", _SLOT.sub(lambda m: "{" + _expr(m[1], names) + "}", step["expr"]), step.get("is", True)]
    inner = dict(names)
    return ["none", [_same(s, inner) for s in step["none"]]]


def _expressions(step: Any) -> Iterable[ast.AST]:
    texts = [step] if isinstance(step, str) else list(step["let"].values()) if "let" in step else [step["in"]] if "each" in step else \
        _SLOT.findall(step["expr"]) if "expr" in step else [] if "edge" in step else None
    if texts is None:
        for s in step["none"]:
            yield from _expressions(s)
    else:
        yield from (ast.parse(t.strip(), mode="eval") for t in texts)


def _calls(steps: list[Any], name: str) -> list[ast.Call]:
    return [n for s in steps for t in _expressions(s) for n in ast.walk(t) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name]


def _params(steps: list[Any]) -> list[str]:
    return sorted({n.attr for s in steps for t in _expressions(s) for n in ast.walk(t) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "params"})


def _reads_own_facts(steps: list[Any]) -> bool:
    own = {"self"} | {n for s in steps if isinstance(s, dict) and "let" in s for n in s["let"]}
    return any(c.args and isinstance(c.args[0], ast.Name) and c.args[0].id in own for c in _calls(steps, "fact"))


def _branches(step: Any) -> bool:
    return isinstance(step, dict) and ("each" in step or "edge" in step)


def _says(value: Any, name: str) -> bool:
    return bool(re.search(rf"\b{re.escape(name)}\b", json.dumps(value, ensure_ascii=False)))


def size(record: dict[str, Any]) -> int:
    """Words and signs in a heuristic, leaving out its note."""
    return len(_WORD.findall(json.dumps({k: v for k, v in record.items() if k not in ("note", "layer")}, ensure_ascii=False)))


class MotifMiner:
    """`base` is the set in force. Only what the workspace added itself can share a fact; core and domain heuristics are not looked at."""

    def __init__(self, base: RuleStack, least: int = 3):
        self.base, self.least = base, max(2, least)
        self.skipped: list[dict[str, Any]] = []  # openings that recur but stay as they are, and why

    def mine(self) -> list[tuple[Motif, dict[str, Any], dict[str, dict[str, Any]]]]:
        """The motifs, largest saving first, each with its derive heuristic and the heuristics rewritten for it. No heuristic is in two of them."""
        self.skipped, out, taken = [], [], {}
        hosts = self._hosts()
        self._name_what_is_skipped(hosts)
        while found := self._best({k: r for k, r in hosts.items() if k not in taken}, [d for _, d, _ in out]):
            out.append(found)
            taken |= found[2]
        return out

    def learned(self) -> dict[str, dict[str, Any]]:
        """Every heuristic the workspace added, as one record with its own patches in it."""
        given: dict[str, set[str]] = {}
        for r in self.base.learned:
            if r["id"] not in self.base.base:
                given.setdefault(r["id"], set()).update(r)
        return {k: portable({f: self.base.rules[k].spec[f] for f in self.base.rules[k].spec if f in fields and f != "layer"}) for k, fields in given.items()}

    def _hosts(self) -> dict[str, dict[str, Any]]:
        out, special, fixing = {}, [], []
        for name, r in self.learned().items():
            x = self.base.rules[name]
            if not x.enabled or not r.get("when") or x.kind == "derive" and x.salience >= FIRST:
                continue
            if "requires_facts" in r:
                special.append(name)
            elif x.kind == "repair":
                fixing.append(name)
            else:
                out[name] = r
        for names, why in ((special, "they need facts already, and an exception may not rest on a learned one"), (fixing, "they are repairs, which also run on elements that have no facts")):
            self._skip(self._openings({n: self.learned()[n] for n in names}, across=False), why)
        return out

    def _openings(self, records: dict[str, dict[str, Any]], across: bool) -> dict[str, list[str]]:
        """First step -> the heuristics that open with it, where there are enough of them."""
        first: dict[str, list[str]] = {}
        for name, r in records.items():
            key = [None if across else r["target_type"], _same(r["when"][0], {})] if r.get("when") else None
            if key:
                first.setdefault(canonical(key), []).append(name)
        return {k: v for k, v in first.items() if len(v) >= self.least}

    def _skip(self, groups: dict[str, list[str]], why: str) -> None:
        self.skipped += [{"rules": sorted(names, key=natural), "why": why} for _, names in sorted(groups.items())]

    def _name_what_is_skipped(self, hosts: dict[str, dict[str, Any]]) -> None:
        linked = {k: r for k, r in hosts.items() if _branches(r["when"][0])}
        self._skip(self._openings(linked, across=False), "they open along a link or over a list, which can hold several times")
        self._skip(self._openings({k: r for k, r in hosts.items() if not _branches(r["when"][0]) and _reads_own_facts(r["when"][:1])}, across=False),
                   "they open with another fact of the same element, which may not be known yet")
        within = {n for names in self._openings(hosts, across=False).values() for n in names}
        self._skip({k: v for k, v in self._openings(hosts, across=True).items() if not set(v) <= within}, "they judge elements of different types, at different ranks")

    def _best(self, hosts: dict[str, dict[str, Any]], made: list[dict[str, Any]]) -> tuple | None:
        groups: dict[str, tuple[int, list[str]]] = {}
        for name, r in hosts.items():
            names: dict[str, str] = {}
            said = [r["target_type"]]
            for k, step in enumerate(r["when"], 1):
                if _branches(step) or _reads_own_facts(r["when"][:k]) or _calls([step], "new"):
                    break
                said.append(_same(step, names))
                values = [[p, r["params"][p]] for p in _params(r["when"][:k])]
                groups.setdefault(canonical([said, values]), (k, []))[1].append(name)
        best = None
        for key, (k, members) in sorted(groups.items()):
            if len(members) < self.least:
                continue
            derive, new = self._rewrite({n: hosts[n] for n in members}, k, made)
            gains = {n: size(hosts[n]) - size(new[n]) for n in members}
            members = [n for n in members if gains[n] > 0]
            saves = sum(gains[n] for n in members) - size(derive)
            if len(members) >= self.least and saves > 0 and (best is None or (saves, k) > best[0]):
                derive["note"] = f"shared by {', '.join(members)}"
                best = (saves, k), Motif(derive["target_type"], derive["then"]["fact"], derive["when"], tuple(members), saves), derive, {n: new[n] for n in members}
        return best[1:] if best else None

    def _rewrite(self, hosts: dict[str, dict[str, Any]], k: int, made: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        one = next(iter(hosts.values()))
        opening, params = one["when"][:k], _params(one["when"][:k])
        fact, name = self._name(opening, one["target_type"], made)
        derive = {"id": name, "kind": "derive", "target_type": one["target_type"], "salience": FIRST, **({"params": {p: one["params"][p] for p in params}} if params else {}),
                  "when": opening, "then": {"fact": fact, "value": "True"}}
        out = {}
        for h, r in hosts.items():
            rest, keep = r["when"][k:], []
            for step in reversed(r["when"][:k]):  # a value that is still used is worked out again, now that it is known to work
                if isinstance(step, dict) and "let" in step and _says([keep, rest, r["then"], r.get("distinct")], *step["let"]):
                    keep.insert(0, step)
            asks = {"requires_facts": [fact]} if r["kind"] == "evaluate" else {}
            new = {**r, **asks, "when": [*([] if asks else [f"fact(self, '{fact}')"]), *keep, *rest]}
            left = {p: v for p, v in r.get("params", {}).items() if _says([new["when"], new["then"], new.get("distinct")], p)}
            new.pop("params", None)
            out[h] = {**new, **({"params": left} if left else {})}
        return derive, out

    def _name(self, opening: list[Any], node_type: str, made: list[dict[str, Any]]) -> tuple[str, str]:
        """After the fields it reads, or else the functions it calls. Never a name that any heuristic uses."""
        fields = [c.args[1].value for c in _calls(opening, "get") if len(c.args) == 2 and isinstance(c.args[1], ast.Constant)]
        called = [n.func.id for s in opening for t in _expressions(s) for n in ast.walk(t) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        words = list(dict.fromkeys(w for w in (fields or called or ["opening"]) if str(w).isidentifier()))[:3]
        used, base = json.dumps([[x.spec for x in self.base.rules.values()], made]), "_".join(["same", node_type.lower(), *words]).lower()
        for n in range(1, 1000):
            fact = base if n == 1 else f"{base}_{n}"
            name = "L-" + fact.upper().replace("_", "-")
            if not _says(used, fact) and name not in self.base.rules and all(d["id"] != name for d in made):
                return fact, name
        raise HeuristicError("no free name for a shared fact")


# ---- the proof ----
@dataclass
class CompressionReport:
    motifs: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    size: dict[str, int] = field(default_factory=lambda: {"before": 0, "after": 0})
    base_hash: str = ""
    candidate_hash: str | None = None
    passed: bool = False
    why: str = "not checked"
    snapshots: int = 0
    edits: int = 0
    skipped_snapshots: list[dict[str, str]] = field(default_factory=list)
    steps: dict[str, int] = field(default_factory=lambda: {"before": 0, "after": 0})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_text(self) -> str:
        if not self.motifs:
            return "\n".join(["No tests recur often enough to be worth a name.", *self._left()])
        a, b = self.size["before"], self.size["after"]
        lines = ["These heuristics give the same answers, said more briefly" if self.passed else "This rewriting was REJECTED: " + self.why, "", "What it changes",
                 *(f"  - {', '.join(m['rules'])} open alike. That becomes the fact '{m['fact']}': {m['text']}" for m in self.motifs), "", "Evidence",
                 f"  - The learned heuristics take {b:,} words and signs instead of {a:,}",
                 f"  - {_many(self.snapshots, 'past plan')} and {_many(self.edits, 'edit')} of them judged both ways" + (", with every finding, fact and reason the same" if self.passed else "")]
        if self.passed:
            lines.append(f"  - {self.steps['after']:,} steps at most, was {self.steps['before']:,}")
        lines += ["", "Keep in mind", "  - A threshold in a shared fact is one number from then on: tuning it moves all heuristics that share it"]
        if self.skipped_snapshots:
            lines.append(f"  - {_many(len(self.skipped_snapshots), 'past plan')} could not be used: {self.skipped_snapshots[0]['why']}")
        return "\n".join(lines + self._left())

    def _left(self) -> list[str]:
        return ["", "Left as they are", *(f"  - {', '.join(s['rules'])}: {s['why']}" for s in self.skipped)] if self.skipped else []


class Tier3Compressor:
    def __init__(self, traces: TraceStore, base: RuleStack | None = None, least: int = 3, limits: Limits = Limits()):
        self.tester = ShadowBacktester(traces, base, limits)
        self.traces, self.base, self.limits, self.miner = traces, self.tester.base, limits, MotifMiner(self.tester.base, least)

    def rewrite(self) -> tuple[list[dict[str, Any]], CompressionReport]:
        """The whole learned set as it would be, and what is different. Not checked yet."""
        found, records = self.miner.mine(), self.miner.learned()
        report = CompressionReport([{**asdict(m), "text": m.text} for m, _, _ in found], self.miner.skipped, base_hash=self.base.pack_hash)
        if not found:
            return self.base.learned, report
        new = {n: r for _, _, hosts in found for n, r in hosts.items()}
        first = {hosts_first: d for _, d, hosts in found for hosts_first in [next(iter(hosts))]}
        out, done = [], set()
        for r in self.base.learned:
            name = r["id"]
            if name not in new:
                out.append(r)
            elif name not in done:
                out += ([first[name]] if name in first else []) + [new[name]]
                done.add(name)
        report.size = {"before": sum(size(r) for r in records.values()), "after": sum(size(new.get(n, r)) for n, r in records.items()) + sum(size(d) for _, d, _ in found)}
        stack = self.lay(out)
        report.candidate_hash = stack.pack_hash
        report.changes = [render(stack.rules[n].spec) for _, d, hosts in found for n in (d["id"], *hosts)]
        return out, report

    def lay(self, learned: list[dict[str, Any]]) -> RuleStack:
        return self.base.learn(learned, self.base.learned_utility)

    def compress(self) -> tuple[Candidate | None, CompressionReport]:
        """A candidate for a person to promote, if there is something to share and every check came out the same."""
        learned, report = self.rewrite()
        if not report.motifs:
            return None, report
        self.check(self.lay(learned), report)
        if not report.passed:
            return None, report
        name = "SHARE-" + "-".join(m["fact"].upper().replace("_", "-") for m in report.motifs)
        return Candidate({"id": name, "heuristics": learned, "least": self.miner.least}, "saying the same thing once", report.to_dict(), report.to_text(), self.base.pack_hash, 0), report

    def again(self, record: dict[str, Any]) -> tuple[RuleStack, CompressionReport]:
        """For promotion: this has to be what compressing the set in force gives, and it is checked afresh."""
        learned, report = self.rewrite()
        stack = self.lay(learned)
        if not report.motifs or canonical(portable(learned)) != canonical(portable(record["heuristics"])):
            report.why = "the learned heuristics are not those it was made from; compress them again"
            return stack, report
        return stack, self.check(stack, report)

    def check(self, stack: RuleStack, report: CompressionReport) -> CompressionReport:
        """Judge every past plan, and edits of it, by both sets. The first difference ends it."""
        extra = {m["fact"] for m in report.motifs}
        if any(stack.rules[k].spec != self.base.rules[k].spec for k in self.base.base):
            report.why = "it changes more than learned heuristics"
            return report
        names = list(dict.fromkeys(r.snapshot for r in self.traces.records() if r.snapshot))
        types = {m["node_type"] for m in report.motifs}
        share = min(self.limits.probes, max(5, self.limits.probes_in_all // max(1, len(names))))
        for turn, name in enumerate(names):
            old, why = self.tester._open(name)
            if old is None:
                report.skipped_snapshots.append({"snapshot": name, "why": why})
                continue
            new, _ = self.tester._open(name)
            if (wrong := self._plan(old, new, stack, extra, types, share, turn, name, report)) is not None:
                report.passed, report.why = False, f"{wrong}, on plan {name[:12]}"
                return report
        report.passed = report.snapshots > 0
        report.why = "" if report.passed else "there is no past plan to try it on"
        return report

    def _plan(self, old: Store, new: Store, stack: RuleStack, extra: set[str], types: set[str], share: int, turn: int, name: str, report: CompressionReport) -> str | None:
        a, b = Engine(old, self.base.rules), Engine(new, stack.rules)
        meter = Meter(self.limits, math.inf)
        try:
            with meter:
                a.run(full=True)
        except (HeuristicError, OverBudget, RecursionError) as err:
            report.skipped_snapshots.append({"snapshot": name, "why": f"the present heuristics cannot judge it: {err}"})
            return None
        most = max(self.limits.steps, 3 * meter.steps)
        report.steps["before"] = max(report.steps["before"], meter.steps)
        meter = Meter(self.limits, most)
        try:
            with meter:
                b.run(full=True)
            report.steps["after"] = max(report.steps["after"], meter.steps)
            if why := self._differ(a, b, extra):
                return why
            tried = 0
            for ops in probes(old, a, types, share, turn):
                try:
                    one = old.execute(ops)
                except (ValueError, TypeError):
                    continue
                two = new.execute(ops)
                fails = []
                for engine, delta in ((a, one), (b, two)):
                    try:
                        with Meter(self.limits, most):
                            engine.run(delta["keys"])
                        fails.append(False)
                    except HeuristicError:
                        fails.append(True)
                if fails[0] != fails[1]:
                    return f"after '{ops[0]}' only one of the two fails"
                if not fails[0]:
                    fresh = Engine(new, stack.rules)
                    if why := self._differ(a, b, extra):
                        return f"after '{ops[0]}' {why}"
                    kept = state(new, b)
                    fresh.run(full=True)
                    if kept != state(new, fresh):
                        return f"judging again only what changed gives another answer after '{ops[0]}'"
                    tried += 1
                for store, engine, delta in ((old, a, one), (new, b, two)):
                    undo = store.revert(delta["before"])
                    engine.run(undo["keys"], full=fails[0])
                if why := self._differ(a, b, extra):
                    return f"after undoing '{ops[0]}' {why}"
        except OverBudget as err:
            return str(err)
        except (HeuristicError, RecursionError) as err:
            return f"it fails: {err}"
        report.snapshots += 1
        report.edits += tried
        return None

    def _differ(self, a: Engine, b: Engine, extra: set[str]) -> str | None:
        """What is not the same, apart from the shared facts themselves."""
        clean = lambda facts: {n: kept for n, fs in facts.items() if (kept := {k: v for k, v in fs.items() if k not in extra})}
        for what, x, y in (("finding", a.store.derived, b.store.derived), ("fact", clean(a.facts), clean(b.facts)), ("hidden finding", a.suppressed, b.suppressed)):
            for n in sorted({*x, *y}, key=natural):
                if x.get(n) != y.get(n):
                    return f"a {what} of {n} differs"
        offers = [[(h["heuristic"], h["title"], h["rationale"], [asdict(o) for o in h["ops"]]) for h in
                   repairs(e.rules, Reader(e.store, e.store.derived, e.facts), sorted(e.store.derived, key=natural), e.store.next_id)] for e in (a, b)] if self._own_repairs else [0, 0]
        return "a repair differs" if offers[0] != offers[1] else None

    @property
    def _own_repairs(self) -> bool:
        return any(x.kind == "repair" and x.enabled and x.spec["layer"] == RuleLayer.LEARNED for x in self.base.rules.values())


__all__ = ["CompressionReport", "Motif", "MotifMiner", "Tier3Compressor"]
