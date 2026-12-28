"""Heuristic Instruction Format: compiles declarative records into something that can run.

Expressions use Python syntax, parsed to a whitelisted tree and turned into closures. Nothing is
passed to `eval`, there is no attribute access on objects (`f.level` is a dict lookup), and
only functions in the table supplied by the caller can be called.
"""
from __future__ import annotations

import ast
import operator
import re
from typing import Any, Callable, Iterable, Iterator, Mapping

from .store import OP_KINDS

Env = dict[str, Any]           # variable bindings; "$r" is the Reader, "$new" allocates ids
Funcs = dict[str, tuple[Callable, bool]]  # name -> (function, takes the Reader first)
KINDS = ("evaluate", "derive", "repair")
LEVELS = ("invalid", "stale", "uncovered", "violated", "violated_soft", "conflict", "warning")
ORDERS = ("L0_BOOLEAN", "L1_RULES", "L2_GRADED")
CONSTS = {"EPS": 1e-9}


class Vocabulary(dict):
    """The functions rules of a domain may call, with the types and expressions they may mention."""

    def __init__(self, funcs: Funcs, node_types: Mapping[str, type], edge_types: Mapping[str, tuple], parse: Callable[[Any], Any]):
        super().__init__(funcs)
        self.node_types, self.edge_types, self.parse = node_types, edge_types, parse


class HeuristicError(ValueError):
    """A heuristic is malformed, or failed while running."""


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
        ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


# ---- expressions --------------------------------------------------------------------------------
def compile_expr(text: Any, scope: set[str], funcs: Funcs) -> Callable[[Env], Any]:
    if not isinstance(text, str):
        raise HeuristicError(f"expected an expression, got {text!r}")
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError) as err:
        raise HeuristicError(f"cannot parse {text!r}: {err}") from None
    return _build(tree, scope, funcs, text)


def _names(target: ast.expr, text: str) -> list[str]:
    parts = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
    if not all(isinstance(p, ast.Name) for p in parts):
        raise HeuristicError(f"unsupported loop variable in {text!r}")
    return [p.id for p in parts]


def _bind(env: Env, names: list[str], value: Any) -> Env:
    return {**env, names[0]: value} if len(names) == 1 else {**env, **dict(zip(names, value))}


def _build(t: ast.expr, scope: set[str], funcs: Funcs, text: str) -> Callable[[Env], Any]:
    sub = lambda x, s=scope: _build(x, s, funcs, text)
    if isinstance(t, ast.Constant) and (t.value is None or isinstance(t.value, (bool, int, float, str))):
        return lambda env, v=t.value: v
    if isinstance(t, ast.Name):
        if t.id in scope:
            return lambda env, n=t.id: env[n]
        if t.id in CONSTS:
            return lambda env, v=CONSTS[t.id]: v
        raise HeuristicError(f"unknown name {t.id!r} in {text!r}")
    if isinstance(t, ast.BoolOp):
        parts, is_and = [sub(v) for v in t.values], isinstance(t.op, ast.And)

        def boolean(env):
            for p in parts:
                v = p(env)
                if bool(v) != is_and:
                    return v
            return v
        return boolean
    if isinstance(t, ast.UnaryOp) and isinstance(t.op, (ast.Not, ast.USub)):
        x = sub(t.operand)
        return (lambda env: not x(env)) if isinstance(t.op, ast.Not) else (lambda env: -x(env))
    if isinstance(t, ast.BinOp) and type(t.op) in _BIN:
        a, b, fn = sub(t.left), sub(t.right), _BIN[type(t.op)]
        if isinstance(t.op, ast.Mult):  # numbers only, so text and lists cannot be blown up
            return lambda env: fn(float(a(env)), float(b(env)))
        return lambda env: fn(a(env), b(env))
    if isinstance(t, ast.Compare) and all(type(o) in _CMP for o in t.ops):
        first, rest = sub(t.left), [(_CMP[type(o)], sub(c)) for o, c in zip(t.ops, t.comparators)]

        def compare(env):
            left = first(env)
            for op, right in rest:
                r = right(env)
                if not op(left, r):
                    return False
                left = r
            return True
        return compare
    if isinstance(t, ast.IfExp):
        c, a, b = sub(t.test), sub(t.body), sub(t.orelse)
        return lambda env: a(env) if c(env) else b(env)
    if isinstance(t, (ast.List, ast.Tuple)):
        items = [sub(e) for e in t.elts]
        return lambda env: [i(env) for i in items]
    if isinstance(t, ast.Attribute):
        obj = sub(t.value)

        def attribute(env, name=t.attr):
            v = obj(env)
            if v is not None and not isinstance(v, dict):
                raise HeuristicError(f"{ast.unparse(t.value)} has no fields, in {text!r}")
            return v.get(name) if v else None
        return attribute
    if isinstance(t, ast.Subscript) and not isinstance(t.slice, ast.Slice):
        obj, key = sub(t.value), sub(t.slice)
        return lambda env: obj(env)[key(env)]
    if isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and not t.keywords:
        if t.func.id not in funcs:
            raise HeuristicError(f"unknown function {t.func.id!r} in {text!r}")
        fn, wants_reader = funcs[t.func.id]
        args = [sub(a) for a in t.args]
        if wants_reader:
            return lambda env: fn(env["$r"], *[a(env) for a in args])
        if t.func.id == "new":
            return lambda env: env["$new"](*[a(env) for a in args])
        return lambda env: fn(*[a(env) for a in args])
    if isinstance(t, (ast.ListComp, ast.GeneratorExp)):
        inner, gens = set(scope), []
        for g in t.generators:
            source = sub(g.iter, set(inner))
            names = _names(g.target, text)
            inner |= set(names)
            gens.append((names, source, [sub(c, set(inner)) for c in g.ifs]))
        body = sub(t.elt, inner)

        def comprehend(env, k=0):
            if k == len(gens):
                return [body(env)]
            names, source, tests = gens[k]
            out = []
            for v in source(env):
                e = _bind(env, names, v)
                if all(c(e) for c in tests):
                    out += comprehend(e, k + 1)
            return out
        return comprehend
    raise HeuristicError(f"{ast.unparse(t)!r} is not allowed in {text!r}")


# ---- templates ----------------------------------------------------------------------------------
_SLOT = re.compile(r"\{([^{}]+)\}")


def compile_template(value: Any, scope: set[str], funcs: Funcs) -> Callable[[Env], Any]:
    """Strings may hold {expression} slots. A string that is one slot keeps the raw value."""
    if isinstance(value, dict):
        parts = {k: compile_template(v, scope, funcs) for k, v in value.items()}
        return lambda env: {k: p(env) for k, p in parts.items()}
    if isinstance(value, list):
        items = [compile_template(v, scope, funcs) for v in value]
        return lambda env: [i(env) for i in items]
    if not isinstance(value, str):
        return lambda env: value
    if whole := _SLOT.fullmatch(value):
        return compile_expr(whole[1], scope, funcs)
    pieces = _SLOT.split(value)  # text, expression, text, ...
    slots = [compile_expr(p, scope, funcs) if i % 2 else p for i, p in enumerate(pieces)]
    return lambda env: "".join(s if isinstance(s, str) else str(s(env)) for s in slots)


# ---- when: a conjunctive query --------------------------------------------------------------------
_EDGE = re.compile(r"(\??\w+) -(\w+)-> (\??\w+)")
Step = Callable[[Env], Iterator[Env]]


def compile_steps(steps: Any, scope: set[str], funcs: Funcs) -> list[Step]:
    """Compile steps in order; `scope` gains the variables they bind."""
    if not isinstance(steps, list):
        raise HeuristicError("'when' must be a list of steps")
    return [_step(s, scope, funcs) for s in steps]


def _step(s: Any, scope: set[str], funcs: Funcs) -> Step:
    if isinstance(s, str):
        test = compile_expr(s, scope, funcs)
        return lambda env: iter((env,)) if test(env) else iter(())
    keys = set(s) if isinstance(s, dict) else set()
    if keys == {"let"} and isinstance(s["let"], dict):
        lets = []
        for name, text in s["let"].items():
            lets.append((name, compile_expr(text, scope, funcs)))
            scope.add(name)

        def let(env):
            env = dict(env)
            for name, fn in lets:
                env[name] = fn(env)
            yield env
        return let
    if keys == {"each", "in"}:
        source, names = compile_expr(s["in"], scope, funcs), [n.strip() for n in s["each"].split(",")]
        scope.update(names)
        return lambda env: (_bind(env, names, v) for v in source(env))
    if keys in ({"edge"}, {"edge", "as"}):
        m = _EDGE.fullmatch(s["edge"])
        if not m or m[2] not in funcs.edge_types:
            raise HeuristicError(f"bad edge pattern {s['edge']!r}; use 'self -depends_on-> ?b'")
        return _edge_step(m[1], m[2], m[3], s.get("as"), scope)
    if keys in ({"expr"}, {"expr", "is"}):
        if "{" not in s["expr"]:
            try:
                funcs.parse(s["expr"])
            except ValueError as err:
                raise HeuristicError(str(err)) from None
        if "unmet" not in funcs:
            raise HeuristicError("this domain has no primitive 'unmet', which an expr step needs")
        text, want, (check, _) = compile_template(s["expr"], scope, funcs), s.get("is", True), funcs["unmet"]
        return lambda env: iter((env,)) if (check(env["$r"], text(env)) is None) == want else iter(())
    if keys == {"none"}:
        inner = compile_steps(s["none"], set(scope), funcs)
        return lambda env: iter(()) if next(solve(inner, env), None) is not None else iter((env,))
    raise HeuristicError(f"unknown step {s!r}")


def _edge_step(src: str, etype: str, dst: str, name: str | None, scope: set[str]) -> Step:
    fresh = [e.startswith("?") for e in (src, dst)]
    a, b = src.lstrip("?"), dst.lstrip("?")
    if all(fresh) or any(not f and v not in scope for f, v in zip(fresh, (a, b))):
        raise HeuristicError(f"edge pattern '{src} -{etype}-> {dst}' needs a bound end")
    scope.update({a, b} | ({name} if name else set()))

    def match(env):
        r = env["$r"]
        for other, attrs in (r.inn(env[b], etype) if fresh[0] else r.out(env[a], etype)):
            if any(fresh) or other == env[b]:
                out = {**env, (a if fresh[0] else b): other}
                if name:
                    out[name] = attrs
                yield out
    return match


def solve(steps: list[Step], env: Env, k: int = 0) -> Iterator[Env]:
    if k == len(steps):
        yield env
        return
    for e in steps[k](env):
        yield from solve(steps, e, k + 1)


# ---- records -----------------------------------------------------------------------------------------
_COMMON = {"id", "kind", "target_type", "salience", "certainty", "when", "then", "enabled", "note", "layer", "locked", "params"}
_FIELDS = {"evaluate": _COMMON | {"distinct", "order", "supersedes", "suppress", "requires_facts"}, "derive": _COMMON, "repair": _COMMON | {"assumes"}}
_THEN = {"evaluate": ({"level", "message"}, {"when", "cause", "data", "degree", "evidence", "suggest", "covers"}),
         "derive": ({"fact"}, {"when", "value", "evidence", "because"}),
         "repair": ({"title", "rationale", "ops"}, {"when"})}


def validate(spec: Any, node_types: Iterable[str]) -> dict[str, Any]:
    """Check one full record's shape and fill in defaults. Expressions are checked on compiling."""
    if not isinstance(spec, dict) or not isinstance(spec.get("id"), str) or not spec["id"]:
        raise HeuristicError(f"a heuristic needs an id: {spec!r}")
    s = {"salience": 50, "certainty": 1.0, "enabled": True, "layer": 1, "locked": False, "when": [], **spec}
    bad = lambda why: HeuristicError(f"{s['id']}: {why}")
    if s.get("kind") not in KINDS:
        raise bad(f"kind must be one of {', '.join(KINDS)}")
    if s["kind"] == "evaluate":
        s.setdefault("order", "L1_RULES")
        if s["order"] not in ORDERS:
            raise bad(f"order must be one of {', '.join(ORDERS)}")
    if unknown := sorted(set(s) - _FIELDS[s["kind"]]):
        raise bad(f"unknown field {', '.join(unknown)}")
    if s.get("target_type") not in node_types:
        raise bad(f"target_type must be one of {', '.join(node_types)}")
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if not number(s["salience"]) or not 0 <= s["salience"] <= 100:
        raise bad("salience must be between 0 and 100")
    if not number(s["certainty"]) or not 0 <= s["certainty"] <= 1:
        raise bad("certainty must be between 0 and 1")
    if not isinstance(s["enabled"], bool):
        raise bad("enabled must be true or false")
    if not isinstance(s["locked"], bool):
        raise bad("locked must be true or false")
    if isinstance(s["layer"], bool) or s["layer"] not in (0, 1, 2):
        raise bad("layer must be 0 (core), 1 (domain) or 2 (learned)")
    params = s.get("params", {})
    if not isinstance(params, dict) or not all(isinstance(k, str) and k.isidentifier() and number(v) for k, v in params.items()):
        raise bad("params must map names to numbers")
    for name in ("supersedes", "requires_facts"):
        if name in s and not (isinstance(s[name], list) and s[name] and all(isinstance(x, str) and x for x in s[name])):
            raise bad(f"{name} must be a list of names")
    if "supersedes" in s:
        s.setdefault("suppress", False)
        if not isinstance(s["suppress"], bool):
            raise bad("suppress must be true or false")
        if "requires_facts" not in s:
            raise bad("an exception needs requires_facts: the deeper facts that justify it")
    elif "suppress" in s:
        raise bad("suppress needs supersedes")
    branches = s.get("then") if isinstance(s.get("then"), list) else [s.get("then")]
    need, may = _THEN[s["kind"]]
    for b in branches:
        if not isinstance(b, dict) or not need <= set(b) or set(b) - need - may:
            raise bad(f"'then' needs {', '.join(sorted(need))} and may have {', '.join(sorted(may))}")
        if s["kind"] == "derive" and ("value" in b) == ("evidence" in b):
            raise bad("'then' needs either value or evidence")
        if s["kind"] == "evaluate" and "{" not in b["level"] and b["level"] not in LEVELS:
            raise bad(f"level must be one of {', '.join(LEVELS)}")
        if "covers" in b and "supersedes" not in s:
            raise bad("covers needs supersedes")
        for op in b.get("ops", []):
            if not isinstance(op, dict) or op.get("op") not in OP_KINDS or \
                    set(op) - {"op", "id", "type", "dst", "values", "for", "in", "if"} or ("for" in op) != ("in" in op):
                raise bad(f"bad op template {op!r}")
    return s


def render(spec: dict[str, Any]) -> str:
    """The instruction itself, as readable text."""
    def step(s: Any) -> str:
        if isinstance(s, str):
            return s
        if "let" in s:
            return "; ".join(f"{k} := {v}" for k, v in s["let"].items())
        if "each" in s:
            return f"each {s['each']} in {s['in']}"
        if "edge" in s:
            return s["edge"] + (f" as {s['as']}" if "as" in s else "")
        if "expr" in s:
            return f"{'satisfied' if s.get('is', True) else 'unsatisfied'} [{s['expr']}]"
        return "none of (" + " and ".join(map(step, s["none"])) + ")"

    lines = [f"{spec['id']}  {spec['kind']} {spec['target_type']}  salience {spec['salience']}  "
             f"certainty {spec['certainty']}  layer {spec['layer']}" + ("  LOCKED" if spec["locked"] else "") + ("" if spec["enabled"] else "  DISABLED")]
    if "requires_facts" in spec:
        lines.append(f"    given {', '.join(spec['requires_facts'])}")
    if "supersedes" in spec:
        lines.append(f"    {'hides' if spec['suppress'] else 'replaces'} {', '.join(spec['supersedes'])}")
    if spec.get("params"):
        lines.append("    params " + ", ".join(f"{k} = {v}" for k, v in spec["params"].items()))
    lines += [f"    {'if' if i == 0 else 'and'} {step(s)}" for i, s in enumerate(spec["when"])]
    for b in spec["then"] if isinstance(spec["then"], list) else [spec["then"]]:
        tests = " and ".join(step(s) for s in b.get("when", []))
        if spec["kind"] == "evaluate":
            what = f"{b['level']}: {b['message']}"
        elif spec["kind"] == "derive":
            what = f"{b['fact']} " + (f":= {b['value']}" if "value" in b else f"+= certainty * ({b['evidence']})")
        else:
            what = f"{b['title']}: " + "; ".join(
                (f"for {o['for']} in {o['in']}: " if "for" in o else "") + " ".join(
                    str(o[k]) for k in ("op", "id", "type", "dst", "values") if k in o) for o in b["ops"])
        lines.append(f"    then {f'[{tests}] ' if tests else ''}{what}")
    return "\n".join(lines)
