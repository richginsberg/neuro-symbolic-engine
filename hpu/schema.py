"""Node and link schemas for any domain: field kinds, and write-time validation against a DomainContext.

A pack's node types are dataclasses whose fields are made with `field_of`. The store keeps plain dicts of field values; everything
written to it goes through `validate_node` and `validate_edge` first."""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import MISSING, field, fields
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .packs.protocol import DomainContext

KINDS = ("str", "bool", "enum", "number", "int", "amount", "date", "window", "expr", "exprs")


class OntologyError(ValueError):
    """One or more ontology violations. `errors` is a list of readable reasons."""

    def __init__(self, errors: list[str] | str):
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__("; ".join(self.errors))


def field_of(kind: str, default: Any = MISSING, enum: tuple[str, ...] = (), minimum: float | None = None):
    """A schema field. With no default the field is required; default None means optional."""
    meta = {"kind": kind, "enum": enum, "min": minimum}
    if isinstance(default, (list, dict)):
        return field(default_factory=lambda: type(default)(default), metadata=meta)
    if default is MISSING:
        return field(metadata=meta)
    return field(default=default, metadata=meta)


def fields_of(node_class: type) -> dict[str, Any]:
    return {f.name: f for f in fields(node_class)}


def _is_date(v: Any) -> bool:
    if not isinstance(v, str) or len(v) != 10:
        return False
    try:
        dt.date.fromisoformat(v)
        return True
    except ValueError:
        return False


def check_value(kind: str, v: Any, enum=(), minimum=None, parse: Callable[[Any], Any] | None = None) -> str | None:
    """Return a problem description, or None when `v` is a valid `kind`."""
    if kind == "str":
        return None if isinstance(v, str) and v.strip() else "must be a non-empty string"
    if kind == "bool":
        return None if isinstance(v, bool) else "must be true or false"
    if kind == "enum":
        return None if v in enum else f"must be one of {', '.join(enum)}"
    if kind in ("number", "int", "amount"):
        ok = isinstance(v, int if kind == "int" else (int, float)) and not isinstance(v, bool)
        if not ok or not math.isfinite(v):
            return "must be an integer" if kind == "int" else "must be a finite number"
        low = 0 if kind == "amount" else minimum
        return f"must be >= {low}" if low is not None and v < low else None
    if kind == "date":
        return None if _is_date(v) else "must be a date (YYYY-MM-DD)"
    if kind == "window":
        ok = isinstance(v, list) and len(v) == 2 and all(map(_is_date, v)) and v[0] <= v[1]
        return None if ok else "must be [start, end] dates in order"
    if kind in ("expr", "exprs"):
        if kind == "exprs" and not isinstance(v, list):
            return "must be a list of expressions"
        for e in ([v] if kind == "expr" else v):
            try:
                parse(e)
            except ValueError as err:
                return str(err)
        return None
    raise AssertionError(kind)


def validate_node(ctx: "DomainContext", node_type: str, values: dict[str, Any], label: str = "node") -> dict[str, Any]:
    """Check a full set of field values; return them with defaults filled in."""
    if node_type not in ctx.node_types:
        raise OntologyError(f"{label}: unknown node type {node_type!r}")
    spec, errors, out = ctx.schemas[node_type], [], {}
    undated = ctx.may_lack(node_type, values)
    for name in sorted(set(values) - set(spec)):
        errors.append(f"{label}: {node_type} has no field {name!r} (fields: {', '.join(spec)})")
    for name, f in spec.items():
        if name in values:
            v = values[name]
        elif name in undated:
            v = None
        elif f.default_factory is not MISSING:
            v = f.default_factory()
        elif f.default is not MISSING:
            v = f.default
        else:
            errors.append(f"{label}: missing required field {name!r}")
            continue
        if not (v is None and (f.default is None or name in undated)):  # None is valid only for optional fields
            problem = check_value(f.metadata["kind"], v, f.metadata["enum"], f.metadata["min"], ctx.parse)
            if problem:
                errors.append(f"{label}.{name}: {problem}, got {v!r}")
        out[name] = v
    if not errors and (problem := ctx.check_fields(node_type, out)):
        errors.append(f"{label}: {problem}")
    if errors:
        raise OntologyError(errors)
    return out


def validate_edge(ctx: "DomainContext", etype: str, src: str, src_type: str, dst: str, dst_type: str,
                  attrs: dict[str, Any]) -> None:
    label = f"{src} -{etype}-> {dst}"
    if etype not in ctx.edge_types:
        raise OntologyError(f"{label}: unknown edge type {etype!r}")
    pairs, spec = ctx.edge_types[etype]
    errors = []
    if (src_type, dst_type) not in pairs:
        allowed = ", ".join(sorted(f"{a}->{b}" for a, b in pairs))
        errors.append(f"{label}: {src_type}->{dst_type} not allowed (allowed: {allowed})")
    for name in sorted(set(attrs) - set(spec)):
        errors.append(f"{label}: unknown attribute {name!r}")
    for name, (kind, required) in spec.items():
        if name in attrs:
            if problem := check_value(kind, attrs[name], parse=ctx.parse):
                errors.append(f"{label}.{name}: {problem}, got {attrs[name]!r}")
        elif required:
            errors.append(f"{label}: missing required attribute {name!r}")
    if errors:
        raise OntologyError(errors)
