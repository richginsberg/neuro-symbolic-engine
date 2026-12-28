"""Constraint expression language. A tiny grammar, parsed with regexes; never `eval`. Which terms there are is up to the domain;
`parse` knows those of business plans:

    expression := term OP (term | number | date)   |   holds(ID)
    term       := usage(R) | peak(R) | capacity(R) | finish(A) | start(A)
                | metric(M) | target(O) | deadline(O)
    OP         := <= | < | >= | > | ==
"""
from __future__ import annotations

import datetime as dt
import math
import operator
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Mapping

from .packs.strategy_plans.ontology import TERMS

OPS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt, "==": operator.eq}
_TERM = re.compile(r"(\w+)\(\s*([\w.\-]+)\s*\)")
_SPLIT = re.compile(r"(<=|>=|==|<|>)")


class ExprError(ValueError):
    pass


@dataclass(frozen=True)
class Term:
    fn: str
    ref: str

    def __str__(self) -> str:
        return f"{self.fn}({self.ref})"


@dataclass(frozen=True)
class Expr:
    text: str
    left: Term
    op: str | None = None          # None for the bare holds(H) form
    right: Term | float | str | None = None
    refs: tuple[tuple[str, str], ...] = ()  # (node id, required node type) for everything it mentions


def _term(text: str, terms: Mapping[str, tuple[str, str]]) -> Term | None:
    m = _TERM.fullmatch(text.strip())
    if not m:
        return None
    if m[1] not in terms:
        raise ExprError(f"unknown function {m[1]!r} (known: {', '.join(terms)})")
    return Term(m[1], m[2])


def _read(text: str, terms: Mapping[str, tuple[str, str]]) -> Expr:
    made = lambda left, op=None, right=None: Expr(text, left, op, right, tuple((t.ref, terms[t.fn][0]) for t in (left, right) if isinstance(t, Term)))
    parts = [p.strip() for p in _SPLIT.split(text)]
    left = _term(parts[0], terms)
    if left is None:
        raise ExprError(f"cannot parse expression {text!r}")
    kind = terms[left.fn][1]
    if len(parts) == 1:
        if kind != "bool":
            raise ExprError(f"{text!r} needs a comparison")
        return made(left)
    if len(parts) != 3 or kind == "bool":
        raise ExprError(f"cannot parse expression {text!r}")
    right: Term | float | str | None = _term(parts[2], terms)
    if isinstance(right, Term):
        if terms[right.fn][1] != kind:
            raise ExprError(f"{text!r} compares a {kind} with a {terms[right.fn][1]}")
    elif kind == "number":
        try:
            right = float(parts[2])
        except ValueError:
            right = math.nan
        if not math.isfinite(right):
            raise ExprError(f"{text!r}: right side must be a number")
    else:
        try:
            right = dt.date.fromisoformat(parts[2]).isoformat()
        except ValueError:
            raise ExprError(f"{text!r}: right side must be a date (YYYY-MM-DD)") from None
    return made(left, parts[1], right)


def language(terms: Mapping[str, tuple[str, str]]) -> Callable[[object], Expr]:
    """The parser for a set of terms: name -> (node type of its argument, 'number', 'date' or 'bool')."""
    read = lru_cache(maxsize=4096)(lambda text: _read(text, terms))

    def parse(text: object) -> Expr:
        if not isinstance(text, str):
            raise ExprError(f"expression must be text, got {text!r}")
        return read(text)
    return parse


parse = language(TERMS)
