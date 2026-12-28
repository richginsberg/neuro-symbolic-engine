"""The interpreter together with the primitives and rules of the default domain, strategy plans.

The interpreter itself is in `interpreter.py`, and knows no domain. Code about business plans imports from here."""
from __future__ import annotations

from .interpreter import (CORE_FUNCS, EPS, HARD, INTERPRETER, Finding, HeuristicError, Reader, Rule, RuleLayer, RuleStack, combine, compile_rule,
                          data_file, days, days_between, evaluate, is_fixed, num, overlay, portable, ramp, read_heuristics, saturate, show, tidy)
from .packs.registry import default_context
from .packs.strategy_plans.ontology import RANK
from .packs.strategy_plans.primitives import (_disjoint, bound, check, conflicts, consumers, cuts, demand, drawn, entered_once, excess, headroom,
                                              is_active, larger, overflow, overrun, parts, peak, progress, rank_risks, ready, spare,
                                              term_value, unmet, usage)

FUNCS = default_context().funcs
DEFAULT_STACK = default_context().stack
RULES = DEFAULT_STACK.rules
UTILITY = DEFAULT_STACK.utility
