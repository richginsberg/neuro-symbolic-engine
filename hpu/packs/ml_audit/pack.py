"""A second domain, to show that nothing in the engine is about business plans: may this model go out, and do its tests still speak for it?

An example to learn from and to build on, not legal or compliance advice. Its thresholds are starting points."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..protocol import DomainPack
from . import ontology, primitives


def _evaluator(*args: Any) -> Any:
    from .evaluator import AuditCost
    return AuditCost(*args)


def _expects(store: Any, facts: dict, node: str, level: str) -> float | None:
    """How likely the graded facts make it that something does not hold up."""
    fact = {"Evaluation": "doubt", "Model": "doubt", "Release": "risk"}.get(store.node(node)["type"])
    if fact is None or level not in ("invalid", "stale", "uncovered"):
        return None
    return min(1.0, max(0.0, facts.get(node, {}).get(fact, {}).get("value", 0.0)))


PACK = DomainPack.from_directory(
    Path(__file__).parent, node_types=ontology.NODE_TYPES, edge_types=ontology.EDGE_TYPES, id_prefix=ontology.ID_PREFIX, rank=ontology.RANK,
    primitives=primitives.PRIMITIVES, check_fields=ontology.check_fields, risks=primitives.rank_releases, evaluator=_evaluator, outcome_evaluator=_expects)
