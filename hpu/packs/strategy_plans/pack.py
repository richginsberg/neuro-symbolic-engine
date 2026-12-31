"""The built-in pack. Everything that would import the engine itself is loaded when first used."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..protocol import DomainPack
from . import ontology, primitives


def _evaluator(*args: Any) -> Any:
    from .evaluator import UtilityFunction
    return UtilityFunction(*args)


def _ingest(text: str, **options: Any) -> Any:
    from ...ingest import ingest_text
    return ingest_text(text, **options)


def _expects(store: Any, facts: dict, node: str, level: str) -> float | None:
    """How likely the graded facts make it that an element runs into trouble, whatever kind it turns out to be."""
    fact = {"Action": "doubt", "Plan": "risk", "Objective": "risk"}.get(store.node(node)["type"])
    if fact is None or level not in ("invalid", "stale", "uncovered"):
        return None
    return min(1.0, max(0.0, facts.get(node, {}).get(fact, {}).get("value", 0.0)))


PACK = DomainPack.from_directory(
    Path(__file__).parent, node_types=ontology.NODE_TYPES, edge_types=ontology.EDGE_TYPES, id_prefix=ontology.ID_PREFIX, rank=ontology.RANK,
    primitives=primitives.PRIMITIVES, terms=ontology.TERMS, may_lack=ontology.may_lack, check_fields=ontology.check_fields,
    check_link=ontology.check_link, place=ontology.place, risks=primitives.rank_risks, evaluator=_evaluator, ingest_adapter=_ingest,
    outcome_evaluator=_expects)
