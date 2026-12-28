"""The schema of the default domain, strategy plans. The machinery for any domain is in `schema.py`."""
from __future__ import annotations

from typing import Any

from .packs.strategy_plans.ontology import *  # noqa: F401,F403
from .packs.strategy_plans.ontology import EDGE_TYPES, ID_PREFIX, NODE_TYPES, PEOPLE_ONLY  # noqa: F401
from .schema import OntologyError, fields_of  # noqa: F401


def schema(node_type: str) -> dict[str, Any]:
    return fields_of(NODE_TYPES[node_type])
