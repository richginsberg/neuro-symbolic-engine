"""What an audit of a machine learning release is about.

A release ships models. A model is trained on datasets and has to meet requirements, each shown by an evaluation: a score on a dataset the model has not seen.
Datasets can be derived from one another, and what is wrong with one is then wrong with the other."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...schema import field_of

PURPOSES = ("quality", "safety", "fairness", "robustness")


@dataclass
class Dataset:
    name: str = field_of("str")
    allows: str = field_of("enum", "anything", ("anything", "research only", "nothing"))
    personal: bool = field_of("bool", False)            # holds data about people
    cleared_until: str | None = field_of("date", None)  # how long the consent or legal basis lasts
    rare: bool = field_of("bool", False)                # of something so rare that more examples cannot be had


@dataclass
class Evaluation:
    name: str = field_of("str")
    purpose: str = field_of("enum", enum=PURPOSES)
    score: float = field_of("number")
    at_least: float = field_of("number")
    examples: int = field_of("int", minimum=1)
    run_on: str = field_of("date")


@dataclass
class Model:
    name: str = field_of("str")
    trained_on_date: str = field_of("date")
    needs_safety: bool = field_of("bool", False)
    owner: str | None = field_of("str", None)


@dataclass
class Release:
    name: str = field_of("str")
    goes_out: str = field_of("date")
    commercial: bool = field_of("bool", True)
    approved_by: str | None = field_of("str", None)


NODE_TYPES = {"Dataset": Dataset, "Evaluation": Evaluation, "Model": Model, "Release": Release}
ID_PREFIX = {"Dataset": "DS", "Evaluation": "E", "Model": "M", "Release": "REL"}
RANK = {"Dataset": 1, "Evaluation": 2, "Model": 3, "Release": 4}
EDGE_TYPES: dict[str, tuple[set, dict]] = {
    "derived_from": ({("Dataset", "Dataset")}, {}),
    "trained_on": ({("Model", "Dataset")}, {}),
    "scored_on": ({("Evaluation", "Dataset")}, {}),
    "speaks_for": ({("Evaluation", "Model")}, {}),
    "ships": ({("Release", "Model")}, {}),
}


def check_fields(node_type: str, values: dict[str, Any]) -> str | None:
    if node_type == "Dataset" and values["cleared_until"] and not values["personal"]:
        return "only personal data needs a date it is cleared until"
    return None
