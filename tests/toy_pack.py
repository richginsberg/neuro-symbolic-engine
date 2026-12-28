"""A made-up domain with two node types, nothing like a business plan: jars of dough, and the shelves they stand on."""
from dataclasses import dataclass

from hpu.packs.protocol import DomainPack
from hpu.schema import field_of


@dataclass
class Jar:
    label: str = field_of("str")
    litres: float = field_of("number", minimum=0)
    fed_on: str = field_of("date", None)


@dataclass
class Shelf:
    label: str = field_of("str")
    holds: float = field_of("number", minimum=0)


def load_on(r, shelf):
    return sum(r.get(j, "litres") for j, _ in r.inn(shelf, "stands_on") if r.alive(j))


RULES = [
    {"id": "T-FULL", "layer": 0, "kind": "evaluate", "target_type": "Shelf", "when": [{"let": {"load": "load_on(self)"}}, "load > get(self, 'holds')"],
     "then": {"level": "violated", "message": "{get(self, 'label')} carries {num(load)} of {num(get(self, 'holds'))} litres", "degree": "saturate(load / get(self, 'holds') - 1)"}},
    {"id": "T-HUNGRY", "kind": "evaluate", "target_type": "Jar", "salience": 40, "params": {"days": 7},
     "when": ["get(self, 'fed_on') and meta('as_of') and days_between(get(self, 'fed_on'), meta('as_of')) > params.days"],
     "then": {"level": "stale", "message": "last fed on {get(self, 'fed_on')}"}},
    {"id": "T-FED-BY", "kind": "evaluate", "target_type": "Jar", "when": [{"edge": "self -split_from-> ?m"}, "state(m) == 'stale'"],
     "then": {"level": "stale", "message": "comes from {m}, which is hungry", "cause": "worst(m)"}},
    {"id": "T-SMALL", "kind": "derive", "target_type": "Jar", "when": ["get(self, 'litres') < 1"], "then": {"fact": "keeps_cold", "value": "True", "because": "under a litre"}},
    {"id": "T-MOVE", "kind": "repair", "target_type": "Shelf",
     "when": [{"each": "f", "in": "findings(self)"}, "f.level == 'violated'", {"edge": "?j -stands_on-> self"},
              {"each": "s", "in": "nodes('Shelf')"}, "s != self and load_on(s) + get(j, 'litres') <= get(s, 'holds')"],
     "then": {"title": "Move {j} to {s}", "rationale": "there is room", "ops": [{"op": "remove_edge", "id": "{j}", "type": "stands_on", "dst": "{self}"},
                                                                               {"op": "add_edge", "id": "{j}", "type": "stands_on", "dst": "{s}"}]}}]

PACK = DomainPack(
    "toy-jars", "1", {"Jar": Jar, "Shelf": Shelf}, {"stands_on": ({("Jar", "Shelf")}, {}), "split_from": ({("Jar", "Jar")}, {})},
    {"Jar": "J", "Shelf": "SH"}, {"Jar": 1, "Shelf": 2}, {"heuristics": RULES}, primitives={"load_on": (load_on, True)}, chain="split_from")

DOC = {"meta": {"as_of": "2027-03-10"}, "nodes": [
    {"id": "J1", "node": "Jar", "label": "mother", "litres": 0.5, "fed_on": "2027-03-08"}, {"id": "J2", "node": "Jar", "label": "rye", "litres": 2, "fed_on": "2027-03-09"},
    {"id": "J3", "node": "Jar", "label": "wheat", "litres": 3}, {"id": "SH1", "node": "Shelf", "label": "top", "holds": 4},
    {"id": "SH2", "node": "Shelf", "label": "bottom", "holds": 6}],
    "edges": [["J2", "split_from", "J1"], ["J1", "stands_on", "SH1"], ["J2", "stands_on", "SH1"], ["J3", "stands_on", "SH2"]]}
WHALE = {"id": "W-COLD", "kind": "evaluate", "target_type": "Jar", "salience": 60, "supersedes": ["T-HUNGRY"], "suppress": True,
         "requires_facts": ["keeps_cold"], "then": {"level": "warning", "message": "small and cold, so it can wait"}}
