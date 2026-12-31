"""What a domain pack is, and the immutable context the engine makes of one or more of them.

A pack supplies node and edge types, rules, and the primitives those rules may call. The engine keeps nothing about a domain in module
globals, so two plans with different packs can live side by side in one process.

Primitives must be pure: the same plan must always give the same answer, so no clock, randomness, files or network, and the plan is read only
through the `Reader`, which records what was looked at. Python cannot enforce that; a pack is code you install and trust like any other."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Mapping

from ..expr import language
from ..hif import HeuristicError, Vocabulary
from ..interpreter import CORE_FUNCS, RuleStack, read_heuristics
from ..schema import KINDS, OntologyError, fields_of
from ..storage import StoreError

if TYPE_CHECKING:
    from ..store import Store

# What repairs cost in a domain that sets no weights of its own.
UTILITY = {"unresolved": {"uncovered": 60, "violated": 25, "conflict": 25, "invalid": 8, "violated_soft": 4, "stale": 3, "warning": 1},
           "edit": 1, "assumption": 3}
WORDS = {"flow": "results flow from types of a lower rank to types of a higher one", "uncovered": "Uncovered", "healthy": "No problems.",
         "at_risk": "Most at risk (graded)"}


@dataclass(frozen=True, eq=False)
class DomainPack:
    name: str
    version: str                                       # raise it when a type or primitive changes what a rule answers: it is part of every pack hash
    node_types: Mapping[str, type]                     # dataclasses whose fields are made with hpu.schema.field_of
    edge_types: Mapping[str, tuple[set, dict]]         # type -> (allowed (source, target) pairs, {attribute: (kind, required)})
    id_prefix: Mapping[str, str]                       # node type -> the start of its ids
    rank: Mapping[str, int]                            # node type -> stratum; results flow from lower to higher
    heuristics: Mapping[str, Any] = field(default_factory=dict)  # {heuristics: [...], utility: {...}}; records with layer 0 are invariants
    description: str = ""
    primitives: Mapping[str, tuple[Callable, bool]] = field(default_factory=dict)  # name -> (function, takes the Reader first)
    terms: Mapping[str, tuple[str, str]] = field(default_factory=dict)  # of its constraint language, if it has one (see hpu.expr)
    chain: str | None = None                           # the edge type along which results may flow within a rank; kept free of loops
    commitments: tuple[str, ...] | None = None         # types whose invalid or stale findings are reported; all of them unless given
    words: Mapping[str, str] = field(default_factory=dict)  # how a report puts things, see WORDS
    may_lack: Callable[[str, dict], set[str]] | None = None  # required fields these values may do without
    check_fields: Callable[[str, dict], str | None] | None = None  # what is wrong with a node beyond single fields
    check_link: Callable[..., None] | None = None      # (store, src, type, dst, attributes): raises when a link is not allowed
    place: Callable[..., dict[str, str]] | None = None  # (store, new nodes, links) -> the chunk each new node is stored in
    risks: Callable[..., list[dict]] | None = None     # (store, facts) -> [{id, risk 0..1, because: [text]}], worst first
    evaluator: Callable[..., Any] | None = None        # what repairs cost, see hpu.search.Evaluator
    ingest_adapter: Callable[..., Any] | None = None   # prose to a plan
    outcome_evaluator: Callable[..., float | None] | None = None  # (store, facts, node, level) -> how likely the graded facts make that problem, 0..1

    @classmethod
    def from_directory(cls, path: Path, **parts: Any) -> "DomainPack":
        """A pack whose name, version, wording and rules are in `pack.json` and the files it names. All records in its `invariants` file belong to layer 0."""
        manifest = json.loads((path / "pack.json").read_text())
        if unknown := sorted(set(manifest) - {"name", "version", "description", "heuristics", "invariants", "chain", "commitments", "words"}):
            raise HeuristicError(f"{path / 'pack.json'}: unknown entries {', '.join(unknown)}")
        rules = read_heuristics(path / manifest.pop("heuristics")) if "heuristics" in manifest else {}
        if "invariants" in manifest:
            fixed = read_heuristics(path / manifest.pop("invariants"))["heuristics"]
            rules = {**rules, "heuristics": [{**r, "layer": 0} for r in fixed] + rules.get("heuristics", [])}
        if "commitments" in manifest:
            manifest["commitments"] = tuple(manifest["commitments"])
        return cls(**{"heuristics": rules, **manifest, **parts})


@dataclass(frozen=True, eq=False)
class DomainContext:
    """One or more packs, checked and merged. Make it with `build`."""
    packs: tuple[DomainPack, ...]
    node_types: Mapping[str, type]
    edge_types: Mapping[str, tuple[set, dict]]
    id_prefix: Mapping[str, str]
    rank: Mapping[str, int]
    funcs: Vocabulary
    parse: Callable[[Any], Any]
    chains: tuple[str, ...]
    commitments: tuple[str, ...]
    words: Mapping[str, str]
    _owner: Mapping[str, DomainPack]                   # node or edge type -> its pack

    @cached_property
    def names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.packs)

    @cached_property
    def versions(self) -> dict[str, str]:
        return {p.name: p.version for p in self.packs}

    @cached_property
    def schemas(self) -> dict[str, dict[str, Any]]:
        return {t: fields_of(c) for t, c in self.node_types.items()}

    @cached_property
    def expr_fields(self) -> dict[str, list[tuple[str, bool]]]:
        """Node type -> its fields that hold expressions, and whether each is a list."""
        return {t: [(n, f.metadata["kind"] == "exprs") for n, f in s.items() if f.metadata["kind"] in ("expr", "exprs")] for t, s in self.schemas.items()}

    @cached_property
    def stack(self) -> RuleStack:
        """Core and domain rules of all packs. The first pack decides what repairs cost."""
        records = [{**r, "layer": 0 if r.get("layer") == 0 else 1} for p in self.packs for r in p.heuristics.get("heuristics", [])]
        return RuleStack([r for r in records if r["layer"] == 0], [r for r in records if r["layer"] == 1],
                         self.packs[0].heuristics.get("utility") or UTILITY, ctx=self)

    # ---- what a pack may add to the schema ----
    def may_lack(self, node_type: str, values: dict) -> set[str]:
        hook = self._owner[node_type].may_lack
        return hook(node_type, values) if hook else set()

    def check_fields(self, node_type: str, values: dict) -> str | None:
        hook = self._owner[node_type].check_fields
        return hook(node_type, values) if hook else None

    def check_link(self, store: "Store", src: str, etype: str, dst: str, attrs: dict) -> None:
        if hook := self._owner[etype].check_link:
            hook(store, src, etype, dst, attrs)

    def place(self, store: "Store", new: dict[str, str], links: list[tuple[str, str, str, dict]]) -> dict[str, str]:
        homes: dict[str, str] = {}
        for p in self.packs:
            mine = {n: t for n, t in new.items() if self._owner.get(t) is p}
            if mine:
                homes |= (p.place or self._place)(store, mine, [e for e in links if self._owner.get(e[1]) is p])
        return homes | {n: "shared:cross" for n in new if n not in homes}  # an unknown type, which the store then refuses

    def _place(self, store: "Store", new: dict[str, str], links: list[tuple[str, str, str, dict]]) -> dict[str, str]:
        """For a pack that does not say: nodes of its highest rank get a chunk each, and others join the one they are linked to, if it is one."""
        pack = self._owner[next(iter(new.values()))]
        top, homes = max(pack.rank.values()), {}
        for n, t in sorted(new.items(), key=lambda x: -self.rank[x[1]]):
            if self.rank[t] == top:
                homes[n] = f"{t.lower()}:{n}"
                continue
            near = {homes.get(x) or (store.node(x)["chunk"] if x in store else None) for a, _, b, _ in links if n in (a, b) for x in (a, b) if x != n}
            homes[n] = near.pop() if len(near := near - {None}) == 1 else "shared:cross"
        return homes

    def risks(self, store: "Store", facts: dict) -> list[dict]:
        return [x for p in self.packs if p.risks for x in p.risks(store, facts)]

    # ---- optional parts ----
    def has(self, pack: str) -> bool:
        return pack in self.names

    def need(self, part: str) -> Callable[..., Any]:
        """An optional part of the first pack that has it, such as 'ingest_adapter'."""
        for p in self.packs:
            if hook := getattr(p, part):
                return hook
        raise StoreError(f"{' and '.join(self.names)} has no {part.replace('_', ' ')}")


def build(packs: tuple[DomainPack, ...]) -> DomainContext:
    """Check packs and merge them. Names of types, edges, prefixes, terms and primitives must be unique across all of them."""
    if not packs:
        raise HeuristicError("a plan needs at least one domain pack")
    taken: dict[tuple[str, str], str] = {("primitive", n): "the core" for n in CORE_FUNCS}

    def claim(pack: DomainPack, kind: str, names: Any) -> None:
        for n in names:
            if (kind, n) in taken:
                raise HeuristicError(f"{pack.name}: the {kind} {n!r} is already defined by {taken[(kind, n)]}")
            taken[(kind, n)] = pack.name
    for p in packs:
        claim(p, "pack", [p.name])
        claim(p, "node type", p.node_types)
        claim(p, "edge type", p.edge_types)
        claim(p, "id prefix", p.id_prefix.values())
        claim(p, "term", p.terms)
        claim(p, "primitive", p.primitives)
        claim(p, "heuristic", [r.get("id") for r in p.heuristics.get("heuristics", [])])
        _check(p)
        if p is not packs[0] and (p.heuristics.get("utility") or p.evaluator):
            raise HeuristicError(f"{p.name}: only the first pack, {packs[0].name}, can say what repairs cost")
    merged = lambda part: MappingProxyType({k: v for p in packs for k, v in getattr(p, part).items()})
    nodes, edges, parse = merged("node_types"), merged("edge_types"), language(merged("terms"))
    return DomainContext(
        packs, nodes, edges, merged("id_prefix"), merged("rank"), Vocabulary({**CORE_FUNCS, **merged("primitives")}, nodes, edges, parse), parse,
        tuple(p.chain for p in packs if p.chain), tuple(t for p in packs for t in (p.node_types if p.commitments is None else p.commitments)),
        MappingProxyType({**WORDS, **packs[0].words}), MappingProxyType({t: p for p in packs for t in (*p.node_types, *p.edge_types)}))


def _check(p: DomainPack) -> None:
    bad = lambda why: HeuristicError(f"{p.name}: {why}")
    if not p.name or not isinstance(p.version, str) or not p.version:
        raise bad("a pack needs a name, and a version as text")
    if not p.node_types:
        raise bad("a pack needs node types")
    for part in ("id_prefix", "rank"):
        if set(getattr(p, part)) != set(p.node_types):
            raise bad(f"{part} must name exactly the node types")
    if len(set(p.id_prefix.values())) < len(p.id_prefix):
        raise bad("two node types share an id prefix")
    for t, c in p.node_types.items():
        for name, f in fields_of(c).items():
            if f.metadata.get("kind") not in KINDS:
                raise bad(f"{t}.{name} must be made with hpu.schema.field_of, of a kind in {', '.join(KINDS)}")
    for e, (pairs, attrs) in p.edge_types.items():
        if "|" in e or not pairs or any(t not in p.node_types for pair in pairs for t in pair):
            raise bad(f"edge type {e!r} must join node types of its own pack")
        if any(kind not in KINDS or kind == "enum" for kind, _ in attrs.values()):
            raise bad(f"edge type {e!r} has an attribute of an unknown kind")
    if p.chain is not None and p.chain not in p.edge_types:
        raise bad(f"its chain {p.chain!r} is not one of its edge types")
    if set(p.commitments or ()) - set(p.node_types):
        raise bad("commitments must be node types")
    if set(p.words) - set(WORDS):
        raise bad(f"words may set {', '.join(WORDS)}")
    if any(t not in p.node_types or kind not in ("number", "date", "bool") for t, kind in p.terms.values()):
        raise bad("a term needs a node type and one of number, date or bool")
    for name, v in p.primitives.items():
        if not name.isidentifier() or not (isinstance(v, tuple) and len(v) == 2 and callable(v[0]) and isinstance(v[1], bool)):
            raise bad(f"primitive {name!r} must be (function, takes the Reader)")


__all__ = ["DomainContext", "DomainPack", "OntologyError", "build"]
