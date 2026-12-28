"""Finding packs by name: the built-in one, then whatever installed packages offer under the entry point group `hpu.domain_packs`.

    [project.entry-points."hpu.domain_packs"]
    my-domain = "my_package.pack:PACK"
"""
from __future__ import annotations

from functools import lru_cache
from importlib.metadata import entry_points
from typing import Iterable

from ..hif import HeuristicError
from .protocol import DomainContext, DomainPack, build

GROUP = "hpu.domain_packs"
DEFAULT = "strategy-plans"


def available() -> list[str]:
    """Names of all packs that can be loaded. Nothing is imported to find out."""
    return sorted({DEFAULT, *(e.name for e in entry_points(group=GROUP))})


@lru_cache(maxsize=None)
def find(name: str) -> DomainPack:
    if name == DEFAULT:  # never from elsewhere, whatever else is installed under that name
        from .strategy_plans.pack import PACK
        return PACK
    offers = {e.value: e for e in entry_points(group=GROUP) if e.name == name}
    if not offers:
        raise HeuristicError(f"no domain pack {name!r} is installed (known: {', '.join(available())})")
    if len(offers) > 1:
        raise HeuristicError(f"several installed packages offer the domain pack {name!r}: {', '.join(sorted(offers))}")
    pack = next(iter(offers.values())).load()
    if not isinstance(pack, DomainPack) or pack.name != name:
        raise HeuristicError(f"the entry point for {name!r} is not a DomainPack of that name")
    return pack


@lru_cache(maxsize=32)
def _context(packs: tuple[DomainPack, ...]) -> DomainContext:
    return build(packs)


def context(packs: Iterable[str | DomainPack] | str | DomainPack | None = None) -> DomainContext:
    """The context for these packs, by name or as objects. The first one leads: it decides the wording of reports and what repairs cost."""
    packs = [DEFAULT] if packs is None else [packs] if isinstance(packs, (str, DomainPack)) else packs
    return _context(tuple(find(p) if isinstance(p, str) else p for p in packs))


def default_context() -> DomainContext:
    return context()
