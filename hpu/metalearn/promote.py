"""The person's side of learning: what was proposed, who let it in, and the way back.

Nothing gets from a proposal into a plan except through `promote_candidate`, which wants a name and tries the candidate again on the spot. Every version of the
learned set is kept whole, so a rollback only moves a pointer, and a plan saved under a version can still be replayed under exactly that one."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..interpreter import RuleStack, portable
from ..packs.protocol import DomainContext
from ..storage import StoreError
from ..store import canonical
from .backtest import BacktestReport, ShadowBacktester
from .propose import Candidate, MissingPrimitiveRequest

if TYPE_CHECKING:
    from ..api import HPU


class NotPromoted(StoreError):
    """The candidate may not go in. `report` holds the backtest, if that is why."""

    def __init__(self, why: str, report: BacktestReport | None = None):
        self.report = report
        super().__init__(why)


@dataclass(frozen=True)
class Version:
    number: int
    pack_hash: str
    learned: list[dict[str, Any]]
    utility: dict[str, Any]
    by: str
    at: str
    note: str = ""
    candidate: str | None = None   # the one that made it; None for the set there was before


class _Events:
    """An SQLite file that is only ever added to. Several logs can share one."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _run(self, work: Any) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path)
        try:
            con.isolation_level = None
            con.execute("BEGIN IMMEDIATE")  # what is read here still holds when something is added
            con.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, body TEXT NOT NULL)")
            for verb in ("UPDATE", "DELETE"):
                con.execute(f"CREATE TRIGGER IF NOT EXISTS events_{verb} BEFORE {verb} ON events BEGIN SELECT RAISE(ABORT, 'this log is only ever added to'); END")
            out = work(con)
            con.execute("COMMIT")
            return out
        except sqlite3.DatabaseError as err:
            raise StoreError(f"{self.path}: {err}") from None
        finally:
            con.close()

    @staticmethod
    def _all(con: sqlite3.Connection, *kinds: str) -> list[tuple[str, dict]]:
        return [(k, json.loads(b)) for k, b in con.execute("SELECT kind, body FROM events ORDER BY seq") if k in kinds]

    @staticmethod
    def _add(con: sqlite3.Connection, kind: str, body: dict[str, Any]) -> None:
        con.execute("INSERT INTO events(kind, body) VALUES (?, ?)", (kind, canonical(body)))


class PrimitiveRequestStore(_Events):
    """Functions that models asked for. A person reads the list; nothing is ever built from it."""

    def add(self, request: MissingPrimitiveRequest) -> None:
        self._run(lambda con: None if any(b["name"] == request.name and b["cluster"] == request.cluster for _, b in self._all(con, "request"))
                  else self._add(con, "request", asdict(request)))

    def requests(self) -> list[MissingPrimitiveRequest]:
        return [MissingPrimitiveRequest(**b) for _, b in self._run(lambda con: self._all(con, "request"))] if self.path.exists() else []


class Layer2Registry(_Events):
    """Candidates and what became of them, the versions of the learned set, and which one is active."""

    # ---- candidates ----
    def submit(self, candidate: Candidate) -> str:
        """Queue a candidate for a person. The same one is queued once."""
        def work(con: sqlite3.Connection) -> str:
            if all(b["id"] != candidate.id for _, b in self._all(con, "candidate")):
                self._add(con, "candidate", {"id": candidate.id, "at": _now(), **asdict(candidate)})
            return candidate.id
        return self._run(work)

    def candidates(self, status: str | None = None) -> list[dict[str, Any]]:
        """Each with its status: waiting, promoted or rejected."""
        if not self.path.exists():
            return []
        events = self._run(lambda con: self._all(con, "candidate", "version", "rejected"))
        done = {b["candidate"]: "promoted" if k == "version" else "rejected" for k, b in events if k != "candidate" and b.get("candidate")}
        out = [{**b, "status": done.get(b["id"], "waiting")} for k, b in events if k == "candidate"]
        return [c for c in out if status in (None, c["status"])]

    def candidate(self, name: str) -> dict[str, Any]:
        for c in self.candidates():
            if c["id"] == name:
                return c
        raise StoreError(f"no candidate {name!r}")

    def reject(self, name: str, by: str, note: str = "") -> None:
        _person(by)
        if (status := self.candidate(name)["status"]) != "waiting":
            raise StoreError(f"candidate {name} was {status} already")
        self._run(lambda con: self._add(con, "rejected", {"candidate": name, "by": by, "note": note, "at": _now()}))

    # ---- versions ----
    def versions(self) -> list[Version]:
        return [Version(**{k: v for k, v in b.items() if k != "stack"}) for _, b in self._run(lambda con: self._all(con, "version"))] if self.path.exists() else []

    def active(self) -> Version | None:
        """The version in force, or None before the first promotion."""
        if not self.path.exists():
            return None
        events = self._run(lambda con: self._all(con, "version", "active"))
        return next((v for v in self.versions() if v.number == events[-1][1]["number"]), None) if events else None

    def history(self) -> list[dict[str, Any]]:
        """Who did what, in order."""
        events = self._run(lambda con: self._all(con, "version", "active", "rejected")) if self.path.exists() else []
        what = {"version": "made version", "active": "went back to version", "rejected": "rejected"}
        return [{"did": what[k], "which": b.get("number", b.get("candidate")), "by": b["by"], "at": b["at"], "note": b["note"]} for k, b in events]

    def stack(self, number: int, ctx: DomainContext | None = None) -> RuleStack:
        """The whole set as it was in that version, core and domain included."""
        for _, b in self._run(lambda con: self._all(con, "version")) if self.path.exists() else []:
            if b["number"] == number:
                d = b["stack"]
                stack = RuleStack(d["core"], d["domain"], d["utility"], d["learned"], d["learned_utility"], ctx=ctx)
                if stack.pack_hash != b["pack_hash"]:
                    raise StoreError(f"version {number} no longer gives {b['pack_hash'][:12]}: it was altered, or this engine runs it differently")
                return stack
        raise StoreError(f"there is no version {number}")

    def _version(self, con: sqlite3.Connection, stack: RuleStack, by: str, note: str, candidate: str | None) -> int:
        number = max((b["number"] for _, b in self._all(con, "version")), default=-1) + 1
        self._add(con, "version", {"number": number, "pack_hash": stack.pack_hash, "learned": portable(stack.learned), "utility": stack.learned_utility, "by": by, "at": _now(),
                                   "note": note, "candidate": candidate, "stack": stack.to_dict()})
        return number


def promote_candidate(registry: Layer2Registry, name: str, tester: ShadowBacktester, by: str, note: str = "") -> Version:
    """Let a waiting candidate into the learned set, as a new version. `tester` holds the set now in force; the candidate has to pass all four gates against it
    again, or for a compressed set give the same answers again, because the set or the traces may have changed since it was proposed. Plans get it with `install`."""
    _person(by)
    c = registry.candidate(name)
    if c["status"] != "waiting":
        raise NotPromoted(f"candidate {name} was {c['status']} already")
    active, base = registry.active(), tester.base
    if active and not _same(active, base):
        raise NotPromoted(f"the learned heuristics given are not those of version {active.number}, which is active; install that first")
    if c["record"]["id"] in base.rules:
        raise NotPromoted(f"{c['record']['id']} exists already")
    if "heuristics" in c["record"]:  # the learned set said more briefly: it has to be the same answers, not better ones
        from .compress import Tier3Compressor
        stack, report = Tier3Compressor(tester.traces, base, c["record"].get("least", 3), tester.limits).again(c["record"])
        if not report.passed:
            raise NotPromoted(report.why, report)
    else:
        report = tester.run(c["record"])
        if not report.passed:
            raise NotPromoted("it no longer passes the backtest", report)
        stack, _ = tester.lay(c["record"])

    def work(con: sqlite3.Connection) -> int:
        if any(b.get("candidate") == name for _, b in registry._all(con, "version", "rejected")):
            raise NotPromoted(f"candidate {name} was decided on by somebody else just now")
        events = registry._all(con, "version", "active")
        if (events[-1][1]["number"] if events else None) != (active.number if active else None):
            raise NotPromoted("another version became active just now; try again")
        if not active:
            registry._version(con, base, by, "the set there was before", None)
        return registry._version(con, stack, by, note, name)
    number = registry._run(work)
    return next(v for v in registry.versions() if v.number == number)


def rollback_layer2(registry: Layer2Registry, number: int, by: str, note: str = "") -> Version:
    """Make another version the active one again. Nothing is deleted, and plans saved under the present version can still be replayed under it."""
    _person(by)
    now, to = registry.active(), next((v for v in registry.versions() if v.number == number), None)
    if to is None:
        raise StoreError(f"there is no version {number}")
    if now.number == number:
        raise StoreError(f"version {number} is active already")
    registry._run(lambda con: registry._add(con, "active", {"number": number, "by": by, "note": note, "at": _now()}))
    return to


def install(hpu: "HPU", registry: Layer2Registry) -> Any:
    """Judge a plan by the active version from now on, over the plan's own core and domain heuristics. Logged on the plan. None when it already is."""
    v = registry.active()
    if v is None or _same(v, hpu.stack):
        return None
    return hpu.use_learned(v.learned, v.utility, f"heuristics: learned set, version {v.number}")


def _same(v: Version, stack: RuleStack) -> bool:
    """The learned part only: the engine's own heuristics may be newer than the version."""
    return canonical([v.learned, v.utility]) == canonical([portable(stack.learned), stack.learned_utility])


def _person(by: Any) -> None:
    if not isinstance(by, str) or not by.strip():
        raise StoreError("say who decides this")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
