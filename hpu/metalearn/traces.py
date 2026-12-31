"""What people did with findings and repairs, and what really happened: kept beside the plans, only ever added to.

A record does not say who acted, and leaves their notes out. The edits in it, and the snapshot it points to (a copy of the plan at that moment), do hold
whatever is in the plan, names included. Delete the file to delete them. Reading never changes a judgement: the engine does not look at any of this."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from ..hif import LEVELS
from ..storage import StoreError
from ..store import canonical

# dismiss and adopt are about memo sentences; wrong and missed are a person's word on a finding, and count as labels in a backtest
SIGNALS = ("dismiss", "adopt", "proposal", "rollback", "repair", "wrong", "missed")


@dataclass(frozen=True)
class TraceRecord:
    kind: str                     # one of SIGNALS
    at: str
    pack_hash: str                # the heuristics in force
    head: int = 0                 # how many changes the plan had seen
    snapshot: str | None = None   # the plan just before
    subject: str | None = None    # wrong and missed: which element, and at which level
    level: str | None = None
    rules: tuple[str, ...] = ()   # wrong: the heuristics that said so
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in SIGNALS:
            raise StoreError(f"unknown signal {self.kind!r} (known: {', '.join(SIGNALS)})")
        if self.kind in ("wrong", "missed"):
            _check_label(self)
        object.__setattr__(self, "rules", tuple(self.rules))


@dataclass(frozen=True)
class OutcomeRecord:
    """What really happened: was there this problem with this element of the plan in the snapshot?"""
    subject: str
    level: str
    real: bool
    at: str
    snapshot: str
    pack_hash: str

    def __post_init__(self) -> None:
        _check_label(self)
        if not isinstance(self.real, bool):
            raise StoreError("an outcome is either real or not")


def _check_label(r: Any) -> None:
    if r.level not in LEVELS:
        raise StoreError(f"level must be one of {', '.join(LEVELS)}")
    if not r.subject or not r.snapshot:
        raise StoreError("a label needs an element and a snapshot of the plan")


Record = TraceRecord | OutcomeRecord


def digest(document: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(document).encode()).hexdigest()


def _pack(r: Record) -> str:
    return canonical({"record": "trace" if isinstance(r, TraceRecord) else "outcome", **asdict(r)})


def _unpack(text: str) -> Record:
    d = json.loads(text)
    return {"trace": TraceRecord, "outcome": OutcomeRecord}[d.pop("record")](**d)


class TraceStore:
    """Records in the order they came, and snapshots by their hash. `damaged` counts what could not be read the last time."""
    damaged = 0

    @staticmethod
    def open(path: str | Path) -> "TraceStore":
        """A text file with one record a line for .jsonl, an SQLite database for any other name."""
        return JSONLTraceStore(path) if Path(path).suffix == ".jsonl" else SQLiteTraceStore(path)

    def add(self, record: Record, document: dict[str, Any] | None = None) -> None:
        """Append a record, with the plan document its snapshot stands for unless that is stored already."""
        if document is not None and digest(document) != record.snapshot:
            raise StoreError("the document is not the one the record names")
        self._write(_pack(record), record.snapshot if document is not None else None, canonical(document) if document is not None else None)

    def records(self) -> list[Record]:
        out, self.damaged = [], 0
        for text in self._read():
            try:
                out.append(_unpack(text))
            except (ValueError, KeyError, TypeError, AttributeError):
                self.damaged += 1
        return out

    def traces(self, *kinds: str) -> list[TraceRecord]:
        return [r for r in self.records() if isinstance(r, TraceRecord) and (not kinds or r.kind in kinds)]

    def outcomes(self) -> list[OutcomeRecord]:
        return [r for r in self.records() if isinstance(r, OutcomeRecord)]

    def document(self, name: str) -> dict[str, Any] | None:
        """The plan behind a snapshot, or None when it is missing or not what it was."""
        text = self._document(name)
        if text is None or hashlib.sha256(text.encode()).hexdigest() != name:
            return None
        return json.loads(text)

    def _write(self, record: str, name: str | None, document: str | None) -> None:
        raise NotImplementedError

    def _read(self) -> Iterator[str]:
        raise NotImplementedError

    def _document(self, name: str) -> str | None:
        raise NotImplementedError


class SQLiteTraceStore(TraceStore):
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _run(self, work: Any) -> Any:
        con = sqlite3.connect(self.path)
        try:
            with con:
                return work(con)
        except sqlite3.DatabaseError as err:
            raise StoreError(f"{self.path}: {err}") from None
        finally:
            con.close()

    def _write(self, record: str, name: str | None, document: str | None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

        def work(con: sqlite3.Connection) -> None:
            con.execute("CREATE TABLE IF NOT EXISTS traces(seq INTEGER PRIMARY KEY AUTOINCREMENT, record TEXT NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS snapshots(name TEXT PRIMARY KEY, document TEXT NOT NULL)")
            for table in ("traces", "snapshots"):
                for verb in ("UPDATE", "DELETE"):
                    con.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_{verb} BEFORE {verb} ON {table} BEGIN SELECT RAISE(ABORT, 'traces are only ever added to'); END")
            if name is not None:
                con.execute("INSERT INTO snapshots SELECT ?, ? WHERE NOT EXISTS (SELECT 1 FROM snapshots WHERE name = ?)", (name, document, name))
            con.execute("INSERT INTO traces(record) VALUES (?)", (record,))
        self._run(work)

    def _read(self) -> Iterator[str]:
        if not self.path.exists():
            return iter(())
        return iter([r for (r,) in self._run(lambda con: con.execute("SELECT record FROM traces ORDER BY seq").fetchall())])

    def _document(self, name: str) -> str | None:
        if not self.path.exists():
            return None
        row = self._run(lambda con: con.execute("SELECT document FROM snapshots WHERE name = ?", (name,)).fetchone())
        return row[0] if row else None


class JSONLTraceStore(TraceStore):
    """Readable with any tool. A line that was cut short is skipped and counted, and does not spoil the next one."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _lines(self) -> list[str]:
        return self.path.read_text(encoding="utf-8", errors="replace").split("\n") if self.path.exists() else []

    def _write(self, record: str, name: str | None, document: str | None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = record + "\n"
        if name is not None and self._document(name) is None:
            text = f'{{"document":{document},"snapshot":"{name}"}}\n' + text
        with open(self.path, "ab+") as f:
            if f.tell():
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    text = "\n" + text
            f.write(text.encode())

    def _read(self) -> Iterator[str]:
        return (x for x in self._lines() if x.strip() and not x.startswith('{"document":'))

    def _document(self, name: str) -> str | None:
        for line in self._lines():
            if line.startswith('{"document":') and line.endswith(f',"snapshot":"{name}"}}'):
                return line[len('{"document":'):-len(f',"snapshot":"{name}"}}')]
        return None


def labels(records: list[Record]) -> dict[str, dict[tuple[str, str], bool]]:
    """Snapshot -> (element, level) -> was it really a problem? What happened outranks what somebody said, and the later word the earlier."""
    said: dict[str, dict[tuple[str, str], bool]] = {}
    for r in records:
        if isinstance(r, TraceRecord) and r.kind in ("wrong", "missed"):
            said.setdefault(r.snapshot, {})[(r.subject, r.level)] = r.kind == "missed"
    for r in records:
        if isinstance(r, OutcomeRecord):
            said.setdefault(r.snapshot, {})[(r.subject, r.level)] = r.real
    return said
