"""Where a plan is kept. The engine produces rows and a list of what changed; a storage puts them somewhere.

SQLite is built in. Another backend needs only `read` and `write`, and can prove itself with
`hpu.storage_check.check(make)`, where make() returns a new, empty storage."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class StoreError(ValueError):
    pass


class ConflictError(StoreError):
    """The plan moved on since it was read. `since` holds the log entries made in between, when they are known."""

    def __init__(self, message: str, expected: int, actual: int, since: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.expected, self.actual, self.since = expected, actual, since or []


@dataclass
class Snapshot:
    """A whole plan as stored. All payloads are canonical JSON text."""
    chunks: list[tuple[str, int, str, str]]  # id, version, hash, payload
    log: list[str]                           # in order; its length is the head
    kv: dict[str, str]


@dataclass
class Batch:
    """One save. A storage applies all of it or none of it."""
    new: bool                                          # the plan must not exist yet
    expected_head: int                                 # log entries the writer had read; anything else is a conflict
    chunks: dict[str, tuple[int, str, str] | None]     # id -> version, hash, payload; None deletes
    log: list[tuple[int, str]]                         # sequence number from 1, entry
    kv: dict[str, str]                                 # replaces the keys it names


class Storage(Protocol):
    def read(self) -> Snapshot | None:
        """The stored plan, or None if there is none."""

    def write(self, batch: Batch) -> None:
        """Apply the batch atomically. Raise ConflictError if the head is not `expected_head`, and
        StoreError if `new` and the plan exists. Two writers with the same expected head: one must fail."""


class SQLiteStorage:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, SQLiteStorage) and other.path == self.path

    def __str__(self) -> str:
        return str(self.path)

    def read(self) -> Snapshot | None:
        if not self.path.exists():
            return None
        con = sqlite3.connect(self.path)
        try:
            con.isolation_level = None
            con.execute("BEGIN")  # one consistent view across the three tables
            return Snapshot(con.execute("SELECT id, version, hash, payload FROM chunks ORDER BY id").fetchall(),
                            [e for (e,) in con.execute("SELECT entry FROM log ORDER BY seq")],
                            dict(con.execute("SELECT k, v FROM kv")))
        except sqlite3.DatabaseError as err:
            raise StoreError(f"{self.path} is not an HPU database: {err}") from None
        finally:
            con.close()

    def write(self, batch: Batch) -> None:
        if batch.new and self.path.exists():
            raise StoreError(f"{self.path} already exists")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path)
        try:
            con.isolation_level = None
            con.execute("BEGIN IMMEDIATE")
            con.execute("CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, version INT, hash TEXT, payload TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS log(seq INTEGER PRIMARY KEY, entry TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT)")
            if batch.new and con.execute("SELECT 1 FROM kv LIMIT 1").fetchone():  # created since the check above
                raise StoreError(f"{self.path} already exists")
            head = con.execute("SELECT COALESCE(MAX(seq), 0) FROM log").fetchone()[0]
            if head != batch.expected_head:
                raise ConflictError(f"{self.path} was changed by another process; reload and retry", batch.expected_head, head,
                                    [json.loads(e) for (e,) in con.execute("SELECT entry FROM log WHERE seq > ? ORDER BY seq", (batch.expected_head,))])
            for c, row in batch.chunks.items():
                if row:
                    con.execute("INSERT OR REPLACE INTO chunks VALUES(?,?,?,?)", (c, *row))
                else:
                    con.execute("DELETE FROM chunks WHERE id=?", (c,))
            con.executemany("INSERT INTO log VALUES(?,?)", batch.log)
            con.executemany("INSERT OR REPLACE INTO kv VALUES(?,?)", batch.kv.items())
            con.execute("COMMIT")
        finally:
            con.close()  # an open transaction is rolled back
