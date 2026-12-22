"""What every storage backend must do. Run it from your backend's tests: check(make), where each make() call
returns a storage for a new plan that does not exist yet."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from .api import HPU
from .rules import data_file
from .storage import Batch, ConflictError, Storage, StoreError


def check(make: Callable[[], Storage]) -> None:
    _round_trip(make())
    _conflict(make())
    _all_or_nothing(make())
    _race(make())


def _new(storage: Storage) -> HPU:
    assert storage.read() is None, "a new storage must read as None"
    hpu = HPU.load(data_file("seed_plan.json"), actor="ann")
    hpu.save(storage)
    return hpu


def _round_trip(storage: Storage) -> None:
    hpu = _new(storage)
    hpu.edit_objective("O3", target_value="4.4M")
    hpu.remove_action(hpu.store.ids("Action")[-1])
    hpu.propose()
    hpu.save()
    again = HPU.load(storage)
    assert again.store.to_document() == hpu.store.to_document() and again.store.hashes == hpu.store.hashes
    assert again.history() == hpu.history() and again.history()[0]["actor"] == "ann"
    assert again.proposals == hpu.proposals and again.verify()
    try:
        HPU.load(data_file("seed_plan.json")).save(storage)
    except StoreError:
        return
    raise AssertionError("creating a plan over an existing one must fail")


def _conflict(storage: Storage) -> None:
    _new(storage)
    a, b = HPU.load(storage, actor="ann"), HPU.load(storage, actor="bob")
    a.edit_objective("O1", priority=2)
    a.save()
    b.edit_objective("O2", priority=2)
    try:
        b.save()
    except ConflictError as err:
        assert (err.expected, err.actual) == (0, 1) and [e["actor"] for e in err.since] == ["ann"]
    else:
        raise AssertionError("a stale writer must be refused")
    assert HPU.load(storage).history() == a.history(), "a refused write must leave no trace"


def _all_or_nothing(storage: Storage) -> None:
    _new(storage)
    before = storage.read()
    try:  # the second log row repeats a sequence number, after everything else was written
        storage.write(Batch(False, 0, {"x": (1, "h", "{}")}, [(1, "{}"), (1, "{}")], {"x": "1"}))
    except Exception:
        pass
    else:
        raise AssertionError("a repeated sequence number must fail")
    assert storage.read() == before, "a failed write must leave no trace"


def _race(storage: Storage) -> None:
    _new(storage)
    writers = [HPU.load(storage) for _ in range(4)]
    for k, w in enumerate(writers):
        w.edit_objective("O1", priority=k + 2)

    def save(w: HPU) -> bool:
        try:
            w.save()
            return True
        except ConflictError:
            return False
    with ThreadPoolExecutor(4) as pool:
        won = list(pool.map(save, writers))
    assert sum(won) == 1 and len(HPU.load(storage).history()) == 1, "exactly one of several simultaneous writers may win"
