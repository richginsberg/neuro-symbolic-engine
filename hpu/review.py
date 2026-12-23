"""A person's decisions about the sentences an ingestion left open. They act on the stored result: nothing is
extracted again, so what was judged is what the person saw."""
from __future__ import annotations

import copy
import datetime as dt
from typing import Any, Iterable

from .storage import StoreError


class IngestError(ValueError):
    pass


class DismissError(IngestError, StoreError):
    """The numbers given are not open, or not discarded. The caller's mistake, so a model is not asked to correct it."""


def open_sentences(record: dict[str, Any]) -> list[int]:
    return sorted({d["sentence"] for d in record.get("review", [])} | set(record.get("missing_from", [])))


def reopen(record: dict[str, Any], sentences: Iterable[int], actor: str | None = None, note: str = "") -> dict[str, Any]:
    """The ingestion record with these discarded sentences sent back to review, by a person who thinks they matter."""
    chosen = sorted(set(sentences))
    if wrong := sorted(set(chosen) - {d["sentence"] for d in record.get("discards", [])}):
        raise DismissError(f"cannot send back {wrong}: only discarded sentences can be sent back to review")
    rec, at = copy.deepcopy(record), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    back = [d for d in rec["discards"] if d["sentence"] in chosen]
    for d in back:
        rec.setdefault("decisions", []).append({"sentence": d["sentence"], "decision": "reopened", "actor": actor, "note": note, "at": at,
                                                "was": [f"{d['category']}: {d['reason']}"]})
    rec["discards"] = [d for d in rec["discards"] if d["sentence"] not in chosen]
    rec["review"] = sorted(rec["review"] + [{**d, "category": "review", "reason": f"sent back to review by a person (was {d['category']}: {d['reason']})"}
                                            for d in back], key=lambda d: d["sentence"])
    return _totals(rec)


def dismiss(record: dict[str, Any], sentences: Iterable[int], actor: str | None = None, note: str = "") -> dict[str, Any]:
    """The ingestion record with these sentences settled. The original is not changed."""
    chosen = sorted(set(sentences))
    if wrong := sorted(set(chosen) - set(open_sentences(record))):
        raise DismissError(f"cannot dismiss {wrong}: only sentences that need review, or whose figures are missing, can be dismissed")
    rec, at = copy.deepcopy(record), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    if len(rec["missing"]) != len(rec["missing_from"]):
        raise StoreError("this record does not say which sentence each missing figure is in; ingest the memo again")
    figures = list(zip(rec["missing_from"], rec["missing"]))
    for n in chosen:
        reasons = [d["reason"] for d in rec["review"] if d["sentence"] == n] + [f"missing {m}" for k, m in figures if k == n]
        rec.setdefault("decisions", []).append({"sentence": n, "decision": "dismissed", "actor": actor, "note": note, "at": at, "was": reasons})
    rec["discards"] = sorted(rec["discards"] + [
        {**d, "category": "low_value", "reason": f"dismissed by a person ({d['reason']})"} for d in rec["review"] if d["sentence"] in chosen],
        key=lambda d: d["sentence"])
    rec["review"] = [d for d in rec["review"] if d["sentence"] not in chosen]
    rec["missing"] = [m for n, m in figures if n not in chosen]
    rec["missing_from"] = [n for n, _ in figures if n not in chosen]
    return _totals(rec)


def _totals(rec: dict[str, Any]) -> dict[str, Any]:
    if "retained" in rec:  # a saved record also carries totals
        rec["retained"] = not (rec["review"] or rec["missing"])
        rec["by_category"] = {c: sum(d["category"] == c for d in rec["discards"]) for c in rec["by_category"]}
    return rec
