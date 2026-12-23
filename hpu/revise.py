"""Reading a memo that is a new version of one read before.

A model asked to read a whole memo again answers a little differently everywhere, also where nothing changed. So what it made of the unchanged sentences is
carried over, and it is asked only about the sentences that changed. Its answer can touch only what came from those, or from their paragraphs.

A reading is JSON: {"text": the memo, "asked": which instructions were used, "answer": the model's graph as accepted, "looks": its second look by sentence}."""
from __future__ import annotations

import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from .review import IngestError
from .store import canonical

ALIKE = 0.75  # with fewer unchanged sentences than this it is another memo, and is read as one

RULES = ("\nThis memo is a new version of one you compiled before. You get your graph of it, and the numbers of the sentences that are new or changed. Reply with only "
         'what changes, as one JSON object: {"nodes": [...], "edges": [...], "provenance": {...}, "discards": [...], "gone": [element ids]}. '
         "Account for each new or changed sentence, in provenance or discards. A new element gets an id that is not in use. An element listed for checking goes in nodes, "
         "complete and under its own id, changed only where the new text says something else, with its provenance; or in gone, if nothing in the memo supports it "
         "any more. Say nothing about the rest: it stays as it is.")


@dataclass
class Carried:
    """What is left of an earlier reading, with the numbers the sentences have now."""
    answer: dict[str, Any]
    looks: dict[int, tuple[float, str]]
    changed: list[int]   # new or changed sentences
    removed: list[str]   # sentences that are gone, or read differently now
    check: list[str]     # elements that came from those
    near: set[str]       # elements from the same paragraphs, which may change too

    @property
    def same(self) -> bool:
        return not self.changed and not self.check


def _matched(old: list[Any], new: list[Any]) -> dict[int, int]:
    """Old sentence number -> new one, for the sentences that are word for word the same."""
    a, b = [s.text for s in old], [s.text for s in new]
    pairs = {old[i + k].n: new[j + k].n for i, j, size in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() for k in range(size)}
    free = {}
    for s in new:
        if s.n not in pairs.values():
            free.setdefault(s.text, []).append(s.n)
    for s in old:  # moved to another place
        if s.n not in pairs and free.get(s.text):
            pairs[s.n] = free[s.text].pop(0)
    return pairs


def alike(old: str, new: str) -> float:
    """The share of sentences two memos have in common, or 0 if one does not count as a version of the other."""
    from .ingest import split
    (a, head), (b, header) = split(old), split(new)
    if not a or not b or head.get("Date") != header.get("Date"):
        return 0.0
    share = len(_matched(a, b)) / max(len(a), len(b))
    return share if share >= ALIKE else 0.0


def carry(before: dict[str, Any], text: str, sentences: list[Any], asked: str) -> Carried | None:
    """None if the memo has to be read as a new one."""
    from .ingest import split
    if before.get("asked") != asked or not alike(before["text"], text):
        return None
    old = split(before["text"])[0]
    now = _matched(old, sentences)
    answer = json.loads(json.dumps(before["answer"]))
    where = {str(k): [int(n) for n in v] for k, v in answer.get("provenance", {}).items()}
    removed = [s for s in old if s.n not in now]
    changed = [s.n for s in sentences if s.n not in now.values()]
    lost = {s.n for s in removed}
    ids = [n["id"] for n in answer["nodes"]]
    check = [i for i in ids if lost & set(where.get(i, []))]
    touched = {s.paragraph for s in sentences if s.n in changed}
    around = {s.n for s in sentences if s.paragraph in touched}
    answer["provenance"] = {i: [now[n] for n in ns if n in now] for i, ns in where.items()}
    near = {i for i in ids if around & set(answer["provenance"].get(i, []))} - set(check)
    answer["discards"] = [{**d, "sentence": now[int(d["sentence"])]} for d in answer.get("discards", []) if int(d["sentence"]) in now]
    looks = {now[int(n)]: tuple(v) for n, v in before.get("looks", {}).items() if int(n) in now}
    return Carried(answer, looks, changed, [s.text for s in removed], check, near)


def question(c: Carried) -> str:
    return (f"\n\nYour graph of the earlier version, with the sentence numbers of this one:\n{canonical(c.answer)}\n\n"
            f"New or changed sentences: {c.changed or 'none'}\nSentences that are no longer there: {canonical(c.removed)}\n"
            f"Elements to check, because their sentences changed: {', '.join(c.check) or 'none'}")


def merge(c: Carried, patch: dict[str, Any]) -> dict[str, Any]:
    """The earlier graph with the changes put in. Changes to anything else are left out."""
    out = json.loads(json.dumps(c.answer))
    known = {n["id"] for n in out["nodes"]}
    may = set(c.check) | c.near
    fresh = {n["id"]: n for n in patch.get("nodes") or [] if n["id"] in may or n["id"] not in known}
    gone = {g for g in patch.get("gone") or [] if isinstance(g, str)} & may - set(fresh)
    if left := [i for i in c.check if i not in fresh and i not in gone]:
        raise IngestError(f"{', '.join(left)} must be in nodes, or in gone")
    # A sentence filed under something that is not in the plan is not accounted for: it has to be discarded with a reason, or go to review.
    said = {str(k): [int(n) for n in v] for k, v in (patch.get("provenance") or {}).items() if k in known or k in fresh}
    if bare := [i for i in fresh if not said.get(i)]:
        raise IngestError(f"{', '.join(bare)} has no provenance")
    out["nodes"] = [fresh.pop(n["id"], n) for n in out["nodes"] if n["id"] not in gone]
    added = set(fresh)
    out["nodes"] += fresh.values()
    where = {i: ns for i, ns in out["provenance"].items() if i not in gone}
    for i, ns in said.items():
        if i in may and i not in gone or i in added:
            where[i] = sorted(set(ns))
        elif i in known and i not in gone:  # a new sentence can say more about something that stays
            where[i] = sorted({*where.get(i, []), *(set(ns) & set(c.changed))})
    out["provenance"] = where
    edges = {tuple(e[:3]): e for e in out.get("edges", []) if not gone & {e[0], e[2]}}
    for e in patch.get("edges") or []:
        if {e[0], e[2]} & (may | added) and not gone & {e[0], e[2]}:
            edges[tuple(e[:3])] = e
    out["edges"] = list(edges.values())
    out["discards"] += [d for d in patch.get("discards") or [] if int(d["sentence"]) in c.changed]
    return out
