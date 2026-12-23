"""Reading a memo that is a new version of one read before.

A model asked to read a whole memo again answers a little differently everywhere, also where nothing changed. So what it made of the unchanged sentences is
carried over, and it is asked only about the sentences that changed. Its answer can touch only what came from those, or from their paragraphs.

A reading is JSON: {"text": the memo, "asked": which instructions were used, "answer": the model's graph as accepted, "looks": its second look by sentence}."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from .ontology import EDGE_TYPES
from .review import IngestError
from .store import canonical

ALIKE = 0.75  # with fewer unchanged sentences than this it is another memo, and is read as one

RULES = ("\nThis memo is a new version of one you compiled before. You get your graph of it, and the numbers of the sentences that are new or changed. Reply with only "
         'what changes, as one JSON object: {"nodes": [...], "edges": [...], "provenance": {...}, "discards": [...], "gone": [element ids]}. '
         "An edge is [source, type, target, {attributes}]. Account for each new or changed sentence, in provenance or discards. A new element gets an id that is not in use. An element listed for checking goes in nodes, "
         "complete and under its own id, changed only where the new text says something else, with its provenance; or in gone, if nothing in the memo supports it "
         "any more. Say nothing about the rest: it stays as it is.")


@dataclass
class Carried:
    """What is left of an earlier reading, with the numbers the sentences have now."""
    answer: dict[str, Any]
    looks: dict[int, tuple[float, str]]
    changed: list[int]   # new or changed sentences
    removed: list[str]   # sentences that are gone, or read differently now
    check: list[str]     # elements that came from those, or still say what only those said
    stale: dict[str, set[Any]]  # of these, what each says that the memo no longer does there
    sourced: set[str]    # those that have no sentence left
    near: set[str]       # elements from the same paragraphs: they can take on what the new sentences say, and nothing else
    new: set[Any]        # the figures, dates and words of those sentences
    telling: set[Any]    # the figures, dates and names that are gone
    year: int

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


def _tokens(text: str, year: int) -> set[Any]:
    """The figures, dates and words in a text."""
    from .ingest import DATE, _figures
    return _figures(text, year) | {w.lower() for w in re.findall(r"[^\W\d_]{3,}", re.sub(DATE, " ", text))}


def _says(element: dict[str, Any], year: int) -> set[Any]:
    from .ingest import _leaves
    values = [v for k, v in element.items() if k not in ("id", "node", "unit", "direction", "status", "type", "severity", "target_basis")]
    text = " ".join(str(x) for v in values for x in (v if isinstance(v, list) else [v]) if isinstance(x, str))
    return {x for x in _leaves(values) if not isinstance(x, str) or re.fullmatch(r"\d{4}-\d\d-\d\d", x)} | _tokens(text, year)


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
    nodes = {n["id"]: n for n in answer["nodes"]}
    # A sentence with another one in its place: what came from the old one now comes from the new one, unless it says something the new one does not.
    kept, taken = dict(now), set(changed)
    for a in removed:
        last = max((n for n in kept if n < a.n), default=0)
        if (place := kept.get(last, 0) + a.n - last) in taken:
            now[a.n] = place
            taken.discard(place)
    y = _year(text)
    paragraph = {p: _tokens(" ".join(s.text for s in sentences if s.paragraph == p), y) for p in {s.paragraph for s in sentences}}
    everything = set().union(*paragraph.values())
    new = _tokens(" ".join(s.text for s in sentences if s.n in changed), y)
    dropped = _tokens(" ".join(s.text for s in removed), y) - new
    plain = {w for s in sentences for w in re.findall(r"\b[a-z]{3,}\b", s.text)}
    names = {w.lower() for s in removed for w in re.findall(r"\b[A-Z][^\W\d_]{2,}", s.text)} - plain
    telling = {x for x in dropped if not isinstance(x, str) or x[0].isdigit() or x in names}
    by_number = {s.n: s for s in sentences}
    touched = {by_number[n].paragraph for n in changed} | {by_number[now[n]].paragraph for s in removed for n in (s.n - 1, s.n + 1) if n in kept}
    around = {s.n for s in sentences if s.paragraph in touched}
    answer["provenance"] = {i: sorted({now[n] for n in ns if n in now}) for i, ns in where.items()}
    stale, sourced, near = {}, set(), set()
    for i, n in nodes.items():
        was, left = where.get(i, []), answer["provenance"].get(i, [])
        close = bool(around & set(left)) or bool(lost & set(was))
        here = set().union(*(paragraph[by_number[k].paragraph] for k in left)) if close and left else everything
        if was and not left:
            sourced.add(i)
        if was:
            # Elsewhere only figures, dates and names tell, and not a start date, which is often worked out.
            own = bool(lost & set(was))
            stale[i] = _says(n if own else {**n, "start_date": None}, y) & ((dropped if own else telling) - here)
        if close:
            near.add(i)
    check = [i for i in nodes if i in sourced or lost & set(where.get(i, [])) or stale.get(i)]
    answer["discards"] = [{**d, "sentence": now[int(d["sentence"])]} for d in answer.get("discards", []) if int(d["sentence"]) in now and int(d["sentence"]) not in lost]
    looks = {now[int(n)]: tuple(v) for n, v in before.get("looks", {}).items() if int(n) in now and int(n) not in lost}
    return Carried(answer, looks, changed, [s.text for s in removed], check, stale, sourced, near - set(check), new, telling, y)


def _year(text: str) -> int:
    import datetime as dt
    from .ingest import split
    found = re.search(r"\b(20\d\d)\b", split(text)[1].get("Date", text))
    return int(found[1]) if found else dt.date.today().year


def question(c: Carried) -> str:
    return (f"\n\nYour graph of the earlier version, with the sentence numbers of this one:\n{canonical(c.answer)}\n\n"
            f"New or changed sentences: {c.changed or 'none'}\nSentences that are no longer there: {canonical(c.removed)}\n"
            f"Elements to check, because their sentences changed: {', '.join(c.check) or 'none'}")


def find_patch(reply: str) -> dict[str, Any]:
    """The answer in a reply, which can have other brackets before it."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", reply or ""):
        try:
            found = decoder.raw_decode(reply, m.start())[0]
        except json.JSONDecodeError:
            continue
        if isinstance(found, dict) and {"nodes", "edges", "provenance", "discards", "gone"} & set(found):
            return found
    raise IngestError("the reply holds no JSON object with nodes, edges, provenance, discards and gone")


def _edge(e: Any) -> list[Any] | None:
    if isinstance(e, list) and len(e) >= 3 and all(isinstance(x, str) for x in e[:3]) and e[1] in EDGE_TYPES:
        return [*e[:3], e[3] if len(e) > 3 and isinstance(e[3], dict) else {}]
    return None


def merge(c: Carried, patch: dict[str, Any]) -> dict[str, Any]:
    """The earlier graph with the changes put in. Changes to anything else are left out. An element the answer does not mention stays if the memo still
    says what it says, and is asked for again if not."""
    out = json.loads(json.dumps(c.answer))
    known = {n["id"]: n for n in out["nodes"]}
    may = set(c.check) | c.near
    fresh = {n["id"]: n for n in patch.get("nodes") or [] if n["id"] in may or n["id"] not in known}
    gone = {g for g in patch.get("gone") or [] if isinstance(g, str)} & set(c.check) - set(fresh)
    for i in set(fresh) & c.near:
        told = {k: v for k, v in fresh[i].items() if v != known[i].get(k) and _says({k: v}, c.year) & c.new}
        fresh[i] = {**known[i], **told}
    if left := [i for i in c.check if i not in fresh and i not in gone and (i in c.sourced or c.stale.get(i))]:
        raise IngestError("; ".join(f"{i} must be in nodes, or in gone" + (f": the memo no longer says {', '.join(sorted(map(str, c.stale[i])))}" if c.stale.get(i) else "") for i in left))
    for i in set(fresh) & set(c.check):
        if old := _says({**fresh[i], "start_date": None}, c.year) & c.stale.get(i, set()) & c.telling:
            raise IngestError(f"{i} still says {', '.join(sorted(map(str, old)))}, which the memo no longer says")
    # A sentence filed under something that is not in the plan is not accounted for: it has to be discarded with a reason, or go to review.
    said = {str(k): [int(n) for n in v] for k, v in (patch.get("provenance") or {}).items() if k in known or k in fresh}
    for i in fresh:
        if not said.get(i) and not (known.get(i) and out["provenance"].get(i)):
            raise IngestError(f"{i} has no provenance")
    moved = {(i, k): (known[i].get(k), n.get(k)) for i, n in fresh.items() if i in known for k in ("target_value", "deadline") if known[i].get(k) != n.get(k)}
    out["nodes"] = [fresh.pop(n["id"], n) for n in out["nodes"] if n["id"] not in gone]
    added = set(fresh)
    out["nodes"] += fresh.values()
    discards = [d for d in patch.get("discards") or [] if int(d["sentence"]) in c.changed]
    empty = {int(d["sentence"]) for d in discards}
    where = {i: ns for i, ns in out["provenance"].items() if i not in gone}
    for i, ns in said.items():
        if i in added:
            where[i] = sorted(set(ns))
        elif i in known and i not in gone:  # it keeps its own sentences, and a new one can say more about it
            where[i] = sorted({*where.get(i, []), *(set(ns) & set(c.changed) - empty)})
    out["provenance"] = where
    edges = {tuple(e[:3]): e for e in out.get("edges", []) if not gone & {e[0], e[2]}}
    for e in filter(None, map(_edge, patch.get("edges") or [])):
        if {e[0], e[2]} & (may | added) and not gone & {e[0], e[2]}:
            edges[tuple(e[:3])] = e
    for e in edges.values():  # what a plan aims for follows the goal it was copied from
        for k, field in (("planned_target", "target_value"), ("planned_deadline", "deadline")):
            if (e[0], field) in moved and len(e) > 3 and e[3].get(k) == moved[e[0], field][0]:
                e[3][k] = moved[e[0], field][1]
    out["edges"] = list(edges.values())
    out["discards"] += [d for d in discards if not any(int(d["sentence"]) in ns for ns in where.values())]
    return out
