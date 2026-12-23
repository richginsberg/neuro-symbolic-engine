"""Making a model's reading of a memo steady. Read twice, a memo gives the same goals, work and dates, but the calls a memo leaves open (which goal work
serves, when it starts, what it costs) fall differently each time. Here fixed rules make those calls, or leave them open for a person.

`facts(ids)` gives the dates and amounts in the sentences behind these elements."""
from __future__ import annotations

import re
from typing import Any, Callable

from .ontology import EDGE_TYPES

Doc, Where = dict[str, Any], dict[str, list[int]]
COMMON = set("the and for per our all new customer customers client clients annual annually yearly monthly weekly quarterly total overall number count rate share level average gross net percent percentage".split())
RESTS = re.compile(r"\b(?:depends?|depending|relies|rely|hinges?) (?:entirely |heavily )?(?:up)?on\b", re.I)
RANKS = re.compile(r"\bpriorit|\b(?:most|more|less|least) important\b", re.I)
STARTS = re.compile(r"\b(?:start|begin|began|kick|commenc|from|between)\w*", re.I)


def tidy(doc: Doc) -> None:
    """Mend slips of form that would send the whole answer back, and with it every other call the model made."""
    kind = {n["id"]: n["node"] for n in doc["nodes"]}
    for n in doc["nodes"]:
        for k in ("assumptions", "preconditions"):
            if isinstance(n.get(k), str):
                n[k] = [n[k]]
    edges, plans = [], [i for i, k in kind.items() if k == "Plan"]
    within = {x[2]: x[0] for x in doc["edges"] if x[1] == "decomposed_into" and kind.get(x[0]) == "Plan"}
    for a, t, b, *rest in doc["edges"]:
        attrs = {k: v for k, v in (rest[0] if rest and isinstance(rest[0], dict) else {}).items() if v is not None}
        if t == "supports" and not isinstance(attrs.get("contribution", 0), (int, float)):
            del attrs["contribution"]
        if t == "consumes" and "amount" not in attrs:
            continue
        if t == "assumes" and kind.get(b) == "Assumption" and kind.get(a, "Plan") != "Plan":  # only plans rest on assumptions: the one this work is in, or all of them
            edges += [[p, t, b, {}] for p in ([within[a]] if a in within else plans)]
            continue
        if t in ("pursues", "realizes", "constrained_by") and a in kind and b in kind and (kind[a], kind[b]) not in EDGE_TYPES[t][0]:
            continue  # says nothing that is checked
        edges.append([a, t, b, attrs])
    edges = [e for i, e in enumerate(edges) if e[:3] not in [x[:3] for x in edges[:i]]]
    text = {n["id"]: _words(f"{n.get('statement', '')} {n.get('name', '')}") for n in doc["nodes"]}
    for o in [i for i, k in kind.items() if k == "Objective"]:  # a goal has one measure: the one it names, or else the first
        measures = [e for e in edges if e[0] == o and e[1] == "measured_by"]
        best = max(measures, key=lambda e: len(text[o] & text.get(e[2], set())), default=None)
        edges = [e for e in edges if e not in measures or e is best]
    doc["edges"] = edges


def swapped(doc: Doc, where: Where) -> list[tuple[str, str, str]]:
    """(goal, metric, other goal) where the metric comes from the sentences of another goal, which has none. Then today's figure is the wrong one,
    and the goal can look reached."""
    goals = [n["id"] for n in doc["nodes"] if n["node"] == "Objective"]
    measured = {a: b for a, t, b, *_ in doc["edges"] if t == "measured_by"}
    said = lambda x: set(where.get(x, []))
    return [(o, m, other) for o, m in measured.items() if said(m) and not said(m) & said(o)
            for other in goals if other not in measured and said(m) & said(other)]


def settle(doc: Doc, where: Where, sentences: list[Any], facts: Callable[[list[int]], set[Any]]) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Returns what was changed, in words, and the goals the model guessed for work: action -> {"goal", "why"}."""
    said = _restated(doc, where, sentences, facts)
    guessed = _links(doc, where, sentences, said)
    _belongs(doc)
    _ranks(doc, where, sentences)
    _asked(doc, where, sentences, said)
    _waits(doc, sentences, said)
    _spending(doc, where, facts, said)
    _twice(doc, said)
    _starts(doc, where, sentences, facts)
    return said, guessed


def _words(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in COMMON}


def _drop(doc: Doc, where: Where, *ids: str) -> None:
    doc["nodes"] = [n for n in doc["nodes"] if n["id"] not in ids]
    doc["edges"] = [e for e in doc["edges"] if e[0] not in ids and e[2] not in ids]
    for i in ids:
        where.pop(i, None)


def _restated(doc: Doc, where: Where, sentences: list[Any], facts: Callable) -> list[str]:
    """A piece of work written down as a goal too: due the same day, from the same sentences, and with a starting point the memo does not give."""
    nodes, said = {n["id"]: n for n in doc["nodes"]}, []
    goals = [n for n in doc["nodes"] if n["node"] == "Objective"]
    metric = {a: b for a, t, b, *_ in doc["edges"] if t == "measured_by"}
    based = lambda o: o["id"] in metric and nodes[metric[o["id"]]].get("current_value") in facts(_around(where, sentences, o["id"]))
    if not any(based(o) for o in goals):
        return []  # this memo gives no starting points at all, so that says nothing
    for o in goals:
        source = set(where.get(o["id"], []))
        same = [n["id"] for n in doc["nodes"] if n["node"] == "Action" and n["due_date"] == o["deadline"] and source & set(where.get(n["id"], []))]
        if same and not based(o):
            m = metric.get(o["id"])
            alone = m and not any(b == m and a != o["id"] for a, _, b, *_ in doc["edges"])
            source |= set(where.get(m, []) if alone else [])
            _drop(doc, where, o["id"], *([m] if alone else []))
            where[same[0]] = sorted({*where[same[0]], *(source - {n for ns in where.values() for n in ns})})  # every sentence stays accounted for
            said.append(f"“{o['statement']}” is work ({same[0]}), not a goal of its own")
    return said


def _around(where: Where, sentences: list[Any], x: str) -> list[int]:
    """The sentences of the paragraphs an element comes from."""
    here = {sentences[n - 1].paragraph for n in where.get(x, [])}
    return [s.n for s in sentences if s.paragraph in here]


def _links(doc: Doc, where: Where, sentences: list[Any], said: list[str]) -> dict[str, dict[str, str]]:
    """Work serves the goal whose paragraph it is in, or whose measure its own sentences and heading name. Other links are guesses: they are taken out
    and given back, for a person to confirm."""
    nodes = {n["id"]: n for n in doc["nodes"]}
    goals = [i for i, n in nodes.items() if n["node"] == "Objective"]
    metric = {a: nodes[b]["name"] for a, t, b, *_ in doc["edges"] if t == "measured_by" and b in nodes}
    place = lambda x: {sentences[n - 1].paragraph for n in where.get(x, [])}
    kept, guessed = [], {}
    beside = lambda a: [o for o in goals if place(a) & place(o)]
    for e in doc["edges"]:
        a, t, o = e[:3]
        if t == "supports" and a in nodes and o in goals and where.get(a) and where.get(o) and not (near := beside(a)) == [o] and o not in near:
            text = " ".join(f"{sentences[n - 1].section} {sentences[n - 1].text}" for n in where[a])
            if not (named := _words(metric.get(o, ""))) or not named <= _words(text):
                guessed.setdefault(a, {"goal": o, "why": "the model's guess when it read the memo"})
                continue
        kept.append(e)
    doc["edges"] = kept
    serving = {e[0] for e in kept if e[1] == "supports"}
    apart = len({min(place(o)) for o in goals if place(o)}) > 1  # a memo in one piece says nothing by where things stand
    for a, n in nodes.items():
        if apart and n["node"] == "Action" and a not in serving and len(near := beside(a)) == 1:
            doc["edges"].append([a, "supports", near[0], {}])
            guessed.pop(a, None)
            said.append(f"{a} supports {near[0]}: they are in the same paragraph")
    return {a: g for a, g in guessed.items() if a not in serving}


def _belongs(doc: Doc) -> None:
    """A plan is part of a goal when some of its work serves that goal. `complete` adds the links that follow from this; the model's others go."""
    parts = lambda p: {e[2] for e in doc["edges"] if e[0] == p and e[1] == "decomposed_into"}
    goals = {n["id"] for n in doc["nodes"] if n["node"] == "Objective"}
    serves = {(e[0], e[2]) for e in doc["edges"] if e[1] == "supports"}
    doc["edges"] = [e for e in doc["edges"] if not (e[1] == "decomposed_into" and e[0] in goals and (work := parts(e[2])))
                    or any((a, e[0]) in serves for a in work)]


def _ranks(doc: Doc, where: Where, sentences: list[Any]) -> None:
    """Goals rank alike unless the memo says otherwise near them. The order they are listed in is not a ranking."""
    for n in doc["nodes"]:
        if n["node"] == "Objective" and where.get(n["id"]) and not any(RANKS.search(sentences[i - 1].text) for i in _around(where, sentences, n["id"])):
            n.pop("priority", None)


def _asked(doc: Doc, where: Where, sentences: list[Any], said: list[str]) -> None:
    """“Dev is asking for a board version”: Dev wants it, which does not make Dev the one who does it."""
    for n in doc["nodes"]:
        if n["node"] != "Action" or not str(n.get("owner") or "").strip():
            continue
        name = re.escape(n["owner"].split()[0])
        own = " ".join(sentences[i - 1].text for i in where.get(n["id"], []))
        if re.search(rf"\b{name}\b", own) and not re.search(rf"\b{name}\b", re.sub(rf"\b{name}(?: [A-Z][\w'-]+)? (?:is asking|has asked|asked|asks) for\b", " ", own)):
            said.append(f"{n['id']} has no owner: {n.pop('owner')} asked for it")


def _waits(doc: Doc, sentences: list[Any], said: list[str]) -> None:
    """“The portal depends on the new system”: all the portal's work waits for the last of the system's, not only the piece the model picked."""
    work = {n["id"]: n for n in doc["nodes"] if n["node"] == "Action"}
    about = {a: _words(n["description"]) for a, n in work.items()}
    for p in doc["nodes"]:
        for e in doc["edges"] if p["node"] == "Plan" else []:
            if e[1] == "decomposed_into" and e[0] == p["id"] and e[2] in work:
                about[e[2]] |= _words(p["name"])
    known = set().union(*about.values())
    waits = {(e[0], e[2]) for e in doc["edges"] if e[1] == "depends_on"}
    def reaches(a: str, b: str, seen: set[str]) -> bool:
        return a == b or any(reaches(y, b, seen | {a}) for x, y in waits if x == a and y not in seen)
    for s in sentences:
        if not (cue := RESTS.search(s.text)):
            continue
        after, before = re.split(r"[,;:.]", s.text[cue.end():])[0], re.split(r"[,;:]", s.text[:cue.start()])[-1]
        one, other = (_words(x) & known for x in (before, after))
        first, last = ([a for a in work if named and named <= about[a]] for named in (one, other))
        if not first or not last or set(first) & set(last):
            continue
        ready = max(last, key=lambda a: work[a]["due_date"])
        for a in first:
            if (a, ready) not in waits and not reaches(ready, a, set()):
                waits.add((a, ready))
                doc["edges"].append([a, "depends_on", ready, {}])
                said.append(f"{a} waits for {ready}: “{s.text}”")


def _spending(doc: Doc, where: Where, facts: Callable, said: list[str]) -> None:
    """An amount of nothing, one that no sentence gives (as it is, or as so many at so much each), or a whole budget charged to work whose own sentences do not say so, is made up."""
    whole = {n["id"]: n.get("capacity") for n in doc["nodes"] if n["node"] == "Resource"}
    known, kept = facts([]), []
    for e in doc["edges"]:
        if e[1] == "consumes":
            v = e[3]["amount"]
            own = [x for x in facts(where[e[0]]) if isinstance(x, (int, float))] if where.get(e[0]) else []
            if not v or not (v in known or any(abs(x * y - v) < 1e-6 for x in own for y in own)) or (v == whole.get(e[2]) and where.get(e[0]) and v not in own):
                if v:
                    said.append(f"left out that {e[0]} uses {v:,} of {e[2]}: the memo does not say so")
                continue
        kept.append(e)
    doc["edges"] = kept


def _twice(doc: Doc, said: list[str]) -> None:
    """When work adds up to more than its goal needs, preparing for other work is not counted on top of that work."""
    nodes = {n["id"]: n for n in doc["nodes"]}
    metric = {a: b for a, t, b, *_ in doc["edges"] if t == "measured_by"}
    for o, m in metric.items():
        links = {e[0]: e[3] for e in doc["edges"] if e[1] == "supports" and e[2] == o and "contribution" in e[3]}
        goal = nodes[o]
        need = goal["target_value"] if goal.get("target_basis") == "delta" else abs(goal["target_value"] - nodes[m]["current_value"])
        if sum(x["contribution"] for x in links.values()) <= need + 1e-9:
            continue
        for a in sorted({e[2] for e in doc["edges"] if e[1] == "depends_on" and e[0] in links and e[2] in links}):
            del links[a]["contribution"]
            said.append(f"{a} prepares for other work toward {o}, so its result is counted once, there")


def _starts(doc: Doc, where: Where, sentences: list[Any], facts: Callable) -> None:
    """Work starts when the memo says so, or else as soon as what it waits for is done."""
    nodes = {n["id"]: n for n in doc["nodes"]}
    today = str(doc["meta"].get("as_of") or "")
    for n in doc["nodes"]:
        if n["node"] != "Action":
            continue
        told = [i for i in where.get(n["id"], []) if STARTS.search(sentences[i - 1].text)]
        if not where.get(n["id"]) or not today or (told and n["start_date"] in facts(told)):
            continue
        ready = [nodes[b]["due_date"] for a, t, b, *_ in doc["edges"] if t == "depends_on" and a == n["id"] and nodes.get(b, {}).get("node") == "Action"]
        n["start_date"] = min(n["due_date"], max([today, *ready]))
