"""Making a model's reading of a memo steady. Read twice, a memo gives the same goals, work and dates, but the calls a memo leaves open (which goal work
serves, when it starts, what it costs) fall differently each time. Here fixed rules make those calls, or leave them open for a person.

`facts(ids)` gives the dates and amounts in the sentences behind these elements."""
from __future__ import annotations

import datetime as dt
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


def _reaches(waits: set[tuple[str, str]], a: str, b: str, seen: frozenset[str] = frozenset()) -> bool:
    return a == b or any(_reaches(waits, y, b, seen | {a}) for x, y in waits if x == a and y not in seen)


def _resting(doc: Doc, sentences: list[Any]) -> list[tuple[Any, list[str], list[str]]]:
    """Each sentence that says one project depends on another, with the work of the one and of the other."""
    work = {n["id"]: n for n in doc["nodes"] if n["node"] == "Action"}
    about = {a: _words(n["description"]) for a, n in work.items()}
    for p in doc["nodes"]:
        for e in doc["edges"] if p["node"] == "Plan" else []:
            if e[1] == "decomposed_into" and e[0] == p["id"] and e[2] in work:
                about[e[2]] |= _words(p["name"])
    known, found = set().union(*about.values()), []
    for s in sentences:
        if not (cue := RESTS.search(s.text)):
            continue
        after, before = re.split(r"[,;:.]", s.text[cue.end():])[0], re.split(r"[,;:]", s.text[:cue.start()])[-1]
        one, other = (_words(x) & known for x in (before, after))
        first, last = ([a for a in work if named and named <= about[a]] for named in (one, other))
        if first and last and not set(first) & set(last):
            found.append((s, first, last))
    return found


def _waits(doc: Doc, sentences: list[Any], said: list[str]) -> None:
    """“The portal depends on the new system”: all the portal's work waits for the last of the system's, not only the piece the model picked."""
    due = {n["id"]: n["due_date"] for n in doc["nodes"] if n["node"] == "Action"}
    waits = {(e[0], e[2]) for e in doc["edges"] if e[1] == "depends_on"}
    for s, first, last in _resting(doc, sentences):
        ready = max(last, key=lambda a: due[a])
        for a in first:
            if (a, ready) not in waits and not _reaches(waits, ready, a):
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


# ---- what the plan already says ----------------------------------------------------------------------------------
_LEADS = re.compile(r"(?P<who>[A-Z][\w'-]+(?: [A-Z][\w'-]+)?)(?: is|'s| will(?: be)?)? (?:leads?|leading|runs?|running|owns?|owning|manag(?:es?|ing)|handl(?:es?|ing)|in charge of|responsible for) "
                    r"(?:it|this|that|them|these|both)[.!]?")


def covered(doc: Doc, where: Where, sentences: list[Any]) -> None:
    """Sentences that the model used for nothing, though the plan says the same, are counted to the elements that say it: “Ines is leading it” after a sentence
    whose work Ines owns, “the portal depends on the new system” where all the portal's work waits for the system's,
    and what follows a label (“Oslo. We open a hub there in September.”) when the work the model credited to the label says it. Nobody needs to be asked about them."""
    used = {n for ns in where.values() for n in ns}
    nodes = {n["id"]: n for n in doc["nodes"]}
    waits = {(e[0], e[2]) for e in doc["edges"] if e[1] == "depends_on"}
    more: dict[int, list[str]] = {}
    for s in sentences:
        if s.n in used or not (m := _LEADS.fullmatch(s.text)):
            continue
        before = next((p.n for p in reversed(sentences[:s.n - 1]) if p.paragraph == s.paragraph and p.n in used), None)
        work = [i for i, ns in where.items() if before in ns and nodes.get(i, {}).get("node") in ("Plan", "Action")]
        if work and all(str(nodes[i].get("owner") or "").split()[:1] == m["who"].split()[:1] for i in work):
            more[s.n] = work
    for s, first, last in _resting(doc, sentences):
        ready = max(last, key=lambda a: nodes[a]["due_date"])
        if s.n not in used and all(_reaches(waits, a, ready) for a in first):
            more[s.n] = first
    for label, s in zip(sentences, sentences[1:]):
        if label.n not in used or s.n in used or s.paragraph != label.paragraph or len(label.text.split()) > 3 or not label.text.endswith("."):
            continue
        months = {i for i, name in enumerate(_MONTHS, 1) if re.search(rf"\b{name}\b", s.text, re.I)}
        for i in [i for i, ns in where.items() if label.n in ns and nodes.get(i, {}).get("node") == "Action"]:
            n = nodes[i]
            numbers = set(re.findall(r"\d[\d,.]*\d|\d", s.text)) - {str(int(n["due_date"][8:]))}
            if len(_words(n["description"]) & _words(s.text)) > 1 and (months or numbers) and months <= {int(n["due_date"][5:7])} \
                    and numbers <= set(re.findall(r"\d[\d,.]*\d|\d", n["description"])) and not re.search(r"[$€£%]", s.text):
                more.setdefault(s.n, []).append(i)
    for n, ids in more.items():
        for i in ids:
            where[i] = sorted({*where.get(i, []), n})


# ---- what a model leaves out ------------------------------------------------------------------------------------
_RISKY = re.compile(r"\b(?:risks?|threats?|worr(?:y|ies)|concerns?|sink us|go(?:es)? wrong|keeps? (?:me|us) up)\b", re.I)
_RISK = re.compile(r"\briding on\b|\bsingle point of failure\b|\b(?:biggest|main|key|real|greatest|largest|only) (?:risk|worry|concern|threat)\b|\brisks? (?:is|are|here)\b"
                   r"|\bI(?:'m| am)? (?:\w+ )?worr(?:y|ied)\b|\bwe(?:'re| are)? (?:\w+ )?worr(?:y|ied)\b|\bcould (?:\w+ )?(?:sink|derail|threaten|jeopardi[sz]e)\b"
                   r"|\b(?:too|very|heavily|overly) (?:dependent|reliant) on\b|\bstretched (?:too )?thin\b", re.I)
_CALM = re.compile(r"\b(?:no|not|never|without|low|little|isn't|aren't|don't|doesn't) (?:\w+ ){0,2}(?:risks?|worr\w+|concern\w*|threats?)\b", re.I)
_MONTHS = "january february march april may june july august september october november december".split()
_DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_DAY = "|".join(_DAYS)
_NTH = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1}
_EVERY = re.compile(rf"\b(?:(?P<nth>{'|'.join(_NTH)}) (?P<day>{_DAY})(?: \w+)? (?:of|in) (?:each|every|the) month|(?:each|every) (?P<weekday>{_DAY})"
                    r"|(?P<month>(?:each|every) month|monthly)|(?P<week>(?:each|every) week|weekly)|(?P<quarter>(?:each|every) quarter|quarterly))\b", re.I)
_WILL = re.compile(r"(?P<who>I|[Ww]e|[A-Z][\w-]+(?: [A-Z][\w-]+)?)(?:'ll| will)(?! (?:not|never|no longer|have|be|probably|likely)\b) (?P<what>\w.*)")


def next_time(text: str, today: dt.date) -> dt.date | None:
    """The first day after `today` on which something that repeats is due: “the first Monday of each month”, “every Friday”, “monthly” (by the month's end)."""
    if not (m := _EVERY.search(text)):
        return None
    ends = lambda y, mo: dt.date(y + mo // 12, mo % 12 + 1, 1) - dt.timedelta(days=1)  # the last day of month `mo`, which may run past 12
    if m["nth"]:
        for k in range(today.month, today.month + 3):
            last, day, nth = ends(today.year, k), _DAYS.index(m["day"].lower()), _NTH[m["nth"].lower()]
            first = last.replace(day=1)
            due = last - dt.timedelta(days=(last.weekday() - day) % 7) if nth < 0 else first + dt.timedelta(days=(day - first.weekday()) % 7 + 7 * nth)
            if due > today:
                return due
    if m["weekday"]:
        return today + dt.timedelta(days=(_DAYS.index(m["weekday"].lower()) - today.weekday() - 1) % 7 + 1)
    if m["week"]:
        return today + dt.timedelta(days=7)
    month = today.month if m["month"] else (today.month + 2) // 3 * 3
    return due if (due := ends(today.year, month)) > today else ends(today.year, month + (1 if m["month"] else 3))


def left_out(doc: Doc, where: Where, sentences: list[Any], author: str, dropped: set[int], spare: Callable[[str], bool]) -> list[str]:
    """Risks and repeating work in sentences that the model used for nothing. A risk is kept in the memo's words as something the plans it bears on rest on;
    repeating work is an action, due the next time it comes round. A sentence the model `dropped` for a reason has to name a risk itself;
    for one it said nothing about, standing under a heading about risks is enough. `spare` says which sentences to leave alone. Returns what was added, in words."""
    used, said = {n for ns in where.values() for n in ns}, []
    ids = {n["id"] for n in doc["nodes"]}

    def add(letter: str, source: list[int], **node: Any) -> str:
        new = next(f"{letter}{i}" for i in range(1, len(ids) + 2) if f"{letter}{i}" not in ids)
        ids.add(new)
        where[new] = source
        doc["nodes"].append({"id": new, **node})
        return new

    free = [s for s in sentences if s.n not in used and not spare(s.text)]
    try:
        today = dt.date.fromisoformat(str(doc["meta"].get("as_of")))
    except ValueError:
        today = None
    done, people = set(), {n["owner"].split()[0] for n in doc["nodes"] if str(n.get("owner") or "").strip()} | {"I", "We", "we"} | {author.split()[0] if author else "I"}
    for s in free:
        will = _WILL.match(s.text)
        if not (today and will and (due := next_time(s.text, today))) or will["who"].split()[0] not in people or re.search(r"\d ?%|[$€£]\d", s.text):  # a figure to reach is a goal
            continue
        what = re.sub(r"\b(?:I|we)(?:'ll| will) ", "", will["what"]).rstrip(".!")
        owner = {"i": author, "we": ""}.get(will["who"].lower(), will["who"])
        owner = next((n["owner"] for n in doc["nodes"] if owner and str(n.get("owner") or "").split()[:1] == [owner]), owner)
        a = add("A", [s.n], node="Action", description=what[0].upper() + what[1:], start_date=str(today), due_date=str(due), **({"owner": owner} if owner else {}))
        done.add(s.n)
        said.append(f"{a} repeats, and is due next on {due}: “{s.text}”")

    plans = [n for n in doc["nodes"] if n["node"] == "Plan"]
    risky = lambda s: s.n not in done and len(s.text.split()) > 4 and s.text[-1] in ".!?)\"”" and not _CALM.search(s.text) and bool(_RISK.search(s.text) or s.n not in dropped and _RISKY.search(s.section))
    groups: list[list[Any]] = []
    for s in free if plans else []:
        if groups and groups[-1][-1].n == s.n - 1 and groups[-1][-1].paragraph == s.paragraph and s.n not in done and (risky(s) or _RISKY.search(s.section)):
            groups[-1].append(s)  # what follows a risk explains it
        elif risky(s):
            groups.append([s])
    for g in groups:
        text = " ".join(s.text for s in g)
        led = [p["id"] for p in plans if p.get("owner") and re.search(rf"\b{re.escape(p['owner'].split()[0])}\b", text)]
        named = led or [p["id"] for p in plans if _words(p["name"]) & _words(text)] or [p["id"] for p in plans]
        h = add("H", [s.n for s in g], node="Assumption", statement=text)
        doc["edges"] += [[p, "assumes", h, {}] for p in named]
        said.append(f"{h} is a risk the memo names, kept with {', '.join(named)}")
    return said
