"""Synthetic large plans. `replicate`: independent copies, the best case for locality.
`dense`: divisions sharing resources and depending on each other, a hard case for it."""
from __future__ import annotations

import re
from typing import Any


def replicate(doc: dict[str, Any], copies: int) -> dict[str, Any]:
    ids = {n["id"] for n in doc["nodes"]}
    shared = {n["id"] for n in doc["nodes"] if n["node"] == "Intent"}
    nodes, edges = [n for n in doc["nodes"] if n["id"] in shared], []
    for k in range(copies):
        name = lambda i: i if i in shared else f"{i}.{k}"
        fix = lambda text: re.sub(r"\((\w+)\)", lambda m: f"({name(m[1])})" if m[1] in ids else m[0], text)
        for n in doc["nodes"]:
            if n["id"] in shared:
                continue
            n = {**n, "id": name(n["id"])}
            if "expression" in n:
                n["expression"] = fix(n["expression"])
            if "preconditions" in n:
                n["preconditions"] = [fix(t) for t in n["preconditions"]]
            nodes.append(n)
        for src, etype, dst, *rest in doc["edges"]:
            attrs = dict(rest[0]) if rest else {}
            if "via" in attrs:
                attrs["via"] = name(attrs["via"])
            edges.append([name(src), etype, name(dst), attrs])
    return {"meta": doc["meta"], "nodes": nodes, "edges": edges}


def dense(doc: dict[str, Any], copies: int) -> dict[str, Any]:
    """`copies` divisions that share teams, budgets, limits and strategies, and depend on each other.

    Every resource serves all divisions, with capacity and limits scaled to match, and each
    division's work also waits for the matching work of the division before it. The baseline is as healthy
    as the original, but one edit can now reach across the whole plan."""
    kind = {n["id"]: n["node"] for n in doc["nodes"]}
    pooled = {i for i, t in kind.items() if t in ("Intent", "Strategy", "Resource")}
    pooled |= {n["id"] for n in doc["nodes"] if n["node"] == "Constraint" and re.match(r"(usage|peak)\(", n["expression"])}
    single = replicate(doc, copies)
    name = lambda i: f"{i}.0" if kind[i] != "Intent" else i
    home = {f"{i}.{k}": name(i) for i in pooled if kind[i] != "Intent" for k in range(copies)}
    nodes = []
    for n in single["nodes"]:
        if home.get(n["id"], n["id"]) != n["id"]:
            continue
        n = dict(n)
        if n["node"] == "Resource":
            n["capacity"] *= copies
        elif n["id"] in home and n["node"] == "Constraint":
            head, op, limit = re.fullmatch(r"(.+?)\s*(<=|>=|<|>|==)\s*([\d.]+)", n["expression"]).groups()
            n["expression"] = f"{head} {op} {float(limit) * copies:g}" if float(limit) * copies < 1e6 else f"{head} {op} {round(float(limit) * copies)}"
        if "expression" in n:
            n["expression"] = re.sub(r"\(([\w.]+)\)", lambda m: f"({home.get(m[1], m[1])})", n["expression"])
        nodes.append(n)
    edges: dict[tuple, dict] = {}
    for src, etype, dst, attrs in single["edges"]:
        edges.setdefault((home.get(src, src), etype, home.get(dst, dst)), attrs)
    for src, etype, dst, *rest in doc["edges"]:
        if etype == "depends_on" and kind[dst] == "Action":
            for k in range(1, copies):
                attrs = {**rest[0], "via": f"{rest[0]['via']}.{k}"} if rest and "via" in rest[0] else {}
                edges[(f"{src}.{k}", etype, f"{dst}.{k - 1}")] = attrs
    return {"meta": doc["meta"], "nodes": nodes, "edges": [[*k, a] for k, a in edges.items()]}
