"""The chat model and the Decision Engine on the same labelled examples (comparison.json): is a claim realistic, does a sentence commit the company to
something, which goal does work serve.

    set -a && . config/llm.env && . config/decision.env && set +a && .venv/bin/python tests/live/compare.py [chat] [engine]

The questions, cut-offs and this script were fixed before the examples were seen. The examples are invented and one author labelled them, so this
compares two models on them; it does not say how either does on real plans. After a question is changed, new examples are needed."""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from hpu.decision import COMMITS, COMMITTED, REJECTED, UNREALISTIC, ChatDecider, DecisionClient
from hpu.heuristics import LLMClient, extract_json
from hpu.linking import SYSTEM

HERE = Path(__file__).parent
SET = json.loads((HERE / "comparison.json").read_text())
SERVES = ("The state describes a company's goals, what its memo says and one piece of work. Which goal is the work mainly meant to serve? Go by what the memo "
          "says first, then by what such work is normally for. Work that only makes other work possible serves the goal of that other work.")
NONE = "Reporting, administration, or work whose goal is anybody's guess"
SURE = 0.5  # below this the engine's pick counts as "ask a person"


def chat(order: int) -> dict[str, Any]:
    client, rng, out = LLMClient.from_env(), random.Random(order), {"claims": {}, "sentences": {}, "links": {}, "calls": []}

    class Timed:
        def complete(self, system: str, user: str) -> str:
            t = time.perf_counter()
            try:
                return client.complete(system, user)
            finally:
                out["calls"].append(round(time.perf_counter() - t, 1))
    judge = ChatDecider(Timed())
    for what, ask in (("claims", judge.realism), ("sentences", judge.second_look)):
        items = SET[what][:]
        rng.shuffle(items)
        said = ask({n: x["text"] for n, x in enumerate(items, 1)})
        out[what] = {x["id"]: said[n][0] if n in said else None for n, x in enumerate(items, 1)}
    for p in SET["links"]:
        work = p["work"][:]
        rng.shuffle(work)
        task = {"goals": [{"id": g["id"], "goal": g["goal"], "deadline": g["deadline"]} for g in p["goals"]],
                "to_connect": [{"id": w["id"], "action": w["action"], "due": w["due"]} for w in work], "already_connected": [], "memo": p["memo"]}
        try:
            found = {x["action"]: x["goal"] for x in extract_json(Timed().complete(SYSTEM, json.dumps(task, ensure_ascii=False)))["links"]}
        except (ValueError, KeyError, TypeError):
            found = {}
        out["links"] |= {f"{p['id']}/{w['id']}": found.get(w["id"], "no answer") for w in work}
    return out


def engine() -> dict[str, Any]:
    client, out = DecisionClient.from_env(), {"calls": []}

    def ask(state: str, question: dict) -> dict:
        t = time.perf_counter()
        a = client.decide(state, {"q": question})["q"]
        out["calls"].append(round(time.perf_counter() - t, 3))
        return a
    for what, q in (("claims", UNREALISTIC), ("sentences", COMMITS)):
        out[what] = {x["id"]: ask(x["text"], q)["noul"] for x in SET[what]}
    out["links"], out["raw"] = {}, {}
    for p in SET["links"]:
        criteria = {g["id"]: f"{g['goal']} (by {g['deadline']})" for g in p["goals"]} | {"none": NONE}
        for w in p["work"]:
            state = "Goals:\n" + "\n".join(f"- {g['goal']}" for g in p["goals"]) + "\nThe memo says:\n" + "\n".join(p["memo"]) + f"\nWork: {w['action']}, due {w['due']}"
            a = ask(state, {"type": "choice", "instructions": SERVES, "criteria": criteria})
            out["raw"][f"{p['id']}/{w['id']}"] = a
            odds = next(v for v in a.values() if isinstance(v, dict) and set(v) == set(criteria))
            best = max(odds, key=odds.__getitem__)
            out["links"][f"{p['id']}/{w['id']}"] = None if best == "none" else best if odds[best] >= SURE else "ask"
    return out


def arithmetic(text: str) -> float:
    """No model: how much more each dollar, person or day has to do. Added after the examples were written, because their author warned that the size of
    a change gives many labels away."""
    now, claim = text.split("\nClaim: ")
    num = lambda s: float(s.replace(",", ""))
    means = [num(a) / num(b) for a, b in re.findall(r"\$?([\d,.]*\d) instead of \$?([\d,.]*\d) of ", claim) if num(b)]
    adds = [num(a) / num(b) for a, b in re.findall(r"adds ([\d,.]*\d) instead of ([\d,.]*\d)", claim) if num(b)]
    start = dt.date.fromisoformat(re.search(r"(\d{4}-\d\d-\d\d) to", now)[1])
    days = [(dt.date.fromisoformat(a) - start).days / max(1, (dt.date.fromisoformat(b) - start).days) for a, b in re.findall(r"by (\S{10}) instead of (\S{10})", claim)]
    strain = max(adds, default=1) / max(min(days, default=1), 0.01) / max(min(means, default=1), 0.01)
    return 1.0 if strain >= 2 else 0.5 if strain >= 1.25 else 0.0


def told(name: str, r: dict[str, Any]) -> None:
    print(f"\n{name}: {len(r['calls'])} calls, {sum(r['calls']):.1f} s in all, slowest {max(r['calls'])} s")
    c = {x["id"]: x for x in SET["claims"]}
    band = lambda p: "no answer" if p is None else "doubtful" if p >= REJECTED else "unsure" if p >= COMMITTED else "fine"
    for label in ("unrealistic", "arguable", "realistic"):
        got = [band(r["claims"][i]) for i in c if c[i]["label"] == label]
        print(f"  claims, {label} ({len(got)}): " + ", ".join(f"{got.count(b)} {b}" for b in ("doubtful", "unsure", "fine", "no answer") if b in got))
    yes = [x["id"] for x in SET["sentences"] if x["label"] == "commits"]
    no = [x["id"] for x in SET["sentences"] if x["label"] == "no"]
    flagged = {i for i, p in r["sentences"].items() if p is None or p >= COMMITTED}
    print(f"  sentences: caught {len(flagged & set(yes))} of {len(yes)} commitments, flagged {len(flagged & set(no))} of {len(no)} others")
    for certain in (True, False):
        ws = [(f"{p['id']}/{w['id']}", w["goal"]) for p in SET["links"] for w in p["work"] if w["certain"] == certain]
        got = [(r["links"][i], g) for i, g in ws]
        print(f"  links, {'clear' if certain else 'arguable'} ({len(ws)}): {sum(a == g for a, g in got)} right, {sum(a in ('ask', 'no answer') or a is None and g is not None for a, g in got)} left to a person, "
              f"{sum(a not in (g, None, 'ask', 'no answer') for a, g in got)} wrong goal")


if __name__ == "__main__":
    which = sys.argv[1:] or ["chat", "engine"]
    results = {}
    if "chat" in which:
        with ThreadPoolExecutor(3) as pool:  # the same questions in three orders
            for n, r in enumerate(pool.map(chat, (1, 2, 3)), 1):
                results[f"chat model, order {n}"] = r
    if "engine" in which:
        results["Decision Engine"] = engine()
    for name, r in results.items():
        told(name, r)
    got = {x["id"]: arithmetic(x["text"]) for x in SET["claims"]}
    print("\nPlain arithmetic, claims only")
    for label in ("unrealistic", "arguable", "realistic"):
        some = [got[x["id"]] for x in SET["claims"] if x["label"] == label]
        print(f"  {label} ({len(some)}): {some.count(1.0)} doubtful, {some.count(0.5)} unsure, {some.count(0.0)} fine")
    if out := next((Path(a) for a in which if a.endswith(".json")), None):
        out.write_text(json.dumps(results, indent=1))
