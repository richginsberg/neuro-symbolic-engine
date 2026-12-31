"""What heuristics about models may ask of the graph. Pure functions that see the plan only through the Reader."""
from __future__ import annotations

import math

from ...interpreter import Reader
from ...store import natural


def sources(r: Reader, ds: str) -> list[str]:
    """This dataset and everything it was made from."""
    seen, todo = [], [ds]
    while todo:
        d = todo.pop(0)
        if d not in seen and r.alive(d):
            seen.append(d)
            todo += [x for x, _ in r.out(d, "derived_from")]
    return seen


def training_data(r: Reader, model: str) -> list[str]:
    """Every dataset a model has learned from, directly or through one made from it."""
    return sorted({s for d, _ in r.out(model, "trained_on") for s in sources(r, d)}, key=natural)


def seen_in_training(r: Reader, evaluation: str) -> list[str]:
    """Datasets that this evaluation scores on and that its models were trained on."""
    scored = {s for d, _ in r.out(evaluation, "scored_on") for s in sources(r, d)}
    return sorted({d for m, _ in r.out(evaluation, "speaks_for") if r.alive(m) for d in training_data(r, m)} & scored, key=natural)


def evaluations(r: Reader, model: str, purpose: str | None = None) -> list[str]:
    return [e for e, _ in r.inn(model, "speaks_for") if r.alive(e) and purpose in (None, r.get(e, "purpose"))]


def margin(score: float, examples: int) -> float:
    """Half the width of a 95% range for a share between 0 and 1, by the normal approximation. For anything else it is only an indication."""
    p = min(1.0, max(0.0, score))
    return round(1.96 * math.sqrt(max(p * (1 - p), 1 / (4 * examples)) / examples), 6)


def rank_releases(store, facts: dict) -> list[dict]:
    """Releases with a graded risk, worst first."""
    out = [{"id": n, "risk": f["risk"]["value"], "because": [i["because"] for i in f["risk"]["from"]]} for n in store.ids("Release") if "risk" in (f := facts.get(n, {}))]
    return sorted((x for x in out if x["risk"] > 0), key=lambda x: (-x["risk"], natural(x["id"])))


PRIMITIVES = {"sources": (sources, True), "training_data": (training_data, True), "seen_in_training": (seen_in_training, True), "evaluations": (evaluations, True), "margin": (margin, False)}
