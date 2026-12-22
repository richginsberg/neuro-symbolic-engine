"""Against real model servers: .venv/bin/python -m pytest -m live -s   (setup: docs/live-tests.md)

Reads config/llm.env and config/decision.env, both ignored by git. A missing file skips its tests."""
import json
import os
import re
import subprocess
import time
from pathlib import Path

import pytest

from hpu import HPU, ingest
from hpu.decision import SOUND, DecisionClient
from hpu.heuristics import LLMClient, LLMCompiler, extract_json

pytestmark = pytest.mark.live
SEED = Path(__file__).parents[2] / "data" / "seed_plan.json"
MEMO = Path(__file__).with_name("reworded_memo.md")
CONFIG = Path(os.environ.get("HPU_CONFIG_DIR") or Path(__file__).parents[2] / "config")


@pytest.fixture
def load(monkeypatch):
    def load(name: str) -> None:
        path = CONFIG / f"{name}.env"
        if not path.exists():
            pytest.skip(f"no {path}: copy config/{name}.env.example to it and fill it in")
        # Read by bash, so that the file means the same here as when it is sourced for the CLI.
        out = subprocess.run(["bash", "-c", 'set -a; . "$1" && env -0', "_", str(path)], capture_output=True, text=True, check=True).stdout
        for item in out.split("\0"):
            key, _, value = item.partition("=")
            if key.startswith("HPU_"):
                monkeypatch.setenv(key, value)
    return load


@pytest.fixture
def llm(load):
    load("llm")
    return LLMClient.from_env()


@pytest.fixture
def decider(load):
    load("decision")
    return DecisionClient.from_env()


@pytest.fixture(autouse=True)
def timed():
    started = time.time()
    yield
    print(f"\n  [{time.time() - started:.1f} s]")


@pytest.fixture
def squeezed():
    hpu = HPU.load(SEED)
    hpu.edit_objective("O3", target_value="4.4M", deadline="2027-08-31")
    return hpu


# ---- a model that writes text ----
def test_llm_replies_with_json(llm):
    reply = llm.complete("Reply with JSON only.", 'Return {"ready": true}')
    print("\n ", llm.model, "->", reply[:200])
    assert extract_json(reply) == {"ready": True}


def test_llm_keeps_what_the_patterns_lose(llm):
    flagged = [d.text for d in ingest(MEMO).report.review if "capped" in d.text or "four more" in d.text]
    assert len(flagged) == 2, "the pattern extractor should flag these for review"
    result = ingest(MEMO, llm)
    print("\n" + result.report.to_text(5) + "\n" + json.dumps(result.document, indent=1))
    kept = json.dumps(result.document)
    assert "4000000" in kept and "2027-09-30" in kept
    assert "1200000" in kept, "the marketing cap was lost"
    assert re.search(r"\bfour\b|\b4\b", kept, re.I) and re.search(r"2027-0[34]", kept), "the hiring plan was lost"
    assert "50000000" not in kept, "a joke became part of the plan"


def test_llm_compiles_an_edit_the_grammar_cannot(llm):
    hpu = HPU.load(SEED)
    report = hpu.tell("Let's shoot for five million in enterprise ARR instead, same date.", LLMCompiler(llm))
    print("\n ", report.summary, report.ops)
    objective = hpu.store.node("O3")["fields"]
    assert objective["target_value"] == 5_000_000 and objective["deadline"] == "2027-09-30"


@pytest.mark.parametrize("order", ["L4", "L5"])
def test_llm_proposes_a_repair_that_verifies(llm, squeezed, order):
    before = squeezed.store.to_document()
    report = squeezed.repair(order=order)
    print("\n" + report.to_text())
    for plan in report.plans:
        print(json.dumps(plan.change["ops"], indent=1))
    assert squeezed.store.to_document() == before
    assert report.telemetry["order_used"].startswith(order) and report.resolved


# ---- a decision model ----
def test_decision_server_contract(decider):
    print("\n ", decider.health())
    answers = decider.decide("We were billed twice for March. Refund the duplicate today or we cancel.", {
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "invoices, refunds", "support": "bugs, access", "sales": "quotes, seats"}},
        "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["can wait", "this week", "blocking"]},
        "churn": {"type": "noul", "instructions": "Does the customer threaten to cancel?"}})
    print(" ", json.dumps(answers))
    for name in ("team", "urgency"):
        assert sum(answers[name]["probabilities"].values()) == pytest.approx(1, abs=0.01)
    assert 0 <= answers["churn"]["noul"] <= 1


def test_decision_model_is_not_a_stand_in(decider):
    """Fails against `--fake`, whose answers mean nothing."""
    ask = {"team": {"type": "choice", "instructions": "Which team should handle this?",
                    "criteria": {"billing": "invoices, refunds", "support": "bugs, access", "sales": "quotes, seats"}}}
    got = [decider.decide(s, ask)["team"]["choice"] for s in (
        "We were billed twice for March.", "Two analysts are locked out of the portal.", "Please quote 50 more seats.")]
    assert got == ["billing", "support", "sales"]


# Written after the question and threshold were fixed, so they were not tuned to these.
COMMITMENTS = ["Hiring is frozen outside engineering.", "The Lyon warehouse shuts this summer.", "Every launch needs legal approval first.",
               "We are moving all customers to the new billing system.", "Priya takes over the partner programme.",
               "Free trials are being discontinued.", "The rebrand waits until the platform migration is finished.",
               "Travel outside Europe requires board approval."]
NOISE = ["The new coffee machine is a triumph.", "I still remember our first customer call.", "Our rivals have all raised prices.",
         "Some of you asked about a four-legged office mascot.", "It was a hard year and you were brilliant.",
         "We considered buying a competitor but walked away.", "I wonder whether podcasts would work for us.", "The view from the new office is lovely."]


def test_decider_rescues_commitments_without_figures(decider):
    memo = MEMO.read_text() + "\n" + "\n".join(COMMITMENTS + NOISE) + "\n"
    report = ingest(memo, decider=decider).report
    for d in sorted(report.discards + report.review, key=lambda d: -report.second_opinion["scores"].get(str(d.sentence), 0)):
        print(f"\n  {report.second_opinion['scores'].get(str(d.sentence), 0):.2f} {'review ' if d in report.review else 'discard'} {d.text}", end="")
    review = {d.text for d in report.review}
    assert {"Marketing is capped at $1.2M.", "We will hire four more enterprise sellers by April."} <= review
    missed, needless = [s for s in COMMITMENTS if s not in review], [s for s in NOISE if s in review]
    print(f"\n  rescued {len(COMMITMENTS) - len(missed)} of {len(COMMITMENTS)}, needless reviews {len(needless)} of {len(NOISE)}")
    assert len(missed) <= 1 and len(needless) <= 1


def test_decider_weighs_verified_plans(decider, squeezed):
    """Reported, not asserted: whether it agrees with the utility ranking is a finding, not a bug."""
    report = squeezed.repair()
    problem = "Problem: enterprise ARR must reach $4.4M by 2027-08-31, and the current plan falls short.\nProposed fix: "
    print("\n  utility  decider")
    for plan in report.plans:
        p = decider.probability(problem + plan.title + "\n" + "\n".join(plan.tradeoffs + plan.assumes), SOUND)
        print(f"  {plan.utility:7.1f}  {p:7.2f}  {plan.title}")
        assert 0 <= p <= 1
