"""Against real model servers: .venv/bin/python -m pytest -m live -s   (setup: docs/live-tests.md)

Reads config/llm.env and config/decision.env, both ignored by git. A missing file skips its tests."""
import json
import os
import re
import subprocess
import time
from pathlib import Path

import pytest

from hpu import HPU, Order, ingest, ingest_text
from hpu.decision import COMMITTED, REJECTED, UNREALISTIC, ChatDecider, DecisionClient
from hpu.heuristics import LLMClient, LLMCompiler, extract_json
from hpu.rules import data_file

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
    report = squeezed.repair({Order.parse(order): llm}, order=order)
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


# Also written after the question and threshold were fixed.
REALISTIC = [
    "Action: Rebuild the onboarding flow, 2027-03-01 to 2027-05-31, 4 of Product engineers (people).\nClaim: with 5 instead of 4 of Product engineers (people), it can finish by 2027-05-15 instead of 2027-05-31.",
    "Action: Webinar series, 2027-02-01 to 2027-06-30, $80,000 of Marketing budget (budget); expected to add 400 to signups.\nClaim: with $100,000 instead of $80,000 of Marketing budget (budget), it adds 460 instead of 400 to signups.",
    "Action: Renewal calls, 2027-04-01 to 2027-09-30, 3 of Account managers (people); expected to add 2 to net retention percent.\nClaim: with 4 instead of 3 of Account managers (people), it adds 2.5 instead of 2 to net retention percent.",
    "New action: Customer referral scheme, 2027-03-01 to 2027-08-31, $60,000 of Marketing budget (budget).\nClaim: it adds 150 to signups."]
FANTASY = [
    "Action: Rebuild the onboarding flow, 2027-03-01 to 2027-05-31, 4 of Product engineers (people).\nClaim: with no extra resources, it can finish by 2027-03-10 instead of 2027-05-31.",
    "Action: Webinar series, 2027-02-01 to 2027-06-30, $80,000 of Marketing budget (budget); expected to add 400 to signups.\nClaim: with $81,000 instead of $80,000 of Marketing budget (budget), it adds 4,000 instead of 400 to signups.",
    "Action: Renewal calls, 2027-04-01 to 2027-09-30, 3 of Account managers (people); expected to add 2 to net retention percent.\nClaim: with 4 instead of 3 of Account managers (people), it adds 30 instead of 2 to net retention percent.",
    "New action: Customer referral scheme, 2027-08-24 to 2027-08-31, $1,000 of Marketing budget (budget).\nClaim: it adds 5,000 to signups."]


def test_llm_second_look(llm):
    """Sentences written and labelled by someone who had not seen the instructions. They have been used once, so this now guards
    against getting worse; it is no longer a fresh measurement."""
    rows = json.loads((Path(__file__).parent / "unusual_sentences.json").read_text())
    got = ChatDecider(llm).second_look({n: r["text"] for n, r in enumerate(rows, 1)})
    flagged = {n for n, (score, _) in got.items() if score >= COMMITTED}
    yes = {n for n, r in enumerate(rows, 1) if r["commits"]}
    print(f"\n  caught {len(yes & flagged)} of {len(yes)}, needless reviews {len(flagged - yes)} of {len(rows) - len(yes)}, unanswered {len(rows) - len(got)}")
    assert len(got) == len(rows) and len(yes - flagged) <= 4 and len(flagged - yes) <= 11


def test_decider_tells_realistic_claims_from_fantasy(decider):
    scores = {c: decider.probability("A company's plan. " + c, UNREALISTIC) for c in REALISTIC + FANTASY}
    for claim, p in scores.items():
        print(f"\n  {p:.2f} {'realistic' if claim in REALISTIC else 'fantasy  '} {claim.partition('Claim: ')[2]}", end="")
    assert all(scores[c] < REJECTED for c in REALISTIC) and all(scores[c] >= REJECTED for c in FANTASY)


def test_decider_judges_search_plans(decider, squeezed):
    """Reported: which way it goes depends on the plan. What must hold is that no doubted plan counts as a solution."""
    report = squeezed.repair(decider=decider)
    print("\n" + report.to_text())
    print(json.dumps(report.telemetry["judge"], indent=1))
    assert report.telemetry["judge"]["claims"] and report.resolved == (not report.plans[0].doubts)


def test_llm_and_decider_together(llm, decider, squeezed):
    """Reported: with its claims judged, the model may well find nothing."""
    report = squeezed.repair({Order.L4_MODEL: llm}, decider, order="L4")
    print("\n" + report.to_text())
    print(json.dumps(report.telemetry["judge"], indent=1))
    assert not any(p.doubts for p in report.plans) or not report.resolved


# ---- adding a sentence to the plan ----
@pytest.mark.parametrize("text, elements", [
    ("Travel stays under $80K for the whole company this year.", {"Constraint"}),
    ("The Lisbon office closes on August 31.", {"Action"}),
    ("Nobody starts on the referral programme until the new onboarding is live.", {"Action"}),
    ("Our customers seem happier than ever.", None)])
def test_llm_drafts_a_sentence(llm, text, elements):
    hpu = ingest_text(data_file("strategy_memo.md").read_text()).hpu()
    n = max(map(int, hpu.ingestion["source"])) + 1
    hpu.ingestion["source"][str(n)] = text
    d = hpu.draft(n, llm)
    print("\n ", d.change and [str(o) for o in d.change.ops], d.guesses, d.reason)
    if elements is None:
        assert d.change is None
    else:
        assert elements <= {(d.after["nodes"].get(o.id) or hpu.store.node(o.id))["type"] for o in d.change.ops}
