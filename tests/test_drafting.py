import json

import pytest

from hpu import HPU, StoreError, ingest_text
from hpu.drafting import DraftError, _said, _values, draft
from hpu.ingest import _figures
from hpu.rules import data_file

TEXT = data_file("strategy_memo.md").read_text()


@pytest.fixture(scope="module")
def result():
    return ingest_text(TEXT)


@pytest.fixture
def plan(result):
    """plan(sentence) -> (hpu, number): the sample memo with one more sentence, waiting for review"""
    def make(text):
        hpu = result.hpu(actor="ann")
        n = max(map(int, hpu.ingestion["source"])) + 1
        hpu.ingestion["source"][str(n)] = text
        hpu.ingestion["review"].append({"sentence": n, "category": "review", "reason": "sent back", "text": text})
        return hpu, n
    return make


class Says:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def complete(self, system, user):
        self.asked.append(user)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return r if isinstance(r, str) else json.dumps(r)


def change(*ops):
    return {"summary": "s", "ops": list(ops)}


def edge(a, kind, b, op="add_edge", **values):
    return {"op": op, "id": a, "type": kind, "dst": b, "values": values}


TRAVEL = "Travel stays under $80K this year."
CAP = change({"op": "add_node", "id": "R5", "type": "Resource", "values": {"name": "Travel budget", "type": "budget", "capacity": 80000}},
             {"op": "add_node", "id": "C4", "type": "Constraint", "values": {"expression": "usage(R5) <= 80000", "statement": TRAVEL}}, edge("R5", "constrained_by", "C4"))


def test_a_draft_applies_nothing_and_adopting_it_records_the_sentence(plan, tmp_path):
    hpu, n = plan(TRAVEL)
    was = hpu.store.to_document()
    d = draft(hpu, n, Says(CAP))
    assert d.guesses == [] and d.verdict.ok and set(d.after["nodes"]) >= {"R5", "C4"} and hpu.store.to_document() == was and hpu.head == 0
    hpu.adopt(n, d.change, "agreed with finance")
    rec = hpu.ingestion
    assert n not in hpu.unresolved and rec["provenance"]["C4"] == [n] and rec["decisions"][-1]["decision"] == "added" and rec["decisions"][-1]["actor"] == "ann"
    assert hpu.head == 1 and hpu.history()[0]["kind"] == "adopt" and "agreed with finance" in hpu.history()[0]["summary"]
    hpu.save(tmp_path / "p.db")
    again = HPU.load(tmp_path / "p.db")
    assert again.ingestion["provenance"]["C4"] == [n] and again.verify()
    with pytest.raises(StoreError, match="not waiting"):
        again.adopt(n, d.change)


def test_rolling_back_opens_the_sentence_again(plan):
    hpu, n = plan(TRAVEL)
    before = json.dumps(hpu.ingestion, sort_keys=True)
    report = hpu.adopt(n, draft(hpu, n, Says(CAP)).change)
    hpu.rollback(report.change_id)
    rec = dict(hpu.ingestion)
    was = json.loads(before)
    assert "C4" not in hpu.store and n in hpu.unresolved
    assert all(rec[k] == was[k] for k in ("provenance", "review", "missing", "missing_from", "decisions", "discards"))


def test_what_the_sentence_does_not_say_is_a_guess(plan):
    hpu, n = plan("We open a support desk in Warsaw on March 1.")
    desk = change({"op": "add_node", "id": "A12", "type": "Action", "values": {
        "description": "Open a support desk in Warsaw", "start_date": "2027-03-01", "due_date": "2027-11-30", "owner": "Tom Becker"}})
    assert [(g["field"], g["value"]) for g in draft(hpu, n, Says(desk)).guesses] == [("due_date", "2027-11-30"), ("owner", "Tom Becker")]
    assert draft(hpu, n, Says(desk), hint="Tom Becker runs it, until November 30").guesses == []  # the person said so


def test_invented_contributions_and_lost_figures_go_back(plan):
    hpu, n = plan("Bench will take on 7 more people for the launch.")
    action = lambda text: {"op": "add_node", "id": "A12", "type": "Action", "values": {"description": text, "start_date": "2027-01-04", "due_date": "2027-09-30"}}
    model = Says(change(action("Take on 7 people"), edge("A12", "supports", "O2", contribution=500_000)), change(action("Take on people")), change(action("Take on 7 people")))
    assert draft(hpu, n, model).change.ops[0].values["description"] == "Take on 7 people"
    assert "gives no contribution" in model.asked[1] and "it loses 7" in model.asked[2]


def test_a_budget_needs_its_size(plan):
    hpu, n = plan(TRAVEL)
    bare = json.loads(json.dumps(CAP))
    del bare["ops"][0]["values"]["capacity"]  # it would silently be 1
    model = Says(bare, CAP)
    assert draft(hpu, n, model).after["nodes"]["R5"]["fields"]["capacity"] == 80000 and "without a capacity" in model.asked[1]


def test_more_may_be_said_as_a_difference(plan):
    hpu, n = plan("Dana needs 3 more sellers on Bench.")
    a = next(i for i in hpu.store.ids("Action") if hpu.store.node(i)["fields"]["description"].startswith("Bench"))
    (r, now), = hpu.store.out(a, "consumes")
    d = draft(hpu, n, Says(change(edge(a, "consumes", r, "set_edge", amount=now["amount"] + 3))))
    assert d.guesses == []
    hpu.adopt(n, d.change)
    assert n in hpu.ingestion["provenance"][a]


def test_nothing_to_add_is_questioned_once_when_it_reads_like_a_commitment(plan):
    hpu, n = plan("The Lisbon office closes on August 31.")
    model = Says({"nothing": "unrelated"})
    assert draft(hpu, n, model).change is None and len(model.asked) == 2
    hpu, n = plan("Our customers seem happier than ever.")
    model = Says({"nothing": "opinion"})
    d = draft(hpu, n, model)
    assert d.change is None and d.reason == "opinion" and len(model.asked) == 1


def test_a_change_may_bring_problems_to_light(plan):
    hpu, n = plan("We are dropping the paid acquisition programme.")
    a = next(i for i in hpu.store.ids("Action") if "aid acquisition" in hpu.store.node(i)["fields"]["description"])
    d = draft(hpu, n, Says(change({"op": "retire", "id": a})))
    assert d.verdict.introduces and d.problems and hpu.status().findings == HPU.from_document(hpu.store.to_document()).status().findings
    assert hpu.adopt(n, d.change).new


@pytest.mark.parametrize("reply", ["I would add it.", "[]", "[1]", '{"ops": 3}', {"summary": "x", "ops": [{"op": "retire", "id": "A99"}]},
                                   change({"op": "add_node", "id": "C4", "type": "Constraint", "values": {"expression": "usage(R1) <= 80000"}})])
def test_unusable_replies_end_in_an_error(plan, reply):
    hpu, n = plan(TRAVEL)
    model = Says(reply)
    with pytest.raises(DraftError):
        draft(hpu, n, model)
    assert len(model.asked) == 3 and hpu.head == 0


def test_only_open_sentences_of_a_memo(plan):
    hpu, n = plan(TRAVEL)
    with pytest.raises(StoreError, match="not waiting"):
        hpu.adopt(1, CAP)
    with pytest.raises(DraftError):
        draft(hpu, n + 1, Says(CAP))
    assert hpu.head == 0


def test_a_month_and_year_is_not_a_day():
    assert _figures("by the end of November 2027", 2027) == {2027} and _figures("by November 20, 2027", 2026) == {"2027-11-20"}


def test_an_amount_kept_in_words_is_not_lost():
    assert 4_200_000 in _values("Keep $4.2 million in reserve") and _said("a $4.2 million cap", 2027) >= {4_200_000}


def test_a_drafted_rule_must_say_what_the_sentence_says(plan):
    hpu, n = plan("No more than 15% of revenue from any one customer.")
    node = {"op": "add_node", "id": "C4", "type": "Constraint", "values": {"expression": "usage(R1) <= 15", "statement": "15% of revenue at most"}}
    belief = change({"op": "add_node", "id": "H9", "type": "Assumption", "values": {"statement": "No customer is more than 15% of revenue"}}, edge("P1", "assumes", "H9"))
    says = Says(change(node, edge("R1", "constrained_by", "C4")), belief)
    assert set(draft(hpu, n, says).after["nodes"]) >= {"H9"} and "C4 is written as an amount, though the memo gives a share" in says.asked[1]
