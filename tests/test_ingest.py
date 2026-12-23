"""Lossy compression: what is kept, what is dropped and why, and what is never dropped silently."""
import json

import pytest

from hpu import HPU, StoreError, ingest
from hpu.cli import main
from hpu.ingest import misstated, CATEGORIES, IngestError, _figures, account, pack, quantity, split, unpack
from hpu.rules import data_file

MEMO = data_file("strategy_memo.md")

SHORT = """# Plan

Date: March 1, 2026

Our purpose is to make small clinics run on time.

## Clinics

We have 4 field engineers. The travel budget is $80K.
We commit to increase active clinics from 40 to 90 by December 15.
Travel spend must stay within $70,000.
Project Harbour, a rollout to coastal clinics, is led by Ana Silva. It runs from March 9 through 2026-06-30, needs three field engineers, will spend $30K of the travel budget, and should add 50 to active clinics.
Lovely weather this week.
"""


@pytest.fixture(scope="module")
def memo():
    return ingest(MEMO, dismiss=[29, 87])


def fields(result, node):
    return next(n for n in result.document["nodes"] if n["id"] == node)


def test_memo_compiles_to_a_healthy_plan(memo):
    assert 1500 <= memo.report.words <= 2500
    hpu = memo.hpu()  # goes through the ontology
    counts = hpu.summary()["counts"]
    assert not hpu.status().findings and hpu.verify()
    assert (counts["Objective"], counts["Action"], counts["Resource"], counts["Constraint"], counts["Assumption"]) == (4, 11, 4, 3, 3)
    o = next(x for x in hpu.summary()["objectives"] if x["metric"] == "enterprise_arr")
    assert (o["target"], o["deadline"]) == (4_000_000, "2027-09-30")


def test_compression_is_measured(memo):
    r = memo.report
    assert r.source_bytes == len(MEMO.read_bytes()) and r.ratio > 1.2
    assert r.source_bytes > r.graph_bytes > r.packed_bytes and r.source_gzip_bytes > r.graph_gzip_bytes
    assert r.nodes == len(memo.document["nodes"]) and r.edges == len(memo.document["edges"])
    assert unpack(json.loads(json.dumps(pack(memo.document)))) == memo.document  # the row form loses nothing


def test_every_sentence_is_accounted_for(memo):
    r = memo.report
    compiled = {n for where in r.provenance.values() for n in where}
    dropped = [d.sentence for d in r.discards]
    assert not compiled & set(dropped) and len(dropped) == len(set(dropped))
    assert len(compiled) + len(dropped) + len(r.review) == r.sentences
    assert set(r.by_category()) == set(CATEGORIES) and all(r.by_category().values()) and all(d.reason for d in r.discards)


@pytest.mark.parametrize("fragment,category", [
    ("capped marketing spend at $900K", "negative_value"), ("real enterprise ARR number is $6M", "negative_value"),
    ("wrap up by March 31", "negative_value"), ("To restate the point", "zero_value"), ("There will be coffee", "zero_value"),
    ("referrals are a bit underrated", "low_value")])
def test_discard_categories(memo, fragment, category):
    assert next(d for d in memo.report.discards if fragment in d.text).category == category


def test_noise_does_not_reach_the_graph(memo):
    text = json.dumps(memo.document)
    assert "900000" not in text and "6000000" not in text and "llama" not in text


def test_binding_content_survives(memo):
    assert memo.report.retained and not memo.report.review and not memo.report.missing


def test_other_wording(tmp_path):
    r = ingest(SHORT)
    assert r.report.retained, r.report.to_text()
    a = fields(r, "A1")
    assert (a["start_date"], a["due_date"], a["owner"]) == ("2026-03-09", "2026-06-30", "Ana Silva")
    assert ["A1", "supports", "O1", {"contribution": 50}] in r.document["edges"] and ["A1", "consumes", "R1", {"amount": 3}] in r.document["edges"]
    assert fields(r, "C1")["expression"] == "usage(R2) <= 70000"
    assert [f["message"] for f in r.hpu().status().findings] == ["is not linked to a strategy"]  # it names none


def test_unparsed_commitment_is_reported_not_dropped():
    r = ingest(SHORT + "\nThe regional licence must be renewed by April 30, 2026.\n").report
    assert not r.retained and "regional licence" in r.review[0].text and "FAILED" in r.to_text()


def test_figure_that_did_not_compile_is_reported():
    r = ingest(SHORT.replace("Travel spend must stay within $70,000.", "Travel spend must stay within $70,000 and $9,000 per trip.")).report
    assert not r.retained and r.missing[0].startswith("9000 ")


def test_revision_replaces_and_disagreement_is_left_for_review():
    more = "\nThe board has moved the date: we commit to increase active clinics from 40 to 80 by November 30.\n"
    r = ingest(SHORT + more)
    assert fields(r, "O1")["target_value"] == 80 and r.report.retained
    assert any("superseded" in d.reason for d in r.report.discards)
    r = ingest(SHORT + "\nWe commit to increase active clinics from 40 to 120 by December 15.\n")
    assert fields(r, "O1")["target_value"] == 90 and "120" in r.report.review[0].text


@pytest.mark.parametrize("text", [
    "Marketing is capped at $1.2M.", "We will hire four more enterprise sellers by April.", "Headcount stays at twelve.",
    "The new office opens on 2026-07-01.", "Discounts top out at 15%.", "Churn has to halve; call it half by December.",
    "Someone said the travel cap is now $90K."])
def test_no_figure_is_dropped_silently(text):
    r = ingest(SHORT + f"\n{text}\n").report
    assert not r.retained and [d.text for d in r.review] == [text]


@pytest.mark.parametrize("text", ["We came a long way in the last twelve months.", "Two years ago this was a dream.", "Everyone loves SOC 2 audits."])
def test_time_past_and_names_are_not_figures(text):
    assert ingest(SHORT + f"\n{text}\n").report.retained


def test_dismissing_is_explicit_and_recorded():
    text = SHORT + "\nLunch is at twelve.\n"
    n = ingest(text).report.review[0].sentence
    r = ingest(text, dismiss=[n]).report
    assert r.retained and next(d for d in r.discards if d.sentence == n).reason.startswith("dismissed by a person")
    with pytest.raises(IngestError, match="cannot dismiss"):
        ingest(text, dismiss=[1])


def test_the_record_is_saved_with_the_plan(memo, tmp_path, capsys):
    hpu = memo.hpu()
    hpu.save(tmp_path / "p.db")
    hpu.edit_objective("O2", target_value="4.4M")
    hpu.save()
    again = HPU.load(tmp_path / "p.db")
    assert again.ingestion == json.loads(json.dumps(hpu.ingestion))
    assert len(again.ingestion["discards"]) == len(memo.report.discards) and len(again.ingestion["source"]) == memo.report.sentences
    db = ["--db", str(tmp_path / "p.db")]
    assert main(["source", "O2", *db]) == 0 and "$4.0M" in capsys.readouterr().out
    assert main(["source", *db]) == 0 and "dismissed by a person" in capsys.readouterr().out
    HPU.from_document(memo.document).save(tmp_path / "q.db")
    assert main(["source", "--db", str(tmp_path / "q.db")]) == 2


class Decider:
    """Sure that sentences about Berlin or contractors are commitments, and that nothing else is."""

    def __init__(self):
        self.asked = []

    def probability(self, state, question):
        self.asked.append(state)
        return 0.9 if "Berlin" in state or "contractors" in state else 0.1


FIGURELESS = SHORT + "\nOur Berlin lease will not be renewed.\nWe are no longer hiring contractors.\nTo repeat, active clinics go from 40 to 90 by December 15.\nLunch is at twelve.\n"


def test_second_opinion_rescues_commitments_without_figures():
    alone = ingest(FIGURELESS).report
    assert {"Our Berlin lease will not be renewed.", "We are no longer hiring contractors."} <= {d.text for d in alone.discards}
    decider = Decider()
    r = ingest(FIGURELESS, decider=decider).report
    review = {d.text: d.reason for d in r.review}
    assert set(review) == {"Our Berlin lease will not be renewed.", "We are no longer hiring contractors.", "Lunch is at twelve."}
    assert "90% likely a commitment (was zero_value: filler" in review["Our Berlin lease will not be renewed."]
    assert "10% likely" in review["Lunch is at twelve."]  # a low score informs the person; it does not clear the sentence
    assert not any("To repeat" in s or "We commit" in s for s in decider.asked)  # compiled or checked against the graph
    assert len(r.discards) + len(r.review) + r.compiled == r.sentences and "moved 2 from the discards" in r.to_text()


def test_second_opinion_can_be_dismissed_and_is_saved(tmp_path):
    numbers = [d.sentence for d in ingest(FIGURELESS, decider=Decider()).report.review]
    result = ingest(FIGURELESS, decider=Decider(), dismiss=numbers)
    assert result.report.retained
    result.hpu().save(tmp_path / "p.db")
    assert HPU.load(tmp_path / "p.db").ingestion["second_opinion"]["flagged"] == numbers[:2]


def test_second_opinion_applies_to_a_model_too():
    text = TEXT.replace("Nice day.", "Our Berlin lease will not be renewed.")
    reply = {**GRAPH, "discards": [{"sentence": 3, "category": "zero_value", "reason": "?"}]}
    assert 3 in [d.sentence for d in ingest(text, Scripted(json.dumps(reply)), decider=Decider()).report.review]
    client = Scripted(json.dumps(reply))
    with pytest.raises(IngestError, match="cannot dismiss"):  # and is not sent back to the model as its mistake
        ingest(text, client, dismiss=[1])
    assert len(client.prompts) == 1


def test_a_missing_decider_is_an_error_not_a_skip(tmp_path, monkeypatch, capsys):
    from hpu.decision import DecisionClient
    from hpu.heuristics import LLMError
    with pytest.raises(LLMError):
        ingest(SHORT, decider=DecisionClient("http://127.0.0.1:9", timeout=2))
    monkeypatch.delenv("HPU_DECISION_BASE_URL", raising=False)
    assert main(["ingest", str(MEMO), "--decide", "--save", "--db", str(tmp_path / "p.db")]) == 2
    assert "HPU_DECISION_BASE_URL" in capsys.readouterr().err and not (tmp_path / "p.db").exists()


def test_repeatable():
    assert ingest(MEMO).report.to_dict() == ingest(MEMO).report.to_dict()


def test_no_objective():
    with pytest.raises(IngestError, match="no objective"):
        ingest("Hello.\nAll is well.\n")


class Scripted:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.replies.pop(0)


TEXT = "Date: March 1, 2026\n\nWe commit to 90 clinics by 2026-12-15. Marketing must not exceed $5K. Nice day.\n"
GRAPH = {"meta": {"as_of": "2026-03-01"}, "nodes": [{"id": "O1", "node": "Objective", "statement": "Clinics", "target_value": 90, "deadline": "2026-12-15"}],
         "provenance": {"O1": [1]}, "discards": [{"sentence": 2, "category": "zero_value", "reason": "?"}, {"sentence": 3, "category": "zero_value", "reason": "weather"}]}


def test_model_backend_is_validated_and_cannot_wave_away_commitments():
    bad = {**GRAPH, "nodes": [{"id": "O1", "node": "Objective", "statement": "Clinics"}]}
    client = Scripted("no idea", json.dumps(bad), json.dumps(GRAPH))
    r = ingest(TEXT, client)
    assert "no JSON" in client.prompts[1] and "target_value" in client.prompts[2]
    assert "no idea" in client.prompts[1] and json.dumps(bad) in client.prompts[2]  # it mends its own answer instead of starting again
    assert r.report.backend == "llm" and [d.sentence for d in r.report.review] == [2]
    with pytest.raises(IngestError, match="after 1 tries"):
        ingest(TEXT, Scripted("no"), rounds=1)


def test_model_cannot_wave_away_figures():
    text = "Date: March 1, 2026\n\nWe commit to 90 clinics by 2026-12-15. Travel is capped at $5K. To repeat: 90 clinics. The old target of 70 is dead.\n"
    drops = [{"sentence": 2, "category": "negative_value", "reason": "?"}, {"sentence": 3, "category": "zero_value", "reason": "repeat"},
             {"sentence": 4, "category": "negative_value", "reason": "old"}]
    r = ingest(text, Scripted(json.dumps({**GRAPH, "discards": drops}))).report
    assert [d.sentence for d in r.review] == [2] and [d.sentence for d in r.discards] == [3, 4]


def test_cli_ingest(tmp_path, capsys):
    db = str(tmp_path / "p.db")
    assert main(["ingest", str(MEMO), "--dismiss", "29,87", "--save", "--db", db, "--out", str(tmp_path / "p.json")]) == 0
    assert "Retention check: every" in capsys.readouterr().out
    assert HPU.load(db).store.to_document() == HPU.load(tmp_path / "p.json").store.to_document()
    (tmp_path / "bad.md").write_text(SHORT + "\nThe regional licence must be renewed by April 30, 2026.\n")
    assert main(["ingest", str(tmp_path / "bad.md"), "--save", "--db", str(tmp_path / "q.db")]) == 2
    assert "would be lost" in capsys.readouterr().err and not (tmp_path / "q.db").exists()


@pytest.mark.parametrize("text", [
    "Headcount is frozen for engineering.", "The board decided to exit the APAC market.", "Every enterprise contract needs legal sign-off.",
    "We will hire one more seller.", "We are closing the Berlin office.", "The mobile app is paused."])
def test_plainly_worded_decisions_need_no_figure(text):
    r = ingest(SHORT + f"\n{text}\n").report
    assert [(d.text, d.reason) for d in r.review] == [(text, "reads like a decision, rule or change that was not compiled")]
    reply = {**GRAPH, "discards": [{"sentence": 3, "category": "zero_value", "reason": "?"}]}  # nor may a model drop it
    assert 3 in [d.sentence for d in ingest(TEXT.replace("Nice day.", text), Scripted(json.dumps(reply))).report.review]


@pytest.mark.parametrize("text", ["We considered buying a rival but walked away.", "One more thing before you go.", "I must say the party was fun.",
                                  "Someone told me the app is paused."])
def test_chatter_does_not_read_like_a_decision(text):
    assert ingest(SHORT + f"\n{text}\n").report.retained


def test_the_report_says_which_discards_nobody_checked(memo):
    text = SHORT + "\nOur Berlin lease will not be renewed.\n"
    alone, checked = ingest(text).report, ingest(text, decider=Decider()).report
    n = next(d.sentence for d in alone.discards if "Berlin" in d.text)
    assert n in alone.unchecked and "not double-checked" in alone.to_text() and alone.to_dict()["unchecked"] == alone.unchecked
    assert not checked.unchecked and "not double-checked" not in checked.to_text()
    dismissed = {d.sentence for d in memo.report.discards if d.reason.startswith("dismissed")}
    assert dismissed and not dismissed & set(memo.report.unchecked)


def test_the_record_travels_with_the_json(memo, tmp_path, capsys):
    db, out = ["--db", str(tmp_path / "p.db")], tmp_path / "plan.json"
    memo.hpu().save(tmp_path / "p.db")
    assert main(["export", str(out), *db]) == 0
    again = HPU.load(out)
    assert again.ingestion == json.loads(json.dumps(memo.hpu().ingestion))
    assert again.store.to_document() == HPU.load(tmp_path / "p.db").store.to_document()
    assert main(["init", "--seed", str(out), "--db", str(tmp_path / "q.db")]) == 0
    capsys.readouterr()
    assert main(["source", "O2", "--db", str(tmp_path / "q.db")]) == 0 and "$4.0M" in capsys.readouterr().out
    assert main(["export", str(out), "--plan-only", *db]) == 0 and "ingestion" not in json.loads(out.read_text())
    assert main(["ingest", str(MEMO), "--out", str(out)]) == 0 and json.loads(out.read_text())["ingestion"]["review"]
    from hpu.store import StoreError
    with pytest.raises(StoreError, match="damaged"):
        HPU.from_document({**memo.document, "ingestion": {"review": 1}})


def test_accepted_loss_keeps_warning(tmp_path, capsys):
    db = ["--db", str(tmp_path / "p.db")]
    assert main(["ingest", str(MEMO), "--accept-loss", "--save", *db]) == 0
    assert "sentences 29, 87 were never resolved" in capsys.readouterr().err
    for cmd in ("status", "summary"):
        main([cmd, "--json", *db])
        got = capsys.readouterr()
        assert "--accept-loss" in got.err and json.loads(got.out)
    main(["ingest", str(MEMO), "--dismiss", "29,87", "--save", "--db", str(tmp_path / "q.db")])
    main(["status", "--db", str(tmp_path / "q.db")])
    assert "WARNING" not in capsys.readouterr().err


def test_a_lost_figure_is_unresolved_after_saving(tmp_path):
    result = ingest(SHORT.replace("Travel spend must stay within $70,000.", "Travel spend must stay within $70,000 and $9,000 per trip."))
    n = next(s.n for s in result.sentences if "$9,000" in s.text)
    result.hpu().save(tmp_path / "p.db")
    assert not result.report.review and HPU.load(tmp_path / "p.db").unresolved == [n]


def test_the_model_is_told_what_is_required():
    from hpu.heuristics import _schema_text
    text = _schema_text()
    action = next(line for line in text.splitlines() if line.startswith("  Action:"))
    assert "start_date*:date" in action and "due_date*:date" in action and "owner:" in action
    assert "Action->Resource  attributes: amount*" in text and "contribution, realized" in text


def test_a_chat_model_can_take_the_second_look():
    from hpu import ChatDecider
    plain = ingest(FIGURELESS).report
    asked = [d.sentence for d in plain.discards if d.sentence in plain.unchecked] + [d.sentence for d in plain.review]
    lost, vague = plain.unchecked[:2]
    rows = [{"n": n, "why": "a rule on hiring" if n == lost else "", "verdict": {lost: "Yes", vague: "unsure"}.get(n, "no")} for n in asked]
    client = Scripted(json.dumps(rows))
    r = ingest(FIGURELESS, decider=ChatDecider(client)).report
    why = {d.sentence: d.reason for d in r.review}
    assert why[lost].startswith("second look: a rule on hiring (was ") and "may be a commitment" in why[vague]
    assert r.second_opinion["flagged"] == sorted((lost, vague)) and not r.unchecked and len(client.prompts) == 1


@pytest.mark.parametrize("reply", ["no idea", "[1]", "{}", '[{"n": true, "verdict": "no"}, {"n": 9999, "verdict": "no"}, {"n": "x"}]', "[" * 5000, '[{"n": 1, "verdict": ["no"]}]'])
def test_what_the_second_look_does_not_answer_stays_unchecked(reply):
    from hpu import ChatDecider
    plain, r = ingest(FIGURELESS).report, ingest(FIGURELESS, decider=ChatDecider(Scripted(*[reply] * 20))).report
    assert r.unchecked == plain.unchecked and r.discards == plain.discards and r.review == plain.review


def test_the_second_look_asks_again_only_for_what_is_missing():
    from hpu import ChatDecider
    client = Scripted('[{"n": 1, "verdict": "no"}, {"n": 1, "verdict": "unsure"}]', '[{"n": 2, "why": "x", "verdict": "yes"}]', '[{"n": 3, "verdict": "no"}]')
    got = ChatDecider(client, size=2).second_look({1: "a", 2: "b", 3: "c"})
    assert got == {1: (0.5, ""), 2: (1.0, "x"), 3: (0.0, "")} and [p.count("[") for p in client.prompts] == [2, 1, 1]


def test_a_model_cannot_vouch_for_its_own_discards():
    text = "Date: March 1, 2026\n\nWe commit to 90 clinics by 2026-12-15. Nobody travels without a nod from Ana. Nice day.\n"
    reply = {"meta": {"as_of": "2026-03-01"}, "nodes": [{"id": "O1", "node": "Objective", "statement": "Clinics", "target_value": 90, "deadline": "2026-12-15"}],
             "provenance": {"O1": [1]}, "discards": [{"sentence": 2, "category": "zero_value", "reason": "restates sentence 1"},
                                                     {"sentence": 3, "category": "zero_value", "reason": "dismissed by a person"}]}
    assert ingest(text, Scripted(json.dumps(reply))).report.unchecked == [2, 3]


def test_a_person_can_send_a_discard_back_and_settle_it_again(tmp_path):
    ingest(FIGURELESS).hpu(actor="ann").save(tmp_path / "p.db")
    hpu = HPU.load(tmp_path / "p.db", actor="bob")
    n, before = hpu.ingestion["discards"][0]["sentence"], len(hpu.ingestion["discards"])
    entry = hpu.reopen([n], "this is a rule")
    assert entry["kind"] == "review" and n in hpu.unresolved and hpu.ingestion["retained"] is False and len(hpu.ingestion["discards"]) == before - 1
    hpu.save()
    hpu = HPU.load(tmp_path / "p.db", actor="bob")
    last = hpu.ingestion["decisions"][-1]
    assert (last["decision"], last["actor"], last["note"], last["sentence"]) == ("reopened", "bob", "this is a rule", n)
    with pytest.raises(StoreError, match="only discarded"):
        hpu.reopen([n])
    hpu.dismiss([n], "it is in the plan")
    assert n not in hpu.unresolved and len(hpu.ingestion["discards"]) == before
    with pytest.raises(StoreError, match="memo sentences"):
        hpu.rollback(entry["id"])


@pytest.mark.parametrize("text, value", [("$4.2 million", 4_200_000), ("4.2 Million", 4_200_000), ("$4.2-million", 4_200_000), ("$4.2M", 4_200_000), ("$4.2m", 4_200_000),
                                         ("3bn", 3_000_000_000), ("600 thousand", 600_000), ("600k", 600_000), ("1,200,000", 1_200_000), ("40%", 40), ("12", 12)])
def test_amounts_are_read_with_their_scale(text, value):
    assert _figures(f"The budget is {text} for the year", 2027) == {value} and quantity(text) == value


@pytest.mark.parametrize("text, value", [("4 mornings", 4), ("4 bids", 4), ("5 m of cable", 5), ("3 kiosks", 3), ("40 millionaires", 40)])
def test_words_that_only_start_like_a_scale_are_not_one(text, value):
    assert _figures(f"We bought {text}", 2027) == {value}


@pytest.mark.parametrize("written", ["$80 thousand", "$80k", "$80-thousand"])
def test_a_budget_in_words_is_the_same_plan(written):
    plain, words = ingest(SHORT), ingest(SHORT.replace("$80K", written).replace("$70,000", "$70 thousand"))
    same = lambda r: [{k: v for k, v in n.items() if k != "statement"} for n in r.document["nodes"]] + r.document["edges"]  # a statement quotes the memo
    assert same(words) == same(plain) and words.report.missing == [] == plain.report.missing


def test_a_scale_that_was_lost_is_still_reported():
    """The plan holds 4.2 where the memo says 4.2 million."""
    s = split("The travel budget is $4.2 million.")[0]
    doc = lambda n: {"meta": {}, "nodes": [{"id": "R1", "node": "Resource", "name": "Travel budget", "type": "budget", "capacity": n}], "edges": []}
    lost = lambda n: account("x", s, 2026, doc(n), {"R1": [1]}, [], [], "test").report.missing_from
    assert lost(4.2) == [1] and lost(4_200_000) == []


def test_list_items_are_read_one_by_one():
    text = ("# Work\n\n1. *Portal.* It needs the new system\n2. *System.* Cutover is May 22,\n   on a weekend.\n3) Memphis opens in September.\n\n"
            "- Budget is $3M\n- Headcount stays\n  at 165\n\nWe agreed on this in room\n12. Nobody took notes in 2026 or before\n7. That was it.\n")
    s, _ = split(text)
    assert [x.text for x in s] == [
        "*Portal.* It needs the new system", "*System.* Cutover is May 22, on a weekend.", "Memphis opens in September.",
        "Budget is $3M", "Headcount stays at 165", "We agreed on this in room 12.", "Nobody took notes in 2026 or before 7.", "That was it."]
    assert [x.n for x in s] == list(range(1, 9)) and {x.section for x in s} == {"Work"}


SHARE = "No more than 15% of revenue from any one customer."


@pytest.mark.parametrize("rule, text, wrong", [
    ("peak(R1) <= 165", SHARE, "165"), ("metric(M1) >= 0.15", SHARE, "share"), ("usage(R1) <= 15", SHARE, "share"),
    ("metric(M2) <= 15", SHARE, ""), ("metric(M2) <= 0.15", SHARE, ""), ("metric(M2) >= 15", SHARE, "minimum"),
    ("usage(R1) <= 50000", "Anything over $50K needs Dev's sign-off.", "approval"), ("usage(R1) <= 3100000", "Anything over $50K needs Dev's sign-off.", "3,100,000"),
    ("usage(R1) <= 3000000", "The budget is $3M, and changing it needs approval.", ""), ("usage(R1) <= 80000", "Travel stays under $80K.", ""),
    ("peak(R1) <= 7", "She needs at most seven people.", ""), ("metric(M2) <= 40", "We keep at least 40% of them.", "maximum"),
    ("metric(M2) >= 40", "If it falls below 40% we stop.", ""), ("usage(R1) <= capacity(R1)", "Stay in budget.", ""),
    ("finish(A1) <= 2027-05-22", "No cutover in the last week of a quarter.", "2027-05-22"), ("finish(A1) <= 2027-03-31", "Done by the end of March.", ""),
    ("finish(A1) <= 2027-09-30", "Done by the end of Q3.", ""), ("finish(A1) <= 2027-12-31", "Done by year end.", ""), ("finish(A1) < 2027-05-14", "Done before May 14.", ""),
    ("finish(A1) <= 2027-06-30", "Done by the end of Q3.", "2027-06-30")])
def test_a_rule_must_say_what_its_sentence_says(rule, text, wrong):
    said = misstated(rule, [text], {"M1": "USD", "M2": "percent"}, 2027)
    assert wrong in said if wrong else said == ""


def test_a_wrong_rule_stays_out_of_the_plan_and_its_sentence_stays_open():
    text = ("Date: March 1, 2026\n\nWe commit to 90 clinics by 2026-12-15. Headcount is at most 165. No more than 15% of revenue from any one customer. "
            "The lab opens in May and anything over $50K needs approval.\n")
    rule = lambda i, e, s: {"id": i, "node": "Constraint", "expression": e, "statement": s}
    graph = {**GRAPH, "discards": [], "nodes": GRAPH["nodes"] + [
        {"id": "R1", "node": "Resource", "name": "Headcount", "type": "people", "capacity": 165}, rule("C1", "peak(R1) <= 165", "Headcount is at most 165"),
        rule("C2", "peak(R1) <= 165", "No more than 15% of revenue from any one customer"), rule("C3", "peak(R1) <= 165", "Over $50K needs approval"),
        {"id": "A1", "node": "Action", "description": "Open the lab", "start_date": "2026-03-01", "due_date": "2026-05-31"}],
        "edges": [["R1", "constrained_by", c, {}] for c in ("C1", "C2", "C3")], "provenance": {"O1": [1], "R1": [2], "C1": [2], "C2": [3], "C3": [4], "A1": [4]}}
    r = ingest(text, Scripted(json.dumps(graph)))
    assert [n["id"] for n in r.document["nodes"] if n["node"] == "Constraint"] == ["C1"] and [e[2] for e in r.document["edges"]] == ["C1"]
    assert [d.sentence for d in r.report.review] == [3] and "was left out" in r.report.review[0].reason and "165" in r.report.review[0].reason
    assert r.report.missing_from == [4] and r.report.missing[0].startswith("the rule “Over $50K needs approval”")
    settled = r.dismiss([3, 4]).report
    assert settled.retained and not settled.missing
    nowhere = {**graph, "provenance": {k: v for k, v in graph["provenance"].items() if k != "C2"}, "nodes": [{**n, "expression": "peak(R1) <= 777"} if n["id"] == "C2" else n for n in graph["nodes"]]}
    with pytest.raises(IngestError, match="C2 is a limit of 777"):
        ingest(text, Scripted(json.dumps(nowhere)), rounds=1)


def test_one_budget_is_not_spent_twice_over():
    action = lambda i: {"id": i, "node": "Action", "description": "Open sites", "start_date": "2026-03-01", "due_date": "2026-05-31"}
    graph = {**GRAPH, "nodes": GRAPH["nodes"] + [{"id": "R1", "node": "Resource", "name": "Marketing", "type": "budget", "capacity": 5000}, action("A1"), action("A2")],
             "provenance": {"O1": [1], "R1": [2]}, "discards": GRAPH["discards"][1:]}
    def uses(*amounts):
        r = ingest(TEXT, Scripted(json.dumps({**graph, "edges": [[f"A{i}", "consumes", "R1", {"amount": x}] for i, x in enumerate(amounts, 1)]})))
        return [e[3]["amount"] for e in r.document["edges"]], r.report.inferred
    assert uses(5000, 5000) == ([], ["left out that A1, A2 each use all of R1"])
    assert uses(5000) == ([5000], [])  # one that uses it all stays
    assert uses(3000) == ([], ["left out that A1 uses 3,000 of R1: the memo does not say so"])


def test_a_figure_kept_in_words_is_not_missing():
    memo = ("Date: January 4, 2027\n\nMina signs the reseller deal by March 5, 2027 for $150,000. Anything over $50K needs approval. "
            "If we have not landed 2 anchors by June 30, we stop.\n")
    action = {"id": "A1", "node": "Action", "description": "Sign the reseller deal for $150,000", "start_date": "2027-01-04", "due_date": "2027-03-05"}
    said = lambda i, s: {"id": i, "node": "Assumption", "statement": s}
    def missing(*more, **over):
        doc = {"meta": {"as_of": "2027-01-04"}, "nodes": [action | over, said("H1", "Anything over $50K needs approval"), said("H2", "If we have not landed 2 anchors by June 30, we stop"), *more],
               "edges": [], "provenance": {"A1": [1], "H1": [2], "H2": [3]}, "discards": []}
        return ingest(memo, Scripted(json.dumps(doc))).report.missing
    assert missing() == []
    budget = {"id": "R1", "node": "Resource", "name": "Program", "type": "budget", "capacity": 900000}
    assert [m.split()[0] for m in missing(budget)] == ["150000"]  # nothing charges it to the budget
    assert [m.split()[0] for m in missing(description="Sign it by March 5, 2027 for $150,000", due_date="2027-03-15")] == ["2027-03-05"]  # words do not excuse a wrong date


def test_words_do_not_hide_a_wrong_target():
    wrong = {**GRAPH, "nodes": [{**GRAPH["nodes"][0], "statement": "Reach $18M", "target_value": 1800000}], "discards": GRAPH["discards"][1:]}
    r = ingest("Date: March 1, 2026\n\nWe reach $18M by 2026-12-15. Nice day.\n", Scripted(json.dumps({**wrong, "discards": [{"sentence": 2, "category": "zero_value", "reason": "weather"}]})))
    assert [m.split()[0] for m in r.report.missing] == ["18000000"]
