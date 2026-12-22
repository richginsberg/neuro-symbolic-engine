"""Bounded search, and routing to the lowest sufficient order."""
import copy
import json

import pytest

from hpu import HPU, CompileError, Order
from hpu.cli import main
from hpu.search import Search


def state(hpu):
    s = hpu.store
    return copy.deepcopy((s.to_document(), s.hashes, s.versions, s.derived, s.log, s.last_rewritten, hpu.engine.facts))


@pytest.fixture
def squeezed(hpu):
    """No single move is enough: O3 needs 400K more and must finish a month sooner."""
    hpu.edit_objective("O3", target_value="4.4M", deadline="2027-08-31")
    return hpu


def test_search_beats_loosening_the_goal(squeezed):
    before = state(squeezed)
    r = Search(squeezed).run()
    best = r.plans[0]
    assert r.acceptable and not best.concedes and len(best.heuristics) >= 2
    assert best.utility > r.best_goal_loosening > r.do_nothing
    assert state(squeezed) == before  # nothing moved, not even versions or edge data
    assert squeezed.verify()


def test_reported_utility_is_the_sum_of_its_parts(squeezed):
    for p in Search(squeezed).run().plans:
        assert p.utility == pytest.approx(100 - sum(p.breakdown.values()), abs=1e-3)
        assert any("keeps O3 at 4,400,000" in t for t in p.tradeoffs) != p.concedes


def test_plans_do_what_they_say(squeezed):
    report = squeezed.repair()
    for k, plan in enumerate(report.plans, 1):
        r = squeezed.apply_proposal(k)
        assert not r.uncovered and not r.invalid
        squeezed.rollback(r.change_id)
        squeezed.repair()


def test_search_is_bounded_and_repeatable(squeezed):
    a, b = Search(squeezed).run(), Search(squeezed).run()
    assert [(p.title, p.utility) for p in a.plans] == [(p.title, p.utility) for p in b.plans]
    small = Search(squeezed).run(max_states=5)
    assert small.stats["states_explored"] == 5 and small.stats["stopped_early"]
    with pytest.raises(ValueError):
        Search(squeezed).run(depth=0)


def test_weights_decide_the_ranking(squeezed):
    free = {k: 0 for k in ("goal_changed", "target_loosened", "deadline_month")}
    assert Search(squeezed, weights={**free, "assumption": 50}).run().plans[0].concedes
    squeezed.load_heuristics({"utility": {**free, "assumption": 50}})  # the same preference, as data
    assert Search(squeezed).run().plans[0].concedes


def test_switching_off_a_heuristic_removes_its_moves(squeezed):
    assert "R-COMPRESS" in squeezed.repair().plans[0].heuristics
    squeezed.load_heuristics({"id": "R-COMPRESS", "enabled": False})
    assert all("R-COMPRESS" not in p.heuristics for p in squeezed.repair().plans)


# ---- router ----
def orders(t):
    return [e["to"] for e in t["escalations"]]


def test_edit_orders(hpu):
    t = hpu.edit_objective("O3", target_value=3_900_000).telemetry
    assert t["order_used"] == "L0_BOOLEAN" and not t["escalations"]
    t = hpu.edit("A9", status="invalidated").telemetry
    assert t["order_used"] == "L2_GRADED" and orders(t) == ["L1_RULES", "L2_GRADED"] and all(e["why"] for e in t["escalations"])
    hpu.rollback("CH0002")
    assert hpu.add_objective("Launch in EU", "arr", "1.5M", "2027-12-31", strategy="S1").telemetry["order_used"] == "L1_RULES"


def test_telemetry_matches_what_happened(hpu):
    r = hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
    t = r.telemetry
    assert (t["nodes_evaluated"], t["chunks_rewritten"], t["elapsed_ms"]) == tuple(
        r.locality[k] for k in ("nodes_evaluated", "chunks_rewritten", "elapsed_ms"))
    assert t["fact_reads"] > 0 and 0 < t["representation_bits"] < 8 * len(json.dumps(hpu.store.to_document()))
    assert t["estimated_compute_order"] == "10^5-10^7" and r.to_dict()["telemetry"] == t


def test_ceiling_is_respected(doc):
    hpu = HPU.from_document(doc, max_order="L1")
    r = hpu.edit_objective("O3", target_value="2x")
    assert r.telemetry["order_used"] == "L1_RULES" and "above the ceiling" in r.telemetry["unresolved"] and not r.risks
    with pytest.raises(ValueError, match="above the ceiling"):
        hpu.ask("risk")
    fix = hpu.repair(max_order="L2")
    assert fix.telemetry["order_used"] == "L2_GRADED" and "L3_SEARCH is above" in fix.telemetry["unresolved"]


def test_repair_uses_the_lowest_sufficient_order(doc):
    def fix(edit, **options):
        h = HPU.from_document(doc)
        edit(h)
        r = h.repair(**options)
        assert len(orders(r.telemetry)) == int(Order.parse(r.telemetry["order_used"])) or "order" in options
        return r
    assert fix(lambda h: None).telemetry["order_used"] == "L0_BOOLEAN"
    one = fix(lambda h: h.remove_action("A12"))
    assert one.telemetry["order_used"] == "L1_RULES" and one.resolved and "search" not in one.telemetry
    several = fix(lambda h: h.edit_objective("O3", deadline="2027-08-31"))
    assert several.telemetry["order_used"] == "L2_GRADED" and len(several.plans) == 2
    hard = fix(lambda h: h.edit_objective("O3", target_value="4.4M", deadline="2027-08-31"))
    assert hard.telemetry["order_used"] == "L3_SEARCH" and hard.resolved and hard.telemetry["search"]["states_explored"] > 0
    forced = fix(lambda h: h.remove_action("A12"), order="L3")
    assert orders(forced.telemetry) == ["L3_SEARCH"] and forced.resolved


def test_impossible_request_is_not_dressed_up_as_solved(hpu):
    hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
    r = hpu.repair()
    assert not r.resolved and "costs more than leaving" in r.telemetry["unresolved"]
    assert "None of these is acceptable" in r.to_text()


BACKING = {"op": "add_edge", "id": "A7", "type": "consumes", "dst": "R1", "values": {"amount": 10_000}}


class Model:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, user):
        self.calls += 1
        return self.reply


def test_models_are_called_only_when_allowed_and_checked(hpu):
    hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
    bad = Model(json.dumps([{"title": "drop work", "change": {"summary": "x", "ops": [{"op": "retire", "id": "A9"}]}}]))
    ops = [{"op": "set_edge", "id": "A7", "type": "supports", "dst": "O3", "values": {"contribution": 7_000_000}}, BACKING]
    good = Model(json.dumps([{"title": "bigger hires", "change": {"summary": "x", "ops": ops}}]))
    clients = {Order.L4_MODEL: bad, Order.L5_LLM: good}
    assert not hpu.repair(clients).resolved and bad.calls == good.calls == 0  # the default ceiling is L3
    r = hpu.repair(clients, max_order="L5")
    assert r.resolved and r.telemetry["order_used"] == "L5_LLM" and bad.calls and good.calls == 1
    assert orders(r.telemetry) == ["L1_RULES", "L2_GRADED", "L3_SEARCH", "L4_MODEL", "L5_LLM"]


def test_model_is_told_when_its_plan_falls_short(squeezed):
    """Seen from Qwen4-35B: steps that only work together, offered as separate plans."""
    early = {"op": "set", "id": "A11", "values": {"due_date": "2027-08-31"}}
    more = {"op": "set_edge", "id": "A7", "type": "supports", "dst": "O3", "values": {"contribution": 1_400_000}}
    invented = [{"op": "add_node", "id": "R6", "type": "Resource", "values": {"name": "More money", "type": "budget", "capacity": 50_000}},
                {**BACKING, "dst": "R6"}]
    replies = [json.dumps([{"title": "t", "change": {"summary": "x", "ops": ops}}])
               for ops in ([early], [early, more], [early, more, *invented], [early, more, BACKING])]
    prompts = []

    class Learns:
        def complete(self, system, user):
            prompts.append(user)
            return replies[len(prompts) - 1]
    r = squeezed.repair({Order.L4_MODEL: Learns()}, order="L4")
    assert "leaves O3:uncovered" in prompts[1] and "of the 3,400,000" in prompts[1]
    assert "gets no more people or budget" in prompts[2]  # a gap cannot be closed by declaring it closed
    assert "a resource the company does not have" in prompts[3]
    assert r.resolved and len(prompts) == 4 and r.plans[0].breakdown["assumptions"] == 6
    assert "A11 can finish by 2027-08-31" in str(r.plans[0].assumes) and "A7 really adds 1,400,000" in str(r.plans[0].assumes)


def test_missing_model_is_reported(hpu, monkeypatch):
    for name in ("HPU_LLM_MODEL", "HPU_SMALL_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
    r = hpu.repair(max_order="L5")
    assert r.telemetry["order_used"] == "L3_SEARCH" and "no model is configured" in r.telemetry["unresolved"]


def test_language_escalates_only_under_a_higher_ceiling(hpu, monkeypatch):
    from hpu import router
    reply = json.dumps({"summary": "x", "ops": [{"op": "set", "id": "O3", "values": {"target_value": 5_000_000}}]})
    monkeypatch.setattr(router.Router, "client", lambda self, order: Model(reply) if order is Order.L5_LLM else None)
    with pytest.raises(CompileError):
        hpu.tell("way more enterprise please")
    hpu.max_order = Order.L5_LLM
    t = hpu.tell("way more enterprise please").telemetry
    assert t["order_used"] == "L5_LLM" and t["escalations"][0]["to"] == "L5_LLM"


def test_ask(hpu):
    hpu.remove_action("A1")
    a = hpu.ask("state", "A11")
    assert a["answer"] == {"A11": ["invalid"]} and a["telemetry"]["order_used"] == "L0_BOOLEAN"
    why = hpu.ask("why", "A11")
    assert why["telemetry"]["order_used"] == "L1_RULES" and why["answer"]["A11"][0]["because"][-1][1] == "A1"
    risk = hpu.ask("risk")
    assert risk["telemetry"]["order_used"] == "L2_GRADED" and risk["answer"][0]["id"] == "O1"
    with pytest.raises(ValueError):
        hpu.ask("mood")


def test_cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HPU_DB", str(tmp_path / "p.db"))

    def run(*args, code=0):
        assert main(list(args)) == code
        out = capsys.readouterr()
        return out.out if code == 0 else out.err
    assert "if get(self, 'status') != 'done'" in run("heuristics", "A-SCHEDULE")  # works before init
    run("init")
    run("change", "--objective", "O3", "--set", "target_value=4.4M", "--set", "deadline=2027-08-31")
    assert "L3_SEARCH" in run("repair") and json.loads(run("repair", "--json", "--order", "L3"))["resolved"]
    assert "Impact report" in run("propose", "--apply-proposal", "1")
    assert "A-OWNER-OVERLAP" in run("heuristics", "--load", "data/house_rules.json")
    assert "DISABLED" in run("heuristics", "R-COMPRESS") and "A-OWNER-OVERLAP" in run("status")
    assert "A-OWNER-OVERLAP" not in run("heuristics", "--reset")
    assert "L2_GRADED" in run("ask", "risk") and "above the ceiling" in run("ask", "risk", "--max-order", "L0", code=2)
    assert "unknown reasoning order" in run("status", "--max-order", "L9", code=2)
    assert "no heuristic" in run("heuristics", "NOPE", code=2) and "match" in run("verify")
