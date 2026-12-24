"""Bounded search, and routing to the lowest sufficient order."""
import copy
import json

import pytest

from hpu import HPU, CompileError, Order
from hpu.cli import main
from hpu.search import Search
from hpu.store import Change, Op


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


def spend(hpu, **amounts):
    hpu.apply(Change("spend", [Op("set_edge", a, "consumes", "R1", {"amount": n}) for a, n in amounts.items()]))
    return hpu


def finish(hpu, *actions):
    hpu.apply(Change("done", [Op("set", a, values={"status": "done"}) for a in actions]))


def test_a_deeper_budget_cut_costs_more(hpu):
    """50K too much: A9 would lose an eleventh of its money, A14 half."""
    big, small = spend(hpu, A9=550_000).repair().plans[:2]
    assert (big.title, small.title) == ("cut A9 spend on R1 by 50,000", "cut A14 spend on R1 by 50,000")
    assert big.breakdown["budget cut"] == pytest.approx(1) and small.breakdown["budget cut"] == pytest.approx(10)
    assert big.utility > small.utility and not small.concedes


def test_a_larger_action_is_offered_when_the_least_important_cannot_cover_it(unwritten):
    plans = spend(unwritten, A10=600_000, A13=310_000).repair().plans  # 60K too much; A14 has 100K
    assert plans[0].title == "cut A10 spend on R1 by 60,000"
    plans = spend(unwritten, A14=50_000, A13=360_000).repair().plans  # still 60K too much, and A14 has only 50K
    assert plans[0].title == "cut A10 spend on R1 by 60,000" and not any("cut A14" in p.title for p in plans)


def test_a_cut_of_most_of_a_budget_is_not_the_easy_answer(hpu):
    finish(hpu, "A9", "A10")
    r = spend(hpu, A9=750_000).repair()  # the only single step takes 250K of A13's 300K
    first, cut = r.plans[:2]
    assert "relax constraint C1" in first.title and cut.title == "cut A13 spend on R1 by 250,000"
    assert cut.concedes and first.utility > cut.utility
    assert Search(hpu, weights={"budget_cut": 0}).run().plans[0].title == cut.title


def test_no_plan_raises_spending_and_takes_it_back(squeezed):
    """More money is assumed to bring more. Giving it back afterwards must not keep the gain."""
    r = Search(squeezed).run(top=50)
    assert len(r.plans) > 5 and r.stats["pruned"]["contradictory"]
    for p in r.plans:
        assert not any(f"more of R1 on {a}" in p.title and f"cut {a} spend" in p.title for a in ("A9", "A10", "A13", "A14"))


def test_moving_money_between_budgets_is_not_a_cut(hpu):
    hpu.apply(Change("second budget", [Op("add_node", "R9", "Resource", values={"name": "Events", "type": "budget", "capacity": 500_000})]))
    search = Search(hpu)
    def cost(*ops):
        return search.evaluate([{"title": "x", "ops": list(ops), "assumes": None}], expand=False).breakdown["budget cut"]
    less = Op("set_edge", "A13", "consumes", "R1", {"amount": 100_000})
    assert cost(less) == pytest.approx(20)
    assert cost(less, Op("add_edge", "A13", "consumes", "R9", {"amount": 200_000})) == 0
    assert cost(Op("remove_edge", "A13", "consumes", "R1")) == pytest.approx(990)  # finite, and never worth it
    assert cost(Op("retire", "A13")) == 0  # dropped work has its own price
    assert cost(Op("set_edge", "A12", "consumes", "R2", {"amount": 1})) == 0  # people are not money


@pytest.fixture
def unwritten(hpu):
    """R1 with no written limit: only its size, 1.3M."""
    hpu.apply(Change("no limits", [Op("retire", "C1"), Op("retire", "C3")]))
    return hpu


def test_an_overspent_budget_without_a_written_limit_offers_a_cut(unwritten):
    r = spend(unwritten, A9=650_000).repair()  # 1.35M is needed
    p = next(p for p in r.plans if "A14" in p.title)
    assert r.resolved and p.title == "cut A14 spend on R1 by 50,000" and p.heuristics == ["R-CUT-OVERSPEND"]
    assert p.assumes == ["A14 still delivers its contribution on a smaller budget"]
    assert not unwritten.apply_proposal(r.plans.index(p) + 1).invalid and unwritten.store.edge("A14", "consumes", "R1")["amount"] == 50_000


def test_a_large_cut_is_weighed_against_a_larger_budget(unwritten):
    finish(unwritten, "A9", "A10")
    plans = spend(unwritten, A9=850_000).repair().plans  # 250K of A13's 300K would have to go
    assert [p.title for p in plans[:2]] == ["raise R1 capacity to 1,550,000", "cut A13 spend on R1 by 250,000"]


def test_a_written_limit_decides_the_cut(hpu):
    plans = spend(hpu, A9=750_000).repair(order="L3").plans  # 1.45M needed, 1.3M there, 1.2M allowed
    assert not any("R-CUT-OVERSPEND" in p.heuristics for p in plans)


def test_money_already_spent_is_not_cut(unwritten):
    finish(unwritten, "A9", "A10", "A13", "A14")
    assert not any("cut" in p.title for p in spend(unwritten, A14=400_000).repair().plans)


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


BACKING = {"op": "set_edge", "id": "A7", "type": "consumes", "dst": "R3", "values": {"amount": 2.5}}
MORE = {"op": "set_edge", "id": "A7", "type": "supports", "dst": "O3", "values": {"contribution": 600_000}}
EARLY = {"op": "set", "id": "A11", "values": {"due_date": "2027-08-31"}}


class Model:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, user):
        self.calls += 1
        return self.reply


def test_models_are_called_only_when_allowed_and_checked(squeezed):
    bad = Model(json.dumps([{"title": "drop work", "change": {"summary": "x", "ops": [{"op": "retire", "id": "A9"}]}}]))
    good = Model(json.dumps([{"title": "bigger hires", "change": {"summary": "x", "ops": [EARLY, MORE, BACKING]}}]))
    clients = {Order.L4_MODEL: bad, Order.L5_LLM: good}
    assert not squeezed.repair(clients, max_states=1).resolved and bad.calls == good.calls == 0  # the default ceiling is L3
    r = squeezed.repair(clients, max_order="L5", max_states=1)  # a search cut short, so the models are needed
    assert r.resolved and r.telemetry["order_used"] == "L5_LLM" and bad.calls and good.calls == 1
    assert orders(r.telemetry) == ["L1_RULES", "L2_GRADED", "L3_SEARCH", "L4_MODEL", "L5_LLM"]


def test_a_model_can_be_asked_not_to_give_anything_up(hpu):
    """Seen from Qwen4-35B: asked to repair a raised target, it proposed lowering it again."""
    hpu.edit_objective("O3", target_value=4_400_000)
    lower = json.dumps([{"title": "aim lower", "change": {"summary": "x", "ops": [{"op": "set", "id": "O3", "values": {"target_value": 4_300_000}}]}}])
    more = json.dumps([{"title": "more deals", "change": {"summary": "x", "ops": [
        {"op": "set_edge", "id": "A11", "type": "supports", "dst": "O3", "values": {"contribution": 700_000}},
        {"op": "set_edge", "id": "A11", "type": "consumes", "dst": "R3", "values": {"amount": 2.5}}]}}])
    (plan,) = hpu.repair({Order.L4_MODEL: Model(lower)}, order="L4").plans
    assert plan.concedes
    stubborn = Model(lower)
    assert not hpu.repair({Order.L4_MODEL: stubborn}, order="L4", concede=False).plans and stubborn.calls == 5
    replies, told = [lower, more], []

    class Learns:
        def complete(self, system, user):
            told.append(user)
            return replies.pop(0)
    (plan,) = hpu.repair({Order.L4_MODEL: Learns()}, order="L4", concede=False).plans
    assert not plan.concedes and "gives up a goal" in told[1]


def test_model_is_told_when_its_plan_falls_short(squeezed):
    """Seen from Qwen4-35B: steps that only work together, offered as separate plans."""
    invented = [{"op": "add_node", "id": "R6", "type": "Resource", "values": {"name": "More money", "type": "budget", "capacity": 50_000}},
                {**BACKING, "op": "add_edge", "dst": "R6"}]
    replies = [json.dumps([{"title": "t", "change": {"summary": "x", "ops": ops}}])
               for ops in ([EARLY], [EARLY, MORE], [EARLY, MORE, *invented], [EARLY, MORE, BACKING])]
    prompts = []

    class Learns:
        def complete(self, system, user):
            prompts.append(user)
            return replies[len(prompts) - 1]
    r = squeezed.repair({Order.L4_MODEL: Learns()}, order="L4")
    assert "leaves O3:uncovered" in prompts[1] and "of the 3,400,000" in prompts[1]
    assert "gets no more of the people or budget" in prompts[2]  # a gap cannot be closed by declaring it closed
    assert "a resource the company does not have" in prompts[3]
    assert r.resolved and len(prompts) == 4 and r.plans[0].breakdown["assumptions"] == 6
    assert "A11 can finish by 2027-08-31" in str(r.plans[0].assumes) and "A7 really adds 600,000" in str(r.plans[0].assumes)


def adds(amount, a="A7", op="set_edge", **more):
    return {"op": op, "id": a, "type": "supports", "dst": "O3", "values": {"contribution": amount, **more}}


NEW = {"op": "add_node", "id": "A20", "type": "Action", "values": {"description": "Upsell", "start_date": "2027-06-01", "due_date": "2027-08-31"}}


@pytest.mark.parametrize("ops, why", [
    ([adds(900_000), BACKING], "for 625,000 at most"),  # a little more of a resource does not buy a lot more
    ([adds(900_000), {"op": "add_edge", "id": "A7", "type": "consumes", "dst": "R1", "values": {"amount": 2}}], "gets no more of the people or budget it already uses"),
    ([adds(600_000), BACKING, {**BACKING, "values": {"amount": 2}}], "gets no more of the people or budget it already uses"),  # given, then taken back
    ([NEW, adds(900_000, "A20", "add_edge")], "the plan has no figure for that"),
    ([adds(500_000, realized=True)], "already counted"),
    ([{"op": "set", "id": "M2", "values": {"current_value": 4_000_000}}], "how a goal is measured"),
])
def test_a_model_cannot_close_a_gap_with_its_own_figures(squeezed, ops, why):
    model = Model(json.dumps([{"title": "t", "change": {"summary": "x", "ops": [EARLY, *ops]}}]))
    told = []
    model.complete = lambda system, user: told.append(user) or model.reply
    assert not squeezed.repair({Order.L4_MODEL: model}, order="L4").plans and why in told[1]


def test_a_model_cannot_supply_a_figure_nobody_gave(hpu):
    """Seen live: two goals had no figures, so the model wrote some that matched the gaps exactly, with 2 dollars of budget behind each."""
    for a in ("A7", "A8", "A9", "A10", "A11"):
        if hpu.store.edge(a, "supports", "O3"):
            hpu.apply(hpu.typed({"summary": "x", "ops": [{"op": "remove_edge", "id": a, "type": "supports", "dst": "O3"}, {"op": "add_edge", "id": a, "type": "supports", "dst": "O3"}]}))
    assert "add 0 of the" in str(hpu.status().findings)
    token = [{"op": "add_edge", "id": "A7", "type": "consumes", "dst": "R1", "values": {"amount": 2}}, adds(3_000_000)]
    told = []

    class Invents:
        def complete(self, system, user):
            told.append(user)
            return json.dumps([{"title": "t", "change": {"summary": "x", "ops": token}}]) if len(told) == 1 else "[]"
    assert not hpu.repair({Order.L4_MODEL: Invents()}, order="L4", focus={"O3:uncovered"}).plans
    assert len(told) == 2 and "you must not make one up" in told[1]  # an empty answer is taken as one


def test_what_a_model_raises_is_marked_as_an_estimate(squeezed):
    ops = [EARLY, adds(600_000, estimated=False), BACKING]
    assert squeezed.repair({Order.L4_MODEL: Model(json.dumps([{"title": "t", "change": {"summary": "x", "ops": ops}}]))}, order="L4").resolved
    squeezed.apply_proposal(1)
    assert squeezed.store.edge("A7", "supports", "O3") == {"contribution": 600_000, "estimated": True}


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


# ---- the decision model as judge ----
class Judge:
    """Finds a claim unrealistic when it contains one of the given phrases."""

    def __init__(self, *phrases):
        self.phrases, self.asked = phrases, []

    def probability(self, text, question):
        self.asked.append(text)
        return 0.9 if any(p in text for p in self.phrases) else 0.2


def test_claims_are_written_out_with_their_means(squeezed):
    from hpu.judge import claims_of
    typed = squeezed.typed
    say = lambda *ops: claims_of(squeezed, typed({"summary": "x", "ops": list(ops)}))
    due = lambda **v: {"op": "set", "id": "A11", "values": v}
    text = say(due(due_date="2027-08-31"))["A11"]
    assert "2027-08-02 to 2027-09-24, 2 of" in text and "expected to add 600,000 to enterprise arr" in text
    assert text.endswith("Claim: with no extra resources, it can finish by 2027-08-31 instead of 2027-09-24.")
    assert "with 4 instead of 2 of" in say(due(due_date="2027-08-31"), {"op": "set_edge", "id": "A11", "type": "consumes", "dst": "R3", "values": {"amount": 4}})["A11"]
    assert not say(due(start_date="2027-07-01", due_date="2027-08-31"))  # moved, not squeezed
    new = say({"op": "add_node", "id": "A20", "type": "Action", "values": {"description": "Upsell", "start_date": "2027-06-01", "due_date": "2027-08-31"}},
              {"op": "add_edge", "id": "A20", "type": "supports", "dst": "O3", "values": {"contribution": 700_000}})
    assert "New action: Upsell" in new["A20"] and "no people or budget" in new["A20"] and "it adds 700,000 to enterprise arr" in new["A20"]


def test_doing_the_same_with_less_is_a_claim(hpu):
    cut = lambda *ops: hpu.claims({"summary": "x", "ops": list(ops)})
    spend = lambda n: {"op": "set_edge", "id": "A9", "type": "consumes", "dst": "R1", "values": {"amount": n}}
    text = cut(spend(100_000))["A9"]
    assert "with $100,000 instead of $350,000 of" in text and "it still finishes by 2027-07-30" in text and "it still adds" in text
    assert not cut(spend(400_000))  # more money for the same is no claim
    gone = cut({"op": "remove_edge", "id": "A9", "type": "consumes", "dst": "R1"})["A9"]
    assert "with $0 instead of $350,000 of" in gone
    assert "with 1 instead of 2 of" in cut({"op": "set_edge", "id": "A9", "type": "consumes", "dst": "R3", "values": {"amount": 1}})["A9"]


def test_money_moved_between_budgets_is_no_claim(hpu):
    hpu.apply(Change("part", [Op("add_node", "R6", "Resource", values={"name": "Launch", "type": "budget", "capacity": 400_000})]))
    assert not hpu.claims({"summary": "x", "ops": [{"op": "remove_edge", "id": "A9", "type": "consumes", "dst": "R1"},
                                                    {"op": "add_edge", "id": "A9", "type": "consumes", "dst": "R6", "values": {"amount": 350_000}}]})


def test_strain_is_plain_arithmetic(hpu):
    strain = lambda *ops: {i: (round(x["strain"], 2) if x["strain"] < 99 else "all of it", x["from"]) for i, x in hpu.strain({"summary": "x", "ops": list(ops)}).items()}
    uses = lambda r, n: {"op": "set_edge", "id": "A9", "type": "consumes", "dst": r, "values": {"amount": n}}
    brings = lambda n: {"op": "set_edge", "id": "A9", "type": "supports", "dst": "O3", "values": {"contribution": n}}
    due = lambda d: {"op": "set", "id": "A9", "values": {"due_date": d}}  # it runs from 2027-07-06 to 2027-07-30, 24 days
    assert strain(uses("R1", 175_000)) == {"A9": (2.0, ["money"])}
    assert strain(uses("R3", 1)) == {"A9": (2.0, ["people"])}
    assert strain(due("2027-07-18")) == {"A9": (2.0, ["time"])}
    assert strain(brings(1_800_000)) == {"A9": (1.5, ["result"])}
    assert strain(uses("R1", 175_000), due("2027-07-18")) == {"A9": (4.0, ["money", "time"])}
    assert strain(uses("R1", 175_000), brings(600_000)) == {}  # half the money, half the result
    assert strain(uses("R1", 525_000), brings(1_800_000)) == {} and strain(due("2027-08-30")) == {}
    assert strain(uses("R3", 4), due("2027-07-18")) == {}  # twice the people in half the time
    assert strain({"op": "remove_edge", "id": "A9", "type": "consumes", "dst": "R1"}) == {"A9": ("all of it", ["money"])}


def test_strain_counts_money_once_and_ignores_moving_it(hpu):
    hpu.apply(Change("part", [Op("add_node", "R6", "Resource", values={"name": "Launch", "type": "budget", "capacity": 400_000}), Op("add_edge", "R6", "part_of", "R1"),
                              Op("add_edge", "A9", "consumes", "R6", {"amount": 350_000})]))  # entered at both levels
    half = [{"op": "set_edge", "id": "A9", "type": "consumes", "dst": r, "values": {"amount": 175_000}} for r in ("R1", "R6")]
    assert hpu.strain({"summary": "x", "ops": half})["A9"]["strain"] == 2
    gone = {"summary": "x", "ops": [{"op": "remove_edge", "id": "A9", "type": "consumes", "dst": "R1"}]}
    assert hpu.strain(gone) == {} == hpu.claims(gone)  # the smaller budget still holds all of it


def test_a_chat_model_can_judge_claims_too(squeezed):
    from hpu.decision import COMMITS, UNREALISTIC, ChatDecider, DecisionError
    seen = []

    class Chat:
        def __init__(self, answer):
            self.answer = answer

        def complete(self, system, user):
            seen.append((system, user))
            return self.answer
    rows = json.dumps([{"n": 1, "why": "half the people", "verdict": "Unrealistic"}, {"n": 2, "why": "small", "verdict": "realistic"}, {"n": 9, "verdict": "realistic"}])
    assert ChatDecider(Chat(rows)).realism({1: "a", 2: "b"}) == {1: (1.0, "half the people"), 2: (0.0, "small")}
    assert "experienced operator" in seen[0][0] and seen[0][1] == "[1] a\n[2] b"
    assert ChatDecider(Chat(rows)).probability("a", UNREALISTIC) == 1.0
    with pytest.raises(DecisionError):
        ChatDecider(Chat("no idea")).probability("a", UNREALISTIC)
    with pytest.raises(DecisionError):
        ChatDecider(Chat(rows)).probability("a", {"type": "noul", "instructions": "other"})
    r = squeezed.repair(decider=ChatDecider(Chat(rows)))
    assert all(p.doubts for p in r.plans if squeezed.claims(p.change))


def test_no_judge_changes_nothing(squeezed):
    plain, content = squeezed.repair(), squeezed.repair(decider=Judge())
    assert [(p.title, p.utility) for p in plain.plans] == [(p.title, p.utility) for p in content.plans]
    assert "judge" not in plain.telemetry and content.telemetry["judge"]["claims"] and not content.telemetry["judge"]["rejected"]


def test_doubted_plans_come_last_and_say_why(squeezed):
    first = squeezed.repair().plans[0]
    before = state(squeezed)
    r = squeezed.repair(decider=Judge("399,000 instead of"))
    assert r.resolved and not r.plans[0].doubts and r.plans[0].title != first.title
    assert state(squeezed) == before


def test_when_every_ambitious_plan_is_doubted_an_honest_concession_is_left(squeezed):
    judge = Judge("Claim")
    r = squeezed.repair(decider=judge)
    assert r.resolved and r.plans[0].concedes and not r.plans[0].doubts and r.plans[1].doubts
    assert len(judge.asked) == len(set(judge.asked))  # each claim once


def test_when_every_plan_is_doubted_nothing_is_solved(hpu):
    hpu.edit_objective("O3", deadline="2027-08-31")
    r = hpu.repair(decider=Judge("Claim"), max_order="L2")
    assert r.plans and all(p.doubts for p in r.plans) and not r.resolved and "DOUBTED A" in r.to_text()
    assert "every plan unrealistic" in r.telemetry["unresolved"] and "L3_SEARCH is above" in r.telemetry["unresolved"]


def test_a_doubted_single_step_escalates_to_search(hpu):
    hpu.edit_objective("O3", deadline="2027-08-31")
    assert hpu.repair().telemetry["order_used"] == "L2_GRADED"
    r = hpu.repair(decider=Judge("Claim"))
    assert r.telemetry["order_used"] == "L3_SEARCH" and any("unrealistic" in e["why"] for e in r.telemetry["escalations"])


def test_a_model_is_told_which_claim_is_not_believed(squeezed):
    plan = lambda n: json.dumps([{"title": "t", "change": {"summary": "x", "ops": [
        {"op": "set", "id": "A11", "values": {"due_date": "2027-08-31"}},
        {"op": "set_edge", "id": "A11", "type": "consumes", "dst": "R3", "values": {"amount": n}},
        {"op": "set_edge", "id": "A11", "type": "supports", "dst": "O3", "values": {"contribution": 700_000}}]}}])
    prompts, replies = [], [plan(3), plan(4)]

    class Learns:
        def complete(self, system, user):
            prompts.append(user)
            return replies[len(prompts) - 1]
    r = squeezed.repair({Order.L4_MODEL: Learns()}, Judge("with 3 instead of 2"), order="L4")
    assert "not believable: A11: with 3 instead of 2" in prompts[1] and r.resolved and len(prompts) == 2


def test_a_broken_judge_is_an_error_not_approval(squeezed):
    from hpu.decision import DecisionError

    class Down:
        def probability(self, text, question):
            raise OSError("no route")
    model = Model(json.dumps([{"title": "t", "change": {"summary": "x", "ops": [EARLY, MORE, BACKING]}}]))
    for options in ({}, {"clients": {Order.L4_MODEL: model}, "order": "L4"}):
        with pytest.raises(DecisionError):
            squeezed.repair(decider=Down(), **options)
