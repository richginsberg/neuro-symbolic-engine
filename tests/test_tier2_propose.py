"""New heuristics from a model, and the person who decides. The model here is a stand-in with fixed answers, and the cases are made up:
they show what gets through and what does not, not how well a real model proposes."""
import json
import re

import pytest

from hpu import HPU, StoreError
from hpu.cli import main
from hpu.heuristics import LLMError
from hpu.hif import HeuristicError
from hpu.metalearn.backtest import ShadowBacktester
from hpu.metalearn.promote import Layer2Registry, NotPromoted, PrimitiveRequestStore, install, promote_candidate, rollback_layer2
from hpu.metalearn.propose import MissingPrimitiveRequest, Tier2Proposer, TraceClusterer
from hpu.metalearn.traces import TraceRecord, TraceStore, digest
from hpu.packs.registry import context
from test_backtest import outcome, shelf
from toy_pack import PACK, WHALE

CTX = context([PACK])
HEAVY = {"id": "W-HEAVY", "kind": "evaluate", "target_type": "Jar", "params": {"most": 5}, "when": ["get(self, 'litres') > params.most"],
         "then": {"level": "invalid", "message": "{num(get(self, 'litres'))} litres is more than a jar can take"}}
FEED = {"id": "W-FEED", "kind": "repair", "target_type": "Jar", "when": ["state(self) == 'stale'", "get(self, 'fed_on')"],
        "then": {"title": "feed {self}", "rationale": "it is hungry", "ops": [{"op": "set", "id": "{self}", "values": {"fed_on": "{meta('as_of')}"}}]}}


class Model:
    def __init__(self, *replies):
        self.replies, self.asked, self.systems = list(replies), [], []

    def complete(self, system, user):
        self.systems.append(system)
        self.asked.append(user)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


@pytest.fixture
def traces(tmp_path):
    return TraceStore.open(tmp_path / "t.db")


def missed(traces, n=6):
    """Jars of more than five litres burst, and nothing says so. Smaller ones hold."""
    for k in range(2 * n):
        doc = shelf(18, f"secret name {k}")
        doc["nodes"][0]["litres"] = 6 + k if k < n else 1 + k / 10
        for s in doc["nodes"][3:]:
            s["holds"] = 99
        traces.add(outcome(doc, k < n, level="invalid"), doc)
    return traces


def false_alarms(traces, n=6):
    """Small jars can wait. Large ones cannot."""
    for k in range(2 * n):
        doc = shelf(3 + k % 5, f"secret name {k}")
        doc["nodes"][0]["litres"] = 0.5 if k < n else 2
        doc["nodes"][3]["holds"] = 9
        doc["edges"] = [e for e in doc["edges"] if e[1] != "split_from"]
        traces.add(outcome(doc, k >= n), doc)
    return traces


def escalations(traces, n=6, order="L5_LLM"):
    for k in range(n):
        doc = shelf(3 + k % 5, f"secret name {k}")
        doc["edges"] = [e for e in doc["edges"] if e[1] != "split_from"]
        ops = [{"op": "set", "id": "J1", "type": None, "dst": None, "values": {"fed_on": "2027-03-20", "label": "secret remark"}}]
        traces.add(TraceRecord("repair", "", "h", snapshot=digest(doc), data={"problems": ["J1:stale"], "order": order, "plans": []}), doc)
        traces.add(TraceRecord("proposal", "", "h", snapshot=digest(doc), data={"ops": ops, "change_id": k}), doc)
    return traces


def ask(traces, *replies, base=None):
    model = Model(*replies)
    tries = Tier2Proposer(model, traces, base or CTX.stack).propose()
    assert len(tries) == 1
    return tries[0], model


# ---- what goes wrong ----
def test_mistakes_are_gathered_by_what_they_have_in_common(traces):
    for fill in (missed, false_alarms, escalations):
        fill(traces)
    got = {(c.kind, c.node_type, c.level, c.rules): (len(c.cases), len(c.right)) for c in TraceClusterer(traces, CTX.stack).clusters()}
    assert got == {("missed", "Jar", "invalid", ()): (6, 6), ("false alarm", "Jar", "stale", ("T-HUNGRY",)): (6, 6), ("escalation", "Jar", "stale", ()): (6, 0)}
    assert len({c.id for c in TraceClusterer(traces, CTX.stack).clusters()}) == 3


def test_a_few_mistakes_are_not_enough(traces):
    model = Model({"nothing": "x"})
    assert Tier2Proposer(model, missed(traces, 2), CTX.stack).propose() == [] and model.asked == []


def test_only_repairs_that_took_a_model_count_and_not_those_undone(traces, tmp_path):
    assert TraceClusterer(escalations(traces, order="L3_SEARCH"), CTX.stack).clusters() == []
    undone = escalations(TraceStore.open(tmp_path / "u.db"))
    for r in undone.traces("proposal"):
        undone.add(TraceRecord("rollback", "", "h", data={"change_id": r.data["change_id"], "ops": r.data["ops"]}))
    assert TraceClusterer(undone, CTX.stack).clusters() == []


# ---- proposals ----
def test_a_new_heuristic_for_what_nothing_flags(traces):
    t, model = ask(missed(traces), {"heuristic": HEAVY})
    assert t.candidate.record == HEAVY and t.candidate.rounds == 1 and t.candidate.report["passed"] and len(model.asked) == 1
    assert t.candidate.report["after"]["caught"] == 6 and t.candidate.report["before"]["caught"] == 0 and t.candidate.base_hash == CTX.stack.pack_hash
    assert "W-HEAVY" not in CTX.stack.rules


@pytest.mark.parametrize("suppress,level", [(True, None), (False, "warning")])
def test_an_exception_hides_or_replaces_a_false_alarm(traces, suppress, level):
    t, _ = ask(false_alarms(traces), {"heuristic": {**WHALE, "suppress": suppress}})
    assert t.candidate and t.candidate.report["after"]["false_alarms"] == 0 and t.candidate.report["before"]["false_alarms"] == 6
    assert t.candidate.report["after"]["caught"] == 6
    doc = shelf(3)
    hpu = HPU.from_document(doc, packs=[PACK], rules=CTX.stack.learn([t.candidate.record]))
    said = {f["level"] for f in hpu.store.derived.get("J1", [])}
    assert "stale" not in said and (level in said if level else not said)


def test_a_repair_from_what_a_model_did_before(traces):
    t, model = ask(escalations(traces), {"heuristic": FEED})
    assert t.candidate and t.candidate.record["kind"] == "repair" and t.candidate.report["passed"]
    assert "2027-03-20" in model.asked[0]


def test_a_function_that_does_not_exist_is_only_asked_for(traces, tmp_path):
    want = {"name": "humidity_near", "signature": "humidity_near(jar) -> number", "why": "jars burst when it is damp"}
    t, model = ask(missed(traces), {"missing_primitive": {**want, "name": "load_on"}}, {"missing_primitive": want})
    assert t.candidate is None and t.request.name == "humidity_near" and "load_on exists already" in t.rejected[0] and "load_on exists already" in model.asked[1]
    store = PrimitiveRequestStore(tmp_path / "r.db")
    assert store.requests() == [] and not store.path.exists()
    store.add(t.request)
    store.add(t.request)
    assert store.requests() == [t.request] and isinstance(t.request, MissingPrimitiveRequest) and "humidity_near" not in CTX.funcs


# ---- answers that do not get through ----
def bad(**changes):
    return {"heuristic": {**HEAVY, **changes}}


@pytest.mark.parametrize("reply,why", [
    (bad(when=["eval('1')"]), "unknown function 'eval'"),
    (bad(when=["__import__('os').system('true')"]), "is not allowed"),
    (bad(when=["self.__class__"]), "self has no fields"),
    (bad(when=["humidity_near(self) > 3"]), "unknown function 'humidity_near'"),
    (bad(when=["get(self, 'litres') >"]), "cannot parse"),
    (bad(layer=0), "leave out layer"), (bad(locked=True), "leave out layer"), (bad(id="T-HUNGRY"), "exists already"), (bad(id="lower case"), "id must be"),
    (bad(target_type="Shelf"), "target_type must be Jar"), ({"heuristic": FEED}, "kind evaluate"), ({"heuristic": WHALE}, "nothing to supersede"),
    ({"heuristic": [HEAVY]}, "one record"), ("I would rather not", "no JSON"), ([1], "one JSON object"),
    (bad(when=["self == 'J1'"]), "it names 'J1'"), (bad(when=["get(self, 'label') == 'secret name 3'"]), "it names"),
    (bad(when=["get(self, 'litres') > 0"]), "past plans it fails"),
    (bad(params={"most": 99}), "none of the cases right"),
    (bad(when=["get(self, 'litres') in [6, 7, 9, 10]"]), "none of those held back"),
])
def test_unsafe_or_useless_answers_are_sent_back_and_then_dropped(traces, reply, why):
    t, model = ask(missed(traces), reply)
    assert t.candidate is None and t.request is None and len(t.rejected) == len(model.asked) == 4 and "in 4 tries" in t.reason
    assert re.search(why, t.rejected[0]), t.rejected[0]
    assert "That was rejected" in model.asked[1] and "That was rejected" not in model.asked[0]


@pytest.mark.parametrize("fill,record", [(missed, HEAVY), (escalations, FEED)])
def test_a_runaway_answer_is_stopped(traces, fill, record):
    doubling = [{"let": {"a0": "[1, 2]"}}, *({"let": {f"a{i + 1}": f"[x for y in [a{i}, a{i}] for x in y]"}} for i in range(40)), "len(a40) > 0"]
    model = Model({"heuristic": {**record, "when": record["when"] + doubling}})
    (t,) = Tier2Proposer(model, fill(traces), CTX.stack, rounds=0).propose()
    assert t.candidate is None and "within its budget" in t.rejected[0] and len(model.asked) == 1


def test_an_answer_can_be_put_right_on_the_last_try(traces):
    t, model = ask(missed(traces), "no", bad(when=["eval('1')"]), bad(params={"most": 99}), {"heuristic": HEAVY})
    assert t.candidate.rounds == 4 and len(t.rejected) == 3


def test_an_exception_needs_a_deeper_fact(traces):
    without = {k: v for k, v in WHALE.items() if k != "requires_facts"}
    t, _ = ask(false_alarms(traces), {"heuristic": without}, {"heuristic": {**WHALE, "requires_facts": ["made_up"]}},
               {"heuristic": {k: v for k, v in without.items() if k not in ("supersedes", "suppress")}})
    assert t.candidate is None and "needs requires_facts" in t.rejected[0] and "no heuristic derives" in t.rejected[1] and "write an exception" in t.rejected[2]


def test_a_repair_must_clear_the_problem(traces):
    idle = {**FEED, "then": {**FEED["then"], "ops": [{"op": "set", "id": "{self}", "values": {"litres": 1}}]}}
    t, _ = ask(escalations(traces), {"heuristic": idle})
    assert t.candidate is None and "none of the cases right" in t.rejected[0]


def test_a_model_that_fails_or_has_nothing_to_say(traces):
    t, model = ask(missed(traces), LLMError("no connection"))
    assert "no connection" in t.reason and len(model.asked) == 1 and t.candidate is None
    t, model = ask(traces, {"nothing": "they differ"})
    assert t.reason == "they differ" and len(model.asked) == 1


def test_the_model_never_sees_free_text(traces):
    seen = []
    for fill in (missed, false_alarms, escalations):
        fill(traces)
    model = Model(bad(when=["get(self, 'label') + 1 > 0"]))
    tries = Tier2Proposer(model, traces, CTX.stack).propose()
    seen = "\n".join(model.asked + model.systems)
    assert len(tries) == 3 and "secret" not in seen and '"litres"' in seen and "keeps_cold" in seen and "rye" not in seen


def test_an_error_that_quotes_a_plan_is_cleaned_before_the_model_sees_it(traces):
    p = Tier2Proposer(Model(""), missed(traces), CTX.stack)
    assert p._scrub("cannot add 'secret name 3' to 1, or rye to 2") == "cannot add '[text]' to 1, or [text] to 2"


# ---- the person's side ----
@pytest.fixture
def queued(traces, tmp_path):
    registry = Layer2Registry(tmp_path / "learned.db")
    t, _ = ask(missed(traces), {"heuristic": HEAVY})
    return registry, registry.submit(t.candidate), traces


def test_nothing_takes_effect_until_a_person_says_so(queued):
    registry, name, traces = queued
    hpu = HPU.from_document(shelf(18), packs=[PACK])
    assert registry.active() is None and registry.versions() == [] and [c["status"] for c in registry.candidates()] == ["waiting"]
    assert install(hpu, registry) is None and "W-HEAVY" not in hpu.stack.rules
    for nobody in ("", "  ", None):
        with pytest.raises(StoreError, match="who decides"):
            promote_candidate(registry, name, ShadowBacktester(traces, CTX.stack), nobody)
    assert registry.versions() == []


def test_from_promotion_to_rollback_and_replay(queued, tmp_path):
    registry, name, traces = queued
    v1 = promote_candidate(registry, name, ShadowBacktester(traces, CTX.stack), "Ada", "makes sense")
    assert (v1.number, v1.by, registry.active()) == (1, "Ada", v1) and registry.versions()[0].learned == [] and registry.candidates("promoted")[0]["id"] == name
    false_alarms(traces)
    base = registry.stack(1, CTX)
    tries = Tier2Proposer(Model({"heuristic": WHALE}), traces, base).propose()
    v2 = promote_candidate(registry, registry.submit(next(t.candidate for t in tries if t.candidate)), ShadowBacktester(traces, base), "Bob")
    assert v2.number == 2 and {r["id"] for r in v2.learned} == {"W-HEAVY", "W-COLD"}

    doc = shelf(3)
    doc["nodes"][1]["litres"] = 8
    hpu = HPU.from_document(doc, packs=[PACK])
    assert install(hpu, registry) and hpu.pack_hash == v2.pack_hash and install(hpu, registry) is None
    judged = json.dumps([hpu.store.derived, hpu.engine.facts, hpu.engine.suppressed], sort_keys=True)
    assert "W-HEAVY" in judged and "W-COLD" in judged
    hpu.save(tmp_path / "locked.db")

    assert rollback_layer2(registry, 1, "Ada", "too lenient").number == 1 and registry.active().number == 1 and len(registry.versions()) == 3
    live = HPU.load(tmp_path / "locked.db", packs=[PACK])
    assert install(live, registry) and live.pack_hash == v1.pack_hash and "W-COLD" not in live.stack.rules
    for _ in range(2):  # the locked decision still replays as it was judged
        again = HPU.load(tmp_path / "locked.db", packs=[PACK], strict_replay=True)
        assert again.pack_hash == v2.pack_hash and json.dumps([again.store.derived, again.engine.facts, again.engine.suppressed], sort_keys=True) == judged
    assert registry.stack(2, CTX).pack_hash == v2.pack_hash
    assert [(h["did"], h["which"], h["by"]) for h in registry.history()] == [("made version", 0, "Ada"), ("made version", 1, "Ada"), ("made version", 2, "Bob"), ("went back to version", 1, "Ada")]


def test_promotion_tests_again_and_refuses(queued):
    registry, name, traces = queued
    for k in range(3):  # it has since turned out that heavy jars are fine
        doc = shelf(17, f"later {k}")
        doc["nodes"][0]["litres"] = 20 + k
        traces.add(outcome(doc, False, level="invalid"), doc)
    with pytest.raises(NotPromoted, match="no longer passes") as err:
        promote_candidate(registry, name, ShadowBacktester(traces, CTX.stack), "Ada")
    assert err.value.report.broken and registry.versions() == [] and registry.candidate(name)["status"] == "waiting"


def test_decisions_are_made_once_and_on_the_set_in_force(queued):
    registry, name, traces = queued
    other, _ = ask(traces, {"heuristic": {**HEAVY, "id": "W-OTHER"}})
    second = registry.submit(other.candidate)
    assert registry.submit(other.candidate) == second and len(registry.candidates()) == 2
    promote_candidate(registry, name, ShadowBacktester(traces, CTX.stack), "Ada")
    with pytest.raises(NotPromoted, match="promoted already"):
        promote_candidate(registry, name, ShadowBacktester(traces, CTX.stack), "Ada")
    with pytest.raises(NotPromoted, match="not those of version 1"):
        promote_candidate(registry, second, ShadowBacktester(traces, CTX.stack), "Ada")
    registry.reject(second, "Ada", "same thing twice")
    with pytest.raises(NotPromoted, match="rejected already"):
        promote_candidate(registry, second, ShadowBacktester(traces, registry.stack(1, CTX)), "Ada")
    for number, why in ((1, "active already"), (7, "no version 7")):
        with pytest.raises(StoreError, match=why):
            rollback_layer2(registry, number, "Ada")
    with pytest.raises(StoreError, match="only ever added to"):
        registry._run(lambda con: con.execute("DELETE FROM events"))


def test_what_was_learned_goes_in_whole_or_not_at_all():
    hpu = HPU.from_document(shelf(18), packs=[PACK])
    before = hpu.pack_hash
    with pytest.raises(HeuristicError):
        hpu.use_learned([{**HEAVY, "when": ["nope(self)"]}], None, "x")
    assert hpu.pack_hash == before and hpu.verify()


# ---- the command line ----
def test_the_command_line(doc, tmp_path, capsys, monkeypatch):
    traces = TraceStore.open(tmp_path / "t.db")
    for k in range(4):
        hpu = HPU.from_document(doc)
        hpu.edit("R1", capacity=900000 + k)
        plan = json.loads(json.dumps(hpu.store.to_document()))
        for r in ("R1", "R2"):
            traces.add(outcome(plan, r == "R1", r, "warning"), plan)
    record = {"id": "W-LARGE", "kind": "evaluate", "target_type": "Resource", "when": ["get(self, 'capacity') >= 900000"], "then": {"level": "warning", "message": "a large amount"}}
    model = Model({"heuristic": record})
    monkeypatch.setattr("hpu.cli._env_clients", lambda: {1: model})
    HPU.from_document(doc).save(tmp_path / "p.db")
    common = ["--traces", str(tmp_path / "t.db"), "--db", str(tmp_path / "p.db")]

    def do(*args):
        code = main(["metalearn", *args, *common, "--registry", str(tmp_path / "learned.db")])
        said = capsys.readouterr()
        return code, said.out + said.err
    assert "Nothing is waiting" in do("review")[1] and "No versions" in do("versions")[1] and "No functions" in do("requests")[1]
    code, said = do("propose")
    assert code == 0 and "Nothing has changed" in said, said
    (name,) = [c["id"] for c in Layer2Registry(tmp_path / "learned.db").candidates()]
    assert name in do("review")[1] and "get(self, 'capacity') >= 900000" in do("review", name)[1]
    code, said = do("promote", name)
    assert code == 2 and "--by NAME" in said and HPU.load(tmp_path / "p.db").custom == []
    code, said = do("promote", name, "--by", "Ada")
    assert code == 0 and "Version 1 is active" in said and [r["id"] for r in HPU.load(tmp_path / "p.db").custom] == ["W-LARGE"]
    assert "already" in do("install")[1] and "by Ada" in do("versions")[1]
    assert do("rollback", "0", "--by", "Ada")[0] == 0 and HPU.load(tmp_path / "p.db").custom == []
    assert do("rollback", "x", "--by", "Ada")[0] == 2
