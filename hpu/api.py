"""The HPU facade: compile, execute, propagate, report. This is the public Python API."""
from __future__ import annotations

import datetime as dt
import functools
import json
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterable

from . import compiler
from .heuristics import (Context, HeuristicProposer, LLMCompiler, Proposal, TemplateProposer,
                         Verdict, detach, suggest)
from .impact import Engine, ImpactReport, build_findings, problem_keys
from .judge import claims_of, strain_of
from .router import Order, RepairReport, Router, classify, subgraph_bits, telemetry
from .review import adopt, dismiss, open_sentences, reopen, unadopt
from .packs.protocol import DomainContext
from .packs.registry import DEFAULT, context
from .rules import Reader, RuleStack, is_fixed, portable, read_heuristics
from .search import check_weights
from .storage import ConflictError, SQLiteStorage, Storage
from .store import Change, Op, Store, StoreError, natural


class Rejected(ValueError):
    """The verifier refused a proposal. `verdict` holds the reasons."""

    def __init__(self, verdict: Verdict):
        self.verdict = verdict
        super().__init__("proposal rejected: " + "; ".join(verdict.reasons))


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _plans_only(method: Callable) -> Callable:
    """For what is written for business plans and has no counterpart in other domains yet."""
    @functools.wraps(method)
    def guarded(self: "HPU", *args: Any, **options: Any) -> Any:
        if not self.store.ctx.has(DEFAULT):
            raise StoreError(f"{method.__name__} works on {DEFAULT} only; this plan uses {' and '.join(self.store.ctx.names)}")
        return method(self, *args, **options)
    return guarded


class HPU:
    """mode='incremental' re-evaluates only affected nodes; mode='full' is the baseline.

    `heuristics` lays extra or patched instructions over the default set (layer 2); `rules` replaces that set (layers 0 and 1).
    `packs` names the domain packs, or gives them; the default is strategy-plans. `max_order` is the most
    expensive reasoning allowed; the default stops short of any model. `actor` is who to name in the log:
    set it to the signed-in user. `clients` maps an Order to its model; the environment is never consulted.
    `trace_store` (see `hpu.metalearn.traces`) records what people do with findings and repairs, with a copy of the plan. Without one nothing is recorded."""

    def __init__(self, store: Store | None = None, mode: str = "incremental",
                 heuristics: Any = None, max_order: Order | str = Order.L3_SEARCH, actor: str | None = None, clients: Any = None, rules: RuleStack | None = None, packs: Any = None,
                 trace_store: Any = None):
        if mode not in ("incremental", "full"):
            raise ValueError(f"unknown mode {mode!r}")
        self.store = store or Store(context(packs))
        ctx = self.store.ctx
        if packs is not None and context(packs) is not ctx:
            raise StoreError(f"the store given uses {' and '.join(ctx.names)}")
        if rules is not None and rules.ctx is not ctx:
            raise StoreError(f"the rules given are for {' and '.join(rules.ctx.names)}")
        custom = read_heuristics(heuristics or [])
        self.custom: list[dict[str, Any]] = custom["heuristics"]  # records laid over the defaults
        self.custom_utility: dict[str, Any] = custom["utility"]
        self.stack = rules or ctx.stack
        if self.custom or self.custom_utility:
            self.stack = self.stack.learn(self.custom, self.custom_utility)
        self.custom, self.custom_utility = self.stack.learned, self.stack.learned_utility
        self.utility = check_weights(self.custom_utility, self.stack.utility)
        self.max_order = Order.parse(max_order)
        self.engine = Engine(self.store, self.stack.rules)
        self.mode = mode
        self.actor, self.clients, self.trace_store = actor, clients or {}, trace_store
        self.storage: Storage | None = None
        self.pinned: str | None = None  # the pack hash the plan was last saved with
        self.proposals: list[Proposal] = []
        self._proposals_head = -1
        self.ingestion: dict[str, Any] | None = None  # what ingest kept, dropped and why, if the plan came from prose
        self.engine.run(full=True)
        self._seal_all()

    # ---- load and save --------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path | Storage, mode: str = "incremental", quarantine: bool = False,
             strict_replay: bool = False, packs: Any = None, **options) -> "HPU":
        """Load .json, .yaml/.yml, an HPU SQLite database (any other suffix), or a plan in any other Storage. Options are those of
        the constructor; a database brings the heuristics saved with it unless others are given.

        A plan is judged by the core and domain heuristics of the engine that loads it. `strict_replay` judges it by exactly those it was
        saved with instead, and refuses if they are not there; `upgrade_rules` then moves it to the engine's own."""
        storage = path
        if isinstance(path, (str, Path)):
            path = Path(path)
            if not path.exists():
                raise StoreError(f"{path} does not exist")
            if path.suffix in (".json", ".yaml", ".yml"):
                if strict_replay:
                    raise StoreError("a plan document does not hold its heuristics; replay needs the database")
                return cls.from_document(_read(path), mode, quarantine, packs=packs, **options)
            storage = SQLiteStorage(path)
        saved = storage.read()
        if saved is None:
            raise StoreError(f"{storage} holds no plan")
        pin = json.loads(saved.kv.get("rule_stack", "{}"))
        pinned, store = pin.get("pack_hash"), Store(_agreed(packs, pin.get("packs")))
        kv = store.restore(saved)
        if strict_replay:
            if options.keys() & {"heuristics", "rules"}:
                raise StoreError("a strict replay uses the heuristics saved with the plan; do not give others")
            hpu = cls(store, mode, rules=_pinned_stack(kv, pinned, store.ctx), **options)
        else:
            if "heuristics" not in options:
                options["heuristics"] = _still_allowed(kv.get("heuristics"), options.get("rules") or store.ctx.stack)
            hpu = cls(store, mode, **options)
        hpu.storage, hpu.pinned = storage, pinned
        saved = kv.get("proposals") or {"head": -1, "items": []}
        hpu.proposals = [Proposal(**p) for p in saved["items"]]
        hpu._proposals_head = saved["head"]
        hpu.ingestion = kv.get("ingestion")
        return hpu

    @classmethod
    def from_document(cls, doc: dict[str, Any], mode: str = "incremental",
                      quarantine: bool = False, packs: Any = None, **options) -> "HPU":
        meta = doc.get("meta") if isinstance(doc, dict) else None
        store = Store(_agreed(packs, meta.get("packs") if isinstance(meta, dict) else None))
        store.load_document(doc, quarantine)
        hpu = cls(store, mode, **options)
        if (record := doc.get("ingestion")) is not None:
            if not isinstance(record, dict) or not all(isinstance(record.get(k), t) for k, t in
                                                       (("review", list), ("discards", list), ("provenance", dict), ("source", dict))):
                raise StoreError("the plan document's 'ingestion' record is damaged; remove it to load the plan without it")
            hpu.ingestion = record
        return hpu

    def save(self, path: str | Path | Storage | None = None, source: bool = True) -> list[str]:
        """Save to a JSON file, or to SQLite or another Storage, writing only changed chunks. Returns chunks written.
        `source=False` leaves the memo's sentences and discard log out of a JSON file."""
        storage = self.storage if path is None else path
        if storage is None:
            raise StoreError("no database attached; give a path")
        if isinstance(storage, (str, Path)):
            path = Path(storage)
            storage = SQLiteStorage(path)
        if isinstance(path, Path) and path.suffix == ".json":
            doc = self.store.to_document()
            doc["meta"]["pack_hash"] = self.pack_hash
            if self.store.ctx.names != (DEFAULT,):
                doc["meta"]["packs"] = list(self.store.ctx.names)
            if self.ingestion and source:
                doc["ingestion"] = self.ingestion
            path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
            return sorted(self.store.hashes)
        extra = {"proposals": {"head": self._proposals_head, "items": [asdict(p) for p in self.proposals]},
                 "heuristics": {"heuristics": portable(self.custom), "utility": self.custom_utility}}
        if storage != self.storage or self.pinned != self.pack_hash:  # each set is kept under its own hash, so that an older one can still be replayed
            extra |= {"rule_stack": {"pack_hash": self.pack_hash, "packs": list(self.store.ctx.names)}, f"rules:{self.pack_hash}": self.stack.to_dict()}
        if self.ingestion:
            extra["ingestion"] = self.ingestion
        batch = self.store.batch(extra, new=storage != self.storage)
        storage.write(batch)
        self.store.saved()
        self.storage, self.pinned = storage, self.pack_hash
        return sorted(batch.chunks)

    @property
    def pack_hash(self) -> str:
        """Names the exact heuristics and weights this plan is judged by. Every log entry carries it."""
        return self.stack.pack_hash

    @property
    def head(self) -> int:
        """How many changes the plan has seen. Hand it to a client, and check it with `expect` when they write."""
        return len(self.store.log)

    def expect(self, head: int) -> None:
        """Refuse to go on if the plan has changed since `head`. The error's `since` lists what was done."""
        if head != self.head:
            raise ConflictError(f"the plan changed since version {head}; it is now at {self.head}", head, self.head, self.store.log[max(head, 0):])

    def _seal_all(self) -> None:
        self.store.seal(self.store.members)

    @property
    def unresolved(self) -> list[int]:
        """Memo sentences that were still under review, or lost figures, when the plan was saved with --accept-loss."""
        return open_sentences(self.ingestion or {})

    def dismiss(self, sentences: Any, note: str = "") -> dict[str, Any]:
        """Settle memo sentences left open when the plan was saved. Logged like an edit; returns the log entry."""
        entry = self._decide(dismiss, "dismiss memo sentences", sentences, note)
        if self.trace_store is not None:
            self._trace("dismiss", None, sentences=sorted(set(sentences)))
        return entry

    def reopen(self, sentences: Any, note: str = "") -> dict[str, Any]:
        """Send discarded memo sentences back to review. Logged like `dismiss`, which can settle them again."""
        return self._decide(reopen, "send back memo sentences", sentences, note)

    @_plans_only
    def draft(self, sentence: int, client: Any, hint: str = "", rounds: int = 3) -> "Draft":
        """Ask a model for the change that would add a memo sentence to the plan. Nothing is applied: show it to a person, then `adopt` it."""
        from .drafting import draft
        return draft(self, sentence, client, hint, rounds)

    @_plans_only
    def loose_work(self) -> dict[str, dict[str, str] | None]:
        """Actions that serve no goal yet, each with the goal the plan itself points to ({"goal", "why"}), if there is one."""
        from .linking import hints, loose
        found = hints(self)
        return {a: found.get(a) for a in loose(self)}

    @_plans_only
    def suggest_links(self, client: Any, rounds: int = 2) -> dict[str, dict[str, Any]]:
        """Ask a model which goal each piece of loose work serves. Nothing is applied: a person decides, then `connect` does it."""
        from .linking import suggest
        return suggest(self, client, rounds)

    @_plans_only
    def connect(self, links: dict[str, str], standalone: Iterable[str] = ()) -> ImpactReport:
        """Make each of these actions serve a goal: {action: goal}. The links carry no figure for how much the work adds.
        Actions in `standalone` are fine without a goal."""
        from .linking import connect
        return self.apply(connect(self, links, standalone))

    @_plans_only
    def coverage(self, goal: str) -> dict[str, Any]:
        """What the work behind a goal adds, against what it still needs, and which of it is only estimated."""
        from .linking import coverage
        return coverage(self, goal)

    @_plans_only
    def estimate(self, goal: str, figures: dict[str, float | None]) -> ImpactReport:
        """Record estimates of what actions add to a goal: {action: figure, or None for no figure}."""
        from .linking import estimate
        return self.apply(estimate(self, goal, figures))

    def adopt(self, sentence: int, change: Any, note: str = "") -> ImpactReport:
        """Apply a change that adds an open memo sentence to the plan, and record that the sentence is in it. Like any edit it may bring
        problems to light. Rolling the change back opens the sentence again."""
        if sentence not in self.unresolved:
            raise StoreError(f"sentence {sentence} is not waiting for review")
        change = self.typed(change.to_dict() if isinstance(change, Change) else change)
        before = self._copy()
        report = self.apply(Change(f"add memo sentence {sentence}: {change.summary}" + (f" ({note})" if note else ""), change.ops, change.notes), "adopt")
        new = [op.id for op in change.ops if op.op == "add_node"]
        touched = [op.id for op in change.ops if "edge" not in op.op or not {op.id, op.dst} & set(new)]
        self.ingestion = adopt(self.ingestion, sentence, dict.fromkeys(touched), report.change_id, self.actor, note)
        if self.trace_store is not None:
            self._trace("adopt", before, sentence=sentence, ops=[asdict(o) for o in change.ops], change_id=report.change_id)
        return report

    def _decide(self, decide: Callable, what: str, sentences: Any, note: str) -> dict[str, Any]:
        if not self.ingestion:
            raise StoreError("this plan did not come from a memo")
        chosen = sorted(set(sentences))
        if not chosen:
            raise StoreError("no sentences given")
        self.ingestion = decide(self.ingestion, chosen, self.actor, note)
        empty = {"nodes": {}, "edges": {}, "meta": {}}
        return self.store.append_log("review", f"{what} {', '.join(map(str, chosen))}" + (f": {note}" if note else ""), [],
                                     {"before": empty, "after": empty}, [], _now(), actor=self.actor, pack_hash=self.pack_hash)

    # ---- execution ------------------------------------------------------------------------------
    def apply(self, change: Change, kind: str = "edit") -> ImpactReport:
        """Execute a typed change, propagate it, log it, and report."""
        started = time.perf_counter()
        delta = self.store.execute(change.ops)
        return self._commit(change, delta, kind, started)

    def _commit(self, change: Change, delta: dict, kind: str, started: float,
                reverts: str | None = None) -> ImpactReport:
        store, full = self.store, self.mode == "full"
        try:
            result = self.engine.run(delta["keys"], full=full)
        except Exception:  # a faulty rule must not leave a half-applied change behind
            store.revert(delta["before"])
            self.engine.run(full=True)
            raise
        return self._finish(change, delta, kind, started, reverts, result)

    def _finish(self, change: Change, delta: dict, kind: str, started: float, reverts: str | None,
                result: dict[str, Any]) -> ImpactReport:
        store, full = self.store, self.mode == "full"
        after = {n: store.derived.get(n, []) for n in result["before"]}
        dirty = set(delta["chunks"]) | {store.node(n)["chunk"] for n in after if n in store}
        rewritten = store.seal(store.members if full else dirty)
        if full:  # a chunk emptied by the change is no longer a member
            rewritten = sorted(set(rewritten) | set(store.seal(dirty)))
            store.last_rewritten = rewritten
        elapsed = (time.perf_counter() - started) * 1000
        entry = store.append_log(kind, change.summary, change.ops, delta, rewritten,
                                 _now(), reverts, self.actor, self.pack_hash)
        was, now = problem_levels(result["before"]), problem_levels(after)
        locality = {"mode": self.mode, "chunks_rewritten": len(rewritten),
                    "chunks_total": len(store.hashes), "chunk_ids": rewritten,
                    "nodes_written": len(delta["after"]["nodes"]),
                    "nodes_evaluated": len(result["evaluated"]), "rule_passes": result["runs"],
                    "nodes_total": store.g.number_of_nodes(), "elapsed_ms": elapsed}
        fresh = [f for n in sorted(after, key=natural) for f in after[n] if f"{n}:{f['level']}" in now - was]
        order, path, unresolved = classify(fresh, self.max_order)
        facts = telemetry(order, path, bits=subgraph_bits(self, result["evaluated"]), chunks=len(rewritten),
                          nodes=len(result["evaluated"]), fact_reads=result["fact_reads"], elapsed_ms=elapsed,
                          unresolved=unresolved)
        return self._report(entry["id"], change, sorted(now - was, key=_label_key),
                            sorted(was - now, key=_label_key), locality, facts)

    def _report(self, change_id: str, change: Change, new: list[str], resolved: list[str],
                locality: dict | None = None, telemetry_: dict | None = None) -> ImpactReport:
        findings = build_findings(self.store, self.store.derived)
        names = {n: compiler.title(self.store, n) for n in self.store.derived}
        return ImpactReport(change_id, change.summary, [str(o) for o in change.ops], change.notes,
                            findings, new, resolved, names, suggest(findings), locality or {},
                            self.store.ctx.risks(self.store, self.engine.facts) if self.max_order >= Order.L2_GRADED else [],
                            telemetry_ or {}, [f for n in sorted(self.engine.suppressed, key=natural) for f in self.engine.suppressed[n]],
                            self.store.ctx.commitments, self.store.ctx.words)

    def status(self) -> ImpactReport:
        """Everything flagged right now, without making a change."""
        return self._report("(current state)", Change("no change", []), [], [], None,
                            telemetry(Order.L0_BOOLEAN, [], bits=subgraph_bits(self, self.store.derived)))

    def preview(self, change: Change, probe: Callable[[dict, Verdict], None] | None = None) -> Verdict:
        """Critic: what would this change do? Executes it, looks, and undoes it. `probe(delta, verdict)`
        runs while the change is in place; it may read anything and must change nothing."""
        was = problem_keys(self.store.derived)
        try:
            delta = self.store.execute(change.ops)
        except (ValueError, TypeError) as err:
            return Verdict(False, [f"not a valid edit: {err}"])
        try:
            self.engine.run(delta["keys"])
            now = problem_keys(self.store.derived)
            fresh = sorted((k for k in now - was if k[1] != "stale"), key=lambda k: natural(k[0]))
            stale = sorted((k for k in now - was if k[1] == "stale"), key=lambda k: natural(k[0]))
            reasons = [f"{n} becomes {level}: "
                       + next(f["message"] for f in self.store.derived[n] if f["level"] == level)
                       for n, level in fresh]
            gone = sorted(was - now, key=lambda k: natural(k[0]))
            verdict = Verdict(not fresh, reasons, [f"{n}:{lv}" for n, lv in gone],
                              [f"{n}:{lv}" for n, lv in fresh], [f"{n}:{lv}" for n, lv in stale])
            if probe:
                probe(delta, verdict)
        finally:
            undo = self.store.revert(delta["before"])
            self.engine.run(undo["keys"])
        return verdict

    # ---- typed edits --------------------------------------------------------------------------------
    def edit(self, element: str, **changes) -> ImpactReport:
        """Edit fields of any element, e.g. edit("H1", holds=False)."""
        return self.apply(compiler.compile_edit(self.store, element, changes))

    @_plans_only
    def edit_objective(self, id: str, **changes) -> ImpactReport:
        return self.apply(compiler.compile_edit(self.store, id, changes, "Objective"))

    @_plans_only
    def add_objective(self, statement: str, metric: str, target: Any, deadline: str, **options) -> ImpactReport:
        """Options: strategy, priority, basis ('absolute' or 'delta')."""
        return self.apply(compiler.compile_add_objective(self.store, statement, metric, target,
                                                         deadline, **options))

    @_plans_only
    def add_plan(self, objective: str, name: str, owner: str | None = None) -> ImpactReport:
        return self.apply(compiler.compile_add_plan(self.store, objective, name, owner))

    @_plans_only
    def add_action(self, description: str, plan: str, start: str, due: str, **options) -> ImpactReport:
        """Options: supports={objective: contribution}, consumes={resource: amount}, depends_on, owner."""
        return self.apply(compiler.compile_add_action(self.store, description, plan, start, due, **options))

    @_plans_only
    def remove_action(self, id: str) -> ImpactReport:
        return self.apply(compiler.compile_retire(self.store, id, "Action"))

    def remove(self, id: str) -> ImpactReport:
        return self.apply(compiler.compile_retire(self.store, id))

    @_plans_only
    def link_dependency(self, a: str, b: str, kind: str = "finish_to_start", lag: int = 0) -> ImpactReport:
        """Make action `a` depend on action `b`."""
        return self.apply(compiler.compile_link(self.store, a, b, kind, lag))

    @_plans_only
    def unlink_dependency(self, a: str, b: str) -> ImpactReport:
        return self.apply(Change(f"{a} no longer depends on {b}", compiler.unlink_ops(self.store, a, b)))

    @_plans_only
    def set_resource(self, id: str | None = None, **fields) -> ImpactReport:
        """Edit a resource, or create one when no id is given."""
        return self.apply(compiler.compile_resource(self.store, id, fields))

    def set_date(self, as_of: str) -> ImpactReport:
        """Move the plan's reference date, which decides what is overdue."""
        return self.apply(Change(f"as of {as_of}", [Op("set_meta", "as_of", values={"value": as_of})]))

    @_plans_only
    def tell(self, text: str, llm: LLMCompiler | None = None) -> ImpactReport:
        """Natural-language edit: the built-in grammar, or the given LLM. If the grammar fails and
        `max_order` allows a model, the router tries the configured ones."""
        if llm is not None:
            return self.apply(self.compile_text(text, llm))
        change, path = Router(self).compile(text)
        report = self.apply(change)
        if path:  # a model did the parsing, so that is the most reasoning this request used
            report.telemetry.update(telemetry(Order[path[-1]["to"]], path + report.telemetry["escalations"], **{
                k: report.telemetry[t] for k, t in (("bits", "representation_bits"), ("chunks", "chunks_rewritten"), ("nodes", "nodes_evaluated"),
                                                    ("fact_reads", "fact_reads"), ("elapsed_ms", "elapsed_ms"), ("unresolved", "unresolved"))}))
        return report

    @_plans_only
    def compile_text(self, text: str, llm: LLMCompiler | None = None) -> Change:
        """Compile a sentence without applying it."""
        if llm is None:
            return compiler.compile_nl(self.store, text)
        elements = {n: {"type": self.store.node(n)["type"], **self.store.node(n)["fields"]}
                    for n in self.store.ids()}
        return llm.compile(text, detach(elements), self.preview)

    def typed(self, change: Any) -> Change:
        """Serialized change back to a checked one."""
        return compiler.compile_json(change, self.store.ctx)

    # ---- history ------------------------------------------------------------------------------------------
    def history(self) -> list[dict[str, Any]]:
        return self.store.log

    def chunks_rewritten(self) -> list[str]:
        """Chunks rewritten by the last change."""
        return list(self.store.last_rewritten)

    def rollback(self, change_id: str) -> ImpactReport:
        """Undo one change. Refused if later changes touched or rely on the same elements.
        The rollback is itself logged, so it can be rolled back too."""
        started = time.perf_counter()
        entry = next((e for e in self.store.log if e["id"].lower() == change_id.lower()), None)
        if entry is None:
            raise StoreError(f"no change {change_id!r} in the history")
        if entry["kind"] == "review":
            raise StoreError(f"{entry['id']} was about memo sentences and changed no part of the plan")
        if entry["kind"] == "heuristics":
            raise StoreError(f"{entry['id']} changed the heuristics, not the plan; use reset_heuristics or load the old record")
        after, store = entry["after"], self.store
        moved = [n for n, d in after["nodes"].items()
                 if (dict(store.g.nodes[n]) if n in store else None) != d]
        moved += [k for k, a in after["edges"].items() if store.edge(*k.split("|")) != a]
        moved += [m for m, v in after["meta"].items() if store.meta.get(m) != v]
        if moved:
            raise StoreError(f"cannot roll back {entry['id']}: changed again since: {', '.join(sorted(moved))}")
        before = self._copy()
        delta = store.revert(entry["before"], strict=True)
        report = self._commit(Change(f"roll back {entry['id']} ({entry['summary']})", []), delta,
                              "rollback", started, reverts=entry["id"])
        if entry["kind"] == "adopt" and self.ingestion:
            self.ingestion = unadopt(self.ingestion, entry["id"])
        if self.trace_store is not None:
            self._trace("rollback", before, change_id=entry["id"], undone=entry["kind"], ops=entry["ops"])
        return report

    def reader(self) -> Reader:
        return Reader(self.store, self.store.derived, self.engine.facts)

    # ---- heuristics ----------------------------------------------------------------------------------------
    def context(self) -> Context:
        """A detached copy of the flagged elements, their neighbours, and incident edges."""
        g, flagged = self.store.g, [f["subject"] for f in build_findings(self.store, self.store.derived)]
        flagged = list(dict.fromkeys(flagged))
        edges = {}
        for n in flagged:
            for u, v, k, a in [*g.out_edges(n, keys=True, data=True), *g.in_edges(n, keys=True, data=True)]:
                edges[(u, k, v)] = a
        # Whatever depended on a removed action matters as well.
        gone = {v for u, k, v in edges if k == "depends_on" and g.nodes[v]["retired"]}
        for n in gone:
            for u, v, k, a in g.in_edges(n, keys=True, data=True):
                edges[(u, k, v)] = a
        near = sorted({x for u, _, v in edges for x in (u, v)} - set(flagged), key=natural)
        nodes = {n: {**{k: g.nodes[n][k] for k in ("type", "fields", "retired")},
                     "findings": self.store.derived.get(n, [])} for n in [*flagged, *near]}
        ordered = sorted(edges, key=lambda e: (natural(e[0]), e[1], natural(e[2])))
        return Context(detach(self.status().semantic()), detach(nodes),
                       [(u, k, v, detach(edges[(u, k, v)])) for u, k, v in ordered],
                       self.store.next_id, self.preview, self.store.meta.get("as_of"),
                       self.reader(), self.engine.rules)

    def propose(self, proposer: HeuristicProposer | None = None) -> list[Proposal]:
        """Ask a proposer for repairs. Nothing is applied."""
        self.proposals = (proposer or TemplateProposer()).propose(self.context())
        self._proposals_head = len(self.store.log)
        return self.proposals

    def repair(self, clients: dict[Order, Any] | None = None, decider: Any = None, **options) -> RepairReport:
        """Clear the hard problems with the lowest sufficient reasoning. Nothing is applied: the plans
        become the current proposals. Options: order, max_order, focus, top, weights, concede, depth, beam, max_states.
        `decider` (anything with probability(text, question)) judges what each plan claims."""
        report = Router(self, clients, decider).repair(**options)
        self.proposals, self._proposals_head = report.proposals, len(self.store.log)
        if self.trace_store is not None and report.problems:
            t = report.telemetry
            self._trace("repair", self._copy(), problems=report.problems, order=t["order_used"], escalations=t["escalations"], unresolved=t.get("unresolved"),
                        plans=[{"ops": p.change["ops"], "heuristics": p.heuristics, "assumptions": len(p.assumes), "utility": p.utility, "concedes": p.concedes} for p in report.plans])
        return report

    @_plans_only
    def claims(self, change: Any) -> dict[str, str]:
        """What a change takes for granted about each action, in words that a decision model can judge. Applies nothing."""
        return claims_of(self, self.typed(change) if isinstance(change, dict) else change)

    @_plans_only
    def strain(self, change: Any) -> dict[str, dict[str, Any]]:
        """How many times as much each dollar, person or day of an action has to do after a change. Needs no model. Applies nothing."""
        return strain_of(self, self.typed(change) if isinstance(change, dict) else change)

    def ask(self, about: str = "state", node: str | None = None, **options) -> dict[str, Any]:
        """Query without editing: 'state', 'why' or 'risk', for one element or for everything flagged."""
        return Router(self).ask(about, node, **options)

    def load_heuristics(self, source: Any) -> ImpactReport:
        """Lay heuristics (file, document, list or one record) over the current set and re-evaluate.
        A known id is patched, a new id is added. If anything fails, the old set stays."""
        doc = read_heuristics(source)
        return self._install(self.stack.learn(self.custom + doc["heuristics"], check_merge(self.custom_utility, doc["utility"], self.stack.utility)),
                             "heuristics: " + (", ".join(str(r.get("id")) for r in doc["heuristics"] if isinstance(r, dict)) or "utility"))

    def reset_heuristics(self) -> ImpactReport:
        return self._install(self.stack.learn([]), "heuristics: back to the defaults")

    def use_learned(self, records: Iterable[dict], utility: dict[str, Any] | None, summary: str) -> ImpactReport:
        """Replace what was learned, records and costs, and re-evaluate. Core and domain heuristics stay. If anything fails, the old set stays."""
        return self._install(self.stack.learn(records, utility), summary)

    def upgrade_rules(self, rules: RuleStack | None = None) -> ImpactReport:
        """Judge the plan by the engine's own core and domain heuristics from now on, or by `rules`. What the workspace learned stays."""
        new = (rules or self.store.ctx.stack).learn(self.custom, self.custom_utility)
        return self._install(new, f"heuristics: moved from {self.pack_hash[:12]} to {new.pack_hash[:12]}")

    def _install(self, stack: RuleStack, summary: str) -> ImpactReport:
        started, old = time.perf_counter(), self.engine.rules
        utility = check_weights(stack.learned_utility, stack.utility)
        self.engine.rules = stack.rules
        try:
            result = self.engine.run(full=True)
        except Exception:
            self.engine.rules = old
            self.engine.run(full=True)
            raise
        self.stack, self.custom, self.custom_utility, self.utility = stack, stack.learned, stack.learned_utility, utility
        empty = {"nodes": {}, "edges": {}, "meta": {}}
        return self._finish(Change(summary, []), {"before": empty, "after": empty, "keys": set(), "chunks": set(self.store.members)},
                            "heuristics", started, None, result)

    def apply_proposal(self, k: int) -> ImpactReport:
        """Apply proposal number k (from 1) if the verifier still accepts it."""
        if not self.proposals or self._proposals_head != len(self.store.log):
            raise StoreError("no proposals for the current state; run propose first")
        if not 1 <= k <= len(self.proposals):
            raise StoreError(f"proposal must be between 1 and {len(self.proposals)}")
        change = self.typed(self.proposals[k - 1].change)
        verdict = self.preview(change)
        if not verdict.ok:
            raise Rejected(verdict)
        before, chosen = self._copy(), self.proposals[k - 1]
        report = self.apply(change, kind="proposal")
        if self.trace_store is not None:
            self._trace("proposal", before, ops=[asdict(o) for o in change.ops], source=chosen.source, heuristic=chosen.heuristic, rank=k, offered=len(self.proposals), change_id=report.change_id)
        return report

    # ---- signals for learning, only with a trace store ------------------------------------------------------------
    def feedback(self, element: str, level: str, verdict: str) -> None:
        """Record a person's word on the plan as it is: this finding is 'wrong', or one was 'missed'. Changes nothing in the plan."""
        there = [f["rule"] for f in self._labelled(element).get(element, []) if f["level"] == level]
        if verdict not in ("wrong", "missed"):
            raise StoreError("feedback is either wrong or missed")
        if bool(there) != (verdict == "wrong"):
            raise StoreError(f"{element} is {'not' if verdict == 'wrong' else 'already'} flagged as {level}")
        from .metalearn.traces import TraceRecord, digest
        doc = self._copy()
        self.trace_store.add(TraceRecord(verdict, _now(), self.pack_hash, self.head, digest(doc), element, level, tuple(sorted(set(there)))), doc)

    def outcome(self, element: str, level: str, real: bool, snapshot: str | None = None) -> None:
        """Record what really happened: was there this problem with the element, in the plan as it is or as it was in a snapshot?"""
        self._labelled(element if snapshot is None else None)
        from .metalearn.traces import OutcomeRecord, digest
        doc = self._copy() if snapshot is None else self.trace_store.document(snapshot)
        if doc is None:
            raise StoreError(f"there is no snapshot {snapshot}")
        if all(n["id"] != element for n in doc["nodes"]):
            raise StoreError(f"the snapshot has no element {element!r}")
        self.trace_store.add(OutcomeRecord(element, level, real, _now(), digest(doc), self.pack_hash), doc)

    def _labelled(self, element: str | None) -> dict[str, list[dict]]:
        if self.trace_store is None:
            raise StoreError("nothing is being recorded; give a trace store")
        if element is not None:
            self.store.node(element)  # raises if unknown
        return self.store.derived

    def _copy(self) -> dict[str, Any] | None:
        """The plan as a document, for a trace store to keep. None, at no cost, without one."""
        if self.trace_store is None:
            return None
        doc = self.store.to_document()
        if self.store.ctx.names != (DEFAULT,):
            doc["meta"]["packs"] = list(self.store.ctx.names)
        return json.loads(json.dumps(doc))

    def _trace(self, kind: str, doc: dict[str, Any] | None, **data: Any) -> None:
        """Keep a signal. The person's action has been carried out by now, so a store that fails must not make it look otherwise."""
        from .metalearn.traces import TraceRecord, digest
        try:
            self.trace_store.add(TraceRecord(kind, _now(), self.pack_hash, self.head, digest(doc) if doc is not None else None, data=data), doc)
        except Exception as err:  # noqa: BLE001 - whatever the store is
            warnings.warn(f"this was not recorded for learning: {err}", stacklevel=3)

    # ---- inspection --------------------------------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        s = self.store
        counts = {t: len(s.ids(t)) for t in s.ctx.node_types}
        common = {"as_of": s.meta.get("as_of"), "counts": counts, "edges": s.g.number_of_edges(),
                  "chunks": {c: {"version": s.versions[c], "hash": s.hashes[c], "nodes": len(s.members[c])} for c in sorted(s.hashes)},
                  "flagged": len(s.derived)}
        if not s.ctx.has(DEFAULT):
            return common
        objectives = []
        for o in s.ids("Objective"):
            f = s.node(o)["fields"]
            metric = next((s.node(m)["fields"]["name"] for m, _ in s.out(o, "measured_by")), None)
            covered = not any(x["level"] == "uncovered" for x in s.derived.get(o, []))
            objectives.append({"id": o, "statement": f["statement"], "metric": metric,
                               "target": f["target_value"], "basis": f["target_basis"],
                               "deadline": f["deadline"], "status": f["status"], "covered": covered})
        return {"intent": [s.node(i)["fields"]["statement"] for i in s.ids("Intent")],
                **common, "objectives": objectives}

    def verify(self) -> bool:
        """Do the maintained findings and graded facts equal a from-scratch recompute?"""
        maintained = detach(self.store.derived), detach(self.engine.facts)
        self.engine.run(full=True)
        return maintained == (self.store.derived, self.engine.facts)


def check_merge(old: dict[str, Any], new: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    check_weights(new, base)
    return {**old, **new, **({"unresolved": {**old.get("unresolved", {}), **new.get("unresolved", {})}}
                             if "unresolved" in old or "unresolved" in new else {})}


def _still_allowed(saved: dict[str, Any] | None, stack: RuleStack) -> dict[str, Any] | None:
    """A workspace's saved heuristics, without changes to any that have since become core or locked: the plan must still open."""
    fixed = {k for k, x in stack.base.items() if is_fixed(x)}
    records = (saved or {}).get("heuristics", [])
    if gone := sorted({r["id"] for r in records} & fixed):
        warnings.warn(f"saved changes to {', '.join(gone)} no longer apply: core heuristics cannot be changed", stacklevel=3)
        return {**saved, "heuristics": [r for r in records if r["id"] not in fixed]}
    return saved


def _agreed(asked: Any, saved: list[str] | None) -> DomainContext:
    """The packs a plan is to be opened with: those it was saved with, unless it does not say. They may be given as objects, for packs that are
    not installed, but not be others."""
    if saved is not None and not (isinstance(saved, list) and saved and all(isinstance(n, str) for n in saved)):
        raise StoreError("the plan's 'packs' must be a list of domain pack names")
    if asked is None:
        return context(saved)
    ctx = context(asked)
    if saved is not None and list(ctx.names) != list(saved):
        raise StoreError(f"this plan was saved with {' and '.join(saved)}, not {' and '.join(ctx.names)}")
    return ctx


def _pinned_stack(kv: dict[str, Any], pinned: str | None, ctx: DomainContext) -> RuleStack:
    doc = kv.get(f"rules:{pinned}")
    if doc is None:
        raise StoreError("this plan was saved without its heuristics, so it cannot be replayed exactly; load and save it once to pin them")
    stack = RuleStack(doc["core"], doc["domain"], doc["utility"], doc["learned"], doc["learned_utility"], ctx=ctx)
    if stack.pack_hash != pinned:
        raise StoreError(f"the heuristics saved with this plan no longer give {pinned[:12]}: they were altered, or this engine runs them differently")
    return stack


def problem_levels(findings: dict[str, list[dict]]) -> set[str]:
    return {f"{n}:{f['level']}" for n, fs in findings.items() for f in fs}


def _label_key(label: str) -> tuple:
    n, _, level = label.rpartition(":")
    return natural(n), level


def _read(path: Path) -> dict[str, Any]:
    text = path.read_text()
    try:
        if path.suffix == ".json":
            return json.loads(text)
        try:
            import yaml
        except ImportError:
            raise StoreError("reading YAML needs the optional pyyaml package") from None
        # YAML parses bare dates into date objects; turn them back into ISO text.
        return json.loads(json.dumps(yaml.safe_load(text), default=str))
    except ValueError as err:
        raise StoreError(f"cannot read {path}: {err}") from None
