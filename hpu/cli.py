"""Command line for the HPU. State lives in a SQLite file, created with `hpu init`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .api import HPU
from .compiler import CompileError, compile_json
from .decision import DecisionClient
from .heuristics import LLMClient, LLMCompiler, LLMError, LLMProposer
from .hif import LEVELS, render
from .impact import telemetry_text
from .ingest import dump, ingest
from .router import Order
from .rules import RULES, data_file
from .store import StoreError

SEED = data_file("seed_plan.json")


def _pairs(items: list[str] | None, what: str = "field=value") -> dict[str, str]:
    out = {}
    for item in items or []:
        key, eq, value = item.partition("=")
        if not eq or not key.strip():
            raise CompileError(f"expected {what}, got {item!r}")
        out[key.strip()] = value.strip()
    return out


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=os.environ.get("HPU_DB", ".hpu/plan.db"), help="plan database")
    common.add_argument("--actor", default=os.environ.get("HPU_ACTOR"), help="who to name in the log (default: HPU_ACTOR, else nobody)")
    common.add_argument("--traces", metavar="FILE", default=os.environ.get("HPU_TRACES"), help="record what is done with findings and repairs here, with copies of the plan "
                        "(default: HPU_TRACES, else nothing is recorded)")
    common.add_argument("--json", action="store_true", help="print JSON")
    common.add_argument("--max-order", metavar="ORDER", help="most expensive reasoning allowed, L0 to L5 "
                        "(default L3; only L4 and L5 call a model)")
    p = argparse.ArgumentParser(prog="hpu", description="Heuristic Processing Unit for business plans")
    sub = p.add_subparsers(dest="cmd", required=True)
    add = lambda name, help: sub.add_parser(name, help=help, parents=[common])

    c = add("init", "create the database from a plan document")
    c.add_argument("--seed", default=str(SEED))
    c.add_argument("--quarantine", action="store_true", help="set bad elements aside instead of failing")
    c = add("ingest", "compile a prose document into a plan, and show what was discarded")
    c.add_argument("file")
    c.add_argument("--out", metavar="PLAN.json", help="write the compiled plan as JSON")
    c.add_argument("--save", action="store_true", help="create the plan database from it")
    c.add_argument("--accept-loss", action="store_true", help="save even if the retention check fails; status and summary keep warning about it")
    c.add_argument("--llm", action="store_true", help="extract with the configured LLM instead of patterns")
    c.add_argument("--decide", action="store_true", help="have the configured decision server double-check every discard")
    c.add_argument("--dismiss", metavar="N,N", default="", help="sentences under review that you have judged not to matter; recorded")
    c.add_argument("--all", action="store_true", help="list every discarded sentence")
    c = add("source", "the memo behind a saved plan: what was discarded, or the sentences behind one element")
    c.add_argument("id", nargs="?")
    c = add("dismiss", "settle memo sentences that were left open by 'ingest --accept-loss'")
    c.add_argument("sentences", metavar="N,N")
    c.add_argument("--note", default="", help="why; recorded")
    add("summary", "what is in the plan")
    add("status", "everything currently flagged")
    c = add("change", "edit one element, or describe the edit in words")
    target = c.add_mutually_exclusive_group(required=True)
    target.add_argument("--objective", metavar="ID")
    target.add_argument("--element", metavar="ID", help="any element, e.g. A7, C1, H1")
    target.add_argument("--nl", metavar="TEXT", help="natural language")
    c.add_argument("--set", action="append", metavar="FIELD=VALUE", help="values may be relative: 2x, +10%%")
    c.add_argument("--llm", action="store_true", help="compile --nl with the configured LLM")
    c = add("add-objective", "add an objective")
    c.add_argument("--statement", required=True)
    c.add_argument("--metric", required=True, help="metric id or name")
    c.add_argument("--target", required=True)
    c.add_argument("--deadline", required=True)
    c.add_argument("--strategy")
    c.add_argument("--priority", default="3")
    c.add_argument("--basis", choices=("absolute", "delta"))
    c = add("add-plan", "add a plan to an objective")
    c.add_argument("--objective", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--owner")
    c = add("add-action", "add an action to a plan")
    c.add_argument("--plan", required=True)
    c.add_argument("--description", required=True)
    c.add_argument("--start", required=True)
    c.add_argument("--due", required=True)
    c.add_argument("--owner")
    c.add_argument("--supports", action="append", metavar="OBJECTIVE=CONTRIBUTION")
    c.add_argument("--consumes", action="append", metavar="RESOURCE=AMOUNT")
    c.add_argument("--depends-on", action="append", metavar="ACTION")
    add("remove-action", "remove an action").add_argument("id")
    add("remove", "remove any element").add_argument("id")
    for name, help in (("link", "make action A depend on action B"), ("unlink", "remove that dependency")):
        c = add(name, help)
        c.add_argument("a")
        c.add_argument("b")
        if name == "link":
            c.add_argument("--kind", default="finish_to_start",
                           choices=("finish_to_start", "requires", "supports"))
            c.add_argument("--lag", default="0", help="days")
    add("set-date", "set the date used to decide what is overdue").add_argument("date")
    add("apply", "apply a typed change from a JSON file").add_argument("file")
    c = add("propose", "suggest repairs; nothing is applied without --apply-proposal")
    c.add_argument("--llm", action="store_true", help="use the configured LLM")
    c.add_argument("--apply-proposal", type=int, metavar="K", help="apply number K of the last list")
    c = add("repair", "clear hard problems with the least reasoning that is enough; nothing is applied")
    c.add_argument("--order", metavar="ORDER", help="run exactly this order, L1 to L5")
    c.add_argument("--decide", action="store_true", help="have the configured decision server judge what each plan claims")
    c.add_argument("--top", type=int, default=3, help="how many plans to show")
    c.add_argument("--depth", type=int, default=3)
    c.add_argument("--beam", type=int, default=8)
    c.add_argument("--max-states", type=int, default=400)
    c = add("ask", "query without editing")
    c.add_argument("about", choices=("state", "why", "risk"))
    c.add_argument("id", nargs="?")
    c = add("heuristics", "show, load, disable or reset the executable heuristics")
    c.add_argument("id", nargs="?")
    c.add_argument("--kind", choices=("evaluate", "derive", "repair"))
    c.add_argument("--load", metavar="FILE", help="lay heuristics from a JSON file over the current set")
    c.add_argument("--disable", metavar="ID")
    c.add_argument("--enable", metavar="ID")
    c.add_argument("--reset", action="store_true", help="back to the engine's own")
    c = add("label", "record that a finding is wrong or missing, or what really happened; needs --traces")
    c.add_argument("id")
    c.add_argument("level", choices=LEVELS)
    c.add_argument("verdict", choices=("wrong", "missed", "happened", "did-not-happen"))
    c.add_argument("--snapshot", metavar="HASH", help="an earlier copy of the plan, for what happened since")
    c = add("backtest", "try changed heuristics on the plans in --traces; changes nothing")
    c.add_argument("file", help="heuristics, as for 'heuristics --load'")
    c = add("calibrate", "work out better certainties, thresholds and repair costs from --traces; applies nothing")
    c.add_argument("--out", metavar="FILE", help="write them as heuristics, if they pass the backtest")
    c = add("metalearn", "new heuristics from --traces: a model proposes, or shared tests get a name; you decide")
    c.add_argument("do", choices=("propose", "compress", "review", "promote", "reject", "rollback", "install", "versions", "requests"))
    c.add_argument("which", nargs="?", help="a candidate, or for rollback a version number")
    c.add_argument("--registry", metavar="FILE", default=os.environ.get("HPU_REGISTRY", ".hpu/learned.db"))
    c.add_argument("--by", metavar="NAME", help="who decides; never taken from the environment")
    c.add_argument("--note", default="")
    c.add_argument("--most", type=int, default=5, help="how many kinds of mistake to ask the model about")
    add("rollback", "undo a change").add_argument("change_id")
    add("history", "list changes")
    add("rules", "show the default evaluate instructions")
    add("verify", "compare maintained findings with a full recompute")
    c = add("export", "write the plan as JSON, with the memo's sentences and discard log if it has them")
    c.add_argument("file")
    c.add_argument("--plan-only", action="store_true", help="leave out the memo's sentences and the discard log")
    return p


def _show_proposals(items) -> str:
    if not items:
        return "No proposals."
    lines = ["Proposals (none applied; use: hpu propose --apply-proposal K)"]
    for k, p in enumerate(items, 1):
        v = p.verdict
        lines.append(f"\n{k}. {p.title}  [{p.source}; {'accepted' if v['ok'] else 'would be rejected'}]")
        lines.append(f"   {p.rationale}")
        lines.append(f"   resolves: {', '.join(v['resolves']) or 'nothing yet'}")
        if p.assumes:
            lines.append(f"   assumes: {p.assumes}")
        if v["makes_stale"]:
            lines.append(f"   side effects: {', '.join(v['makes_stale'])}")
        lines += [f"   verifier: {r}" for r in v["reasons"]]
    return "\n".join(lines)


def _show_heuristics(rules, args, out) -> int:
    chosen = [r for r in rules.values() if (not args.kind or r.kind == args.kind) and args.id in (None, r.id)]
    if not chosen:
        raise StoreError(f"no heuristic {args.id or args.kind!r}")
    out([r.spec for r in chosen], "\n".join(render(r.spec) for r in chosen))
    return 0


def _summary(s: dict) -> str:
    lines = [*([f"Intent: {'; '.join(s['intent'])}"] if "intent" in s else []), f"As of {s['as_of']}",
             "Elements: " + ", ".join(f"{n} {t}" for t, n in s["counts"].items() if n) + f"; {s['edges']} edges"]
    lines += ["\nObjectives"] if "objectives" in s else []
    for o in s.get("objectives", []):
        sign = "+" if o["basis"] == "delta" else ""
        lines.append(f"  {o['id']:4} {'covered  ' if o['covered'] else 'UNCOVERED'} {o['deadline']}  "
                     f"{o['statement']} ({o['metric']} {sign}{o['target']:,})")
    lines.append("\nChunks")
    lines += [f"  {c:13} v{d['version']}  {d['hash']}  {d['nodes']} nodes" for c, d in s["chunks"].items()]
    return "\n".join(lines)


def _numbers(text: str) -> list[int]:
    return [int(n) for n in text.split(",") if n.strip()]


def _env_clients() -> dict[Order, LLMClient]:
    """The models named in the environment. Only the command line reads it; a server passes its clients in."""
    prefixes = {Order.L4_MODEL: "HPU_SMALL_LLM", Order.L5_LLM: "HPU_LLM"}
    return {order: LLMClient.from_env(p) for order, p in prefixes.items() if os.environ.get(f"{p}_MODEL")}


def _warn(hpu: HPU) -> None:
    """On stderr, so that --json output stays clean."""
    if n := hpu.unresolved:
        print(f"WARNING: this plan was saved with --accept-loss; memo sentences {', '.join(map(str, n))} were never resolved "
              "(see 'hpu source')", file=sys.stderr)


def run(args: argparse.Namespace) -> int:
    def out(data, text: str) -> None:
        print(json.dumps(data, indent=2, ensure_ascii=False) if args.json else text)

    if args.cmd == "rules":
        rules = [r for r in RULES.values() if r.kind == "evaluate"]
        out([r.spec for r in rules], "\n".join(r.text for r in rules))
        return 0
    if args.cmd == "init":
        hpu = HPU.load(args.seed, quarantine=args.quarantine)
        hpu.save(args.db)
        s = hpu.summary()
        out({**s, "quarantined": hpu.store.quarantine}, f"Created {args.db}\n\n{_summary(s)}" + "".join(
            f"\nquarantined: {q['reason']}" for q in hpu.store.quarantine))
        return 0
    if args.cmd == "ingest":
        result = ingest(Path(args.file), LLMClient.from_env() if args.llm else None,
                        decider=DecisionClient.from_env() if args.decide else None)
        if args.dismiss:
            result = result.dismiss(_numbers(args.dismiss), args.actor)
        if args.save:
            if not (result.report.retained or args.accept_loss):
                raise StoreError("not saved: content would be lost. Put it in the memo in other words, use --llm, or --dismiss N,N\n" + result.report.to_text(0))
            hpu = result.hpu(actor=args.actor)
            hpu.save(args.db)
            _warn(hpu)
        if args.out:
            dump(result, args.out)
        out({**result.report.to_dict(), "document": result.document}, result.report.to_text(10**6 if args.all else 3)
            + (f"\nCreated {args.db}" if args.save else ""))
        return 0
    if args.cmd == "heuristics" and not Path(args.db).exists() and not (args.load or args.disable or args.enable or args.reset):
        return _show_heuristics(RULES, args, out)
    if (args.cmd in ("label", "backtest", "calibrate") or args.cmd == "metalearn" and args.do in ("propose", "compress", "promote")) and not args.traces:
        raise StoreError("give the file with --traces, or set HPU_TRACES")
    if args.cmd in ("backtest", "calibrate"):
        return _learn(args, out)
    if args.cmd == "metalearn":
        return _metalearn(args, out)
    if not Path(args.db).exists():
        raise StoreError(f"no plan at {args.db}; run 'hpu init' first")
    hpu = HPU.load(args.db, actor=args.actor, trace_store=_traces(args))
    if args.cmd in ("status", "summary", "export"):
        _warn(hpu)
    if args.max_order:
        hpu.max_order = Order.parse(args.max_order)
    if max(hpu.max_order, Order.parse(getattr(args, "order", None) or hpu.max_order)) > Order.L3_SEARCH:
        hpu.clients = _env_clients()

    if args.cmd == "summary":
        out(s := hpu.summary(), _summary(s))
    elif args.cmd == "history":
        rows = [{k: e[k] for k in ("id", "timestamp", "kind", "summary", "chunks", "reverts")} | {"actor": e.get("actor")}
                for e in hpu.history()]
        out(rows, "\n".join(f"{r['id']}  {r['timestamp']}  {r['kind']:8}  {r['summary']}  "
                            f"[{', '.join(r['chunks'])}]" + (f"  by {r['actor']}" if r["actor"] else "") for r in rows) or "No changes yet.")
    elif args.cmd == "verify":
        same = hpu.verify()
        out({"equal": same}, "Findings match a full recompute." if same else "MISMATCH with full recompute.")
        return 0 if same else 1
    elif args.cmd == "export":
        hpu.save(Path(args.file).with_suffix(".json"), source=not args.plan_only)
        out({"file": args.file}, f"Wrote {Path(args.file).with_suffix('.json')}")
    elif args.cmd == "repair":
        report = hpu.repair(decider=DecisionClient.from_env() if args.decide else None, order=args.order, top=args.top, depth=args.depth, beam=args.beam, max_states=args.max_states)
        hpu.save()
        out(report.to_dict(), report.to_text() + ("\n\nNone applied; use: hpu propose --apply-proposal K" if report.plans else ""))
    elif args.cmd == "label":
        if args.verdict in ("wrong", "missed"):
            hpu.feedback(args.id, args.level, args.verdict)
        else:
            hpu.outcome(args.id, args.level, args.verdict == "happened", args.snapshot)
        out({"recorded": True}, f"Recorded: {args.id} {args.level} {args.verdict}")
    elif args.cmd == "dismiss":
        entry = hpu.dismiss(_numbers(args.sentences), args.note)
        hpu.save()
        out(entry, f"{entry['id']}: {entry['summary']}" + (f"\nstill open: {', '.join(map(str, hpu.unresolved))}" if hpu.unresolved else "\nnothing is left open"))
    elif args.cmd == "source":
        rec = hpu.ingestion
        if not rec:
            raise StoreError("this plan was not saved from a memo by 'hpu ingest --save'")
        if args.id:
            hpu.store.node(args.id)
            found = [[n, rec["source"][str(n)]] for n in rec["provenance"].get(args.id, [])]
            out(found, "\n".join(f"[{n}] {t}" for n, t in found) or f"{args.id} did not come from the memo")
        else:
            rows = rec["review"] + rec["discards"]
            out(rec, "\n".join(f"[{d['sentence']}] {d['category']}: {d['reason']}\n     {d['text']}" for d in rows) or "nothing was discarded")
    elif args.cmd == "ask":
        r = hpu.ask(args.about, args.id)
        out(r, json.dumps(r["answer"], indent=2, ensure_ascii=False) + "\n" + telemetry_text(r["telemetry"]))
    elif args.cmd == "heuristics":
        if not (args.load or args.disable or args.enable or args.reset):
            return _show_heuristics(hpu.engine.rules, args, out)
        report = hpu.reset_heuristics() if args.reset else hpu.load_heuristics(
            args.load or {"id": args.disable or args.enable, "enabled": bool(args.enable)})
        hpu.save()
        out(report.to_dict(), report.to_text())
    elif args.cmd == "propose" and args.apply_proposal is None:
        items = hpu.propose(LLMProposer(LLMClient.from_env()) if args.llm else None)
        hpu.save()
        out([p.__dict__ for p in items], _show_proposals(items))
    else:
        report = _edit(hpu, args)
        if args.cmd != "status":
            hpu.save()
        out(report.to_dict(), report.to_text())
    return 0


def _traces(args: argparse.Namespace):
    if not args.traces:
        return None
    from .metalearn.traces import TraceStore
    return TraceStore.open(args.traces)


def _learn(args: argparse.Namespace, out) -> int:
    """Against the heuristics of the plan in --db if there is one, else the engine's own."""
    from .metalearn.backtest import ShadowBacktester
    if not Path(args.traces).exists():
        raise StoreError(f"{args.traces} does not exist")
    base = HPU.load(args.db).stack if Path(args.db).exists() else None
    if args.cmd == "calibrate":
        from .metalearn.calibrate import Tier1Calibrator
        found = Tier1Calibrator(_traces(args), base).calibrate()
        good = found.changes and found.report.passed
        if args.out and good:
            Path(args.out).write_text(found.to_json())
        out(found.to_dict(), found.to_text() + (f"\n\nWrote {args.out}; use: hpu heuristics --load {args.out}" if args.out and good else ""))
        return 0 if good or not found.changes else 1
    report = ShadowBacktester(_traces(args), base).run(args.file)
    out(report.to_dict(), report.to_text())
    return 0 if report.passed else 1


def _metalearn(args: argparse.Namespace, out) -> int:
    from .metalearn.backtest import ShadowBacktester
    from .metalearn.promote import Layer2Registry, NotPromoted, PrimitiveRequestStore, install, promote_candidate, rollback_layer2
    registry, wanted = Layer2Registry(args.registry), PrimitiveRequestStore(args.registry)
    if args.do in ("promote", "reject", "rollback") and not (args.which and args.by):
        raise StoreError(f"{args.do} needs {'a version number' if args.do == 'rollback' else 'a candidate'} and --by NAME")
    hpu = HPU.load(args.db, actor=args.by or args.actor) if Path(args.db).exists() else None

    def base():
        """What is in force: the plan's set, or without a plan the engine's own with the active version."""
        from .packs.registry import default_context
        v = registry.active()
        return hpu.stack if hpu else default_context().stack.learn(v.learned, v.utility) if v else None
    if args.do == "propose":
        from .metalearn.propose import Tier2Proposer
        clients = _env_clients()
        if not clients:
            raise StoreError("set HPU_LLM_MODEL to the model to ask")
        tries = Tier2Proposer(clients[max(clients)], _traces(args), base()).propose(args.most)
        lines, rows = [], []
        for t in tries:
            if t.candidate:
                registry.submit(t.candidate)
            if t.request:
                wanted.add(t.request)
            said = f"candidate {t.candidate.id}, {t.candidate.record['id']}" if t.candidate else f"asks for a function {t.request.signature}: {t.request.why}" if t.request else t.reason
            lines.append(f"{t.cluster.title}\n  {said}")
            rows.append({"cluster": t.cluster.title, "candidate": t.candidate.id if t.candidate else None, "request": t.request.name if t.request else None, "reason": t.reason, "rejected": t.rejected})
        out(rows, "\n".join(lines) + "\n\nNothing has changed. Read each one with: hpu metalearn review ID" if tries else "Nothing goes wrong often enough to ask about.")
    elif args.do == "compress":
        from .metalearn.compress import Tier3Compressor
        found, report = Tier3Compressor(_traces(args), base()).compress()
        if found:
            registry.submit(found)
        out({"candidate": found.id if found else None, **report.to_dict()},
            report.to_text() + (f"\n\nNothing has changed. Read it with: hpu metalearn review {found.id}" if found else ""))
        return 0 if found or not report.motifs else 1
    elif args.do == "review":
        rows = [registry.candidate(args.which)] if args.which else registry.candidates("waiting")
        out(rows, "\n\n".join(f"{c['id']}  {c['status']}  for {c['cluster']}\n{c['card']}\n\n{json.dumps(c['record'], indent=1, ensure_ascii=False)}" if args.which else f"{c['id']}  {c['record']['id']}  for {c['cluster']}" for c in rows) or "Nothing is waiting.")
    elif args.do == "reject":
        registry.reject(args.which, args.by, args.note)
        out({"rejected": args.which}, f"Rejected {args.which}")
    elif args.do == "install":
        if not hpu:
            raise StoreError(f"there is no plan in {args.db}")
        report = install(hpu, registry)
        if report:
            hpu.save()
        out({"installed": bool(report), "pack_hash": hpu.pack_hash}, report.to_text() if report else "The plan uses the active version already.")
    elif args.do == "versions":
        now, rows = registry.active(), registry.versions()
        out({"active": now.number if now else None, "versions": [v.__dict__ for v in rows], "history": registry.history()},
            "\n".join(f"{'*' if v.number == now.number else ' '} {v.number}  {v.pack_hash[:12]}  {len(v.learned)} learned  by {v.by}  {v.at}  {v.note}" for v in rows) or "No versions yet.")
    elif args.do == "requests":
        rows = wanted.requests()
        out([r.__dict__ for r in rows], "\n".join(f"{r.signature}\n  {r.why}\n  for {r.cluster}" for r in rows) or "No functions were asked for.")
    else:
        try:
            v = promote_candidate(registry, args.which, ShadowBacktester(_traces(args), base()), args.by, args.note) if args.do == "promote" else \
                rollback_layer2(registry, int(args.which), args.by, args.note)
        except NotPromoted as err:
            raise StoreError(f"{err}{chr(10) + err.report.to_text() if err.report else ''}") from None
        report = install(hpu, registry) if hpu else None
        if report:
            hpu.save()
        out({"active": v.number, "pack_hash": v.pack_hash}, f"Version {v.number} is active." + (f"\n\n{report.to_text()}" if report else ""))
    return 0


def _edit(hpu: HPU, a: argparse.Namespace):
    if a.cmd == "status":
        return hpu.status()
    if a.cmd == "change":
        if a.nl:
            if a.set:
                raise CompileError("use either --nl or --set, not both")
            return hpu.tell(a.nl, LLMCompiler(LLMClient.from_env()) if a.llm else None)
        fields = _pairs(a.set)
        return hpu.edit_objective(a.objective, **fields) if a.objective else hpu.edit(a.element, **fields)
    if a.cmd == "add-objective":
        return hpu.add_objective(a.statement, a.metric, a.target, a.deadline, strategy=a.strategy,
                                 priority=a.priority, basis=a.basis)
    if a.cmd == "add-plan":
        return hpu.add_plan(a.objective, a.name, a.owner)
    if a.cmd == "add-action":
        return hpu.add_action(a.description, a.plan, a.start, a.due, owner=a.owner,
                              supports=_pairs(a.supports, "OBJECTIVE=CONTRIBUTION") or None,
                              consumes=_pairs(a.consumes, "RESOURCE=AMOUNT"), depends_on=a.depends_on)
    if a.cmd == "remove-action":
        return hpu.remove_action(a.id)
    if a.cmd == "remove":
        return hpu.remove(a.id)
    if a.cmd == "link":
        return hpu.link_dependency(a.a, a.b, a.kind, a.lag)
    if a.cmd == "unlink":
        return hpu.unlink_dependency(a.a, a.b)
    if a.cmd == "set-date":
        return hpu.set_date(a.date)
    if a.cmd == "apply":
        return hpu.apply(compile_json(Path(a.file).read_text()))
    if a.cmd == "rollback":
        return hpu.rollback(a.change_id)
    return hpu.apply_proposal(a.apply_proposal)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, LLMError, OSError) as err:  # every rejection in this package is a ValueError
        print(json.dumps({"error": str(err)}) if args.json else f"Rejected: {err}", file=sys.stderr)
        return 2
