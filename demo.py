"""End to end: compress a memo, edit the plan, trade off repairs, hot-load a heuristic, measure locality."""
from __future__ import annotations

import json
import statistics
import tempfile
from pathlib import Path

from hpu import HPU, ingest
from hpu.impact import telemetry_text
from hpu.scale import dense, replicate

DATA = Path(__file__).parent / "data"
# A person's judgement on the sample memo, by what the sentence says: a number would silently point elsewhere if the memo changed.
JUDGED = {"I sat in on a call in October": "an anecdote", "Aisha thinks signups might even reach": "a guess"}


def banner(text: str) -> None:
    print(f"\n{'=' * 100}\n{text}\n{'=' * 100}")


EDITS = {
    "objective target and date": lambda h, o: h.edit_objective(f"O3{o}", target_value="2x", deadline="2027-06-30"),
    "one action slips 7 weeks": lambda h, o: h.edit(f"A1{o}", due_date="2027-04-30"),
    "a team loses 20%": lambda h, o: h.set_resource(f"R2{o}", capacity="0.8x"),
}


def measure(doc: dict, suffix: str, repeats: int) -> list[tuple]:
    """Each edit in both modes on the same plan. Medians over edit and rollback pairs."""
    plans = {mode: HPU.from_document(doc, mode=mode) for mode in ("incremental", "full")}
    rows = []
    for name, edit in EDITS.items():
        seen, times = {}, {}
        for mode, hpu in plans.items():
            runs = []
            for _ in range(repeats if mode == "incremental" else max(1, repeats // 3)):
                report = edit(hpu, suffix)
                runs.append(report.locality["elapsed_ms"])
                hpu.rollback(report.change_id)
            seen[mode], times[mode] = (report.findings, report.risks), statistics.median(runs)
            if mode == "incremental":
                where = report.locality
        assert seen["incremental"] == seen["full"], "incremental and full results differ"
        rows.append((name, where, times))
    return rows


def main() -> None:
    banner("1. Compression: a 1,600-word memo becomes a typed plan, and a log of what was thrown away")
    first = ingest(DATA / "strategy_memo.md")
    print("Figures the extractor could not place, for a person to judge:")
    dismiss = []
    for d in first.report.review:
        why = next((why for start, why in JUDGED.items() if d.text.startswith(start)), None)
        print(f"  [{d.sentence}] {d.text}\n       {why or 'NOT JUDGED'}")
        dismiss += [d.sentence] if why else []
    print("Judged sentences are dismissed, and the log says so. Anything else stops the demo.\n")
    result = ingest(DATA / "strategy_memo.md", dismiss=dismiss)
    print(result.report.to_text(examples=2))
    assert result.report.retained and result.report.ratio > 1
    hpu = result.hpu()
    assert not hpu.status().findings, "the compiled plan should start healthy"

    banner("2. An edit: enterprise ARR to $4.4M, a month sooner")
    report = hpu.edit_objective("O2", target_value="4.4M", deadline="2027-08-31")
    print(report.to_text())
    assert report.telemetry["order_used"] == "L2_GRADED"

    banner("3. Repair: no single step is enough, so the router escalates to search")
    before = hpu.store.to_document(), dict(hpu.store.hashes)
    fix = hpu.repair()
    print(fix.to_text())
    assert before == (hpu.store.to_document(), hpu.store.hashes), "search must not change the plan"
    assert fix.telemetry["order_used"] == "L3_SEARCH" and fix.resolved
    assert not fix.plans[0].concedes and fix.plans[0].utility > (fix.best_goal_loosening or 0)

    banner("4. Hot-load heuristics: data/house_rules.json adds one rule and switches one repair off")
    print((DATA / "house_rules.json").read_text())
    house = hpu.load_heuristics(DATA / "house_rules.json")
    print("New findings:", *(f"{f['subject']}: {f['message']} [{f['rule']}]" for f in house.warnings), sep="\n  ")
    again = hpu.repair()
    print(f"\nRepairing the same problem without R-COMPRESS: {again.telemetry['order_used']}, "
          f"{'not solved' if not again.resolved else 'solved, but only by giving up part of the goal' if again.plans[0].concedes else 'solved'}")
    for p in again.plans[:1]:
        print(f"  best plan (utility {p.utility:.1f}): {p.title}")
    if again.telemetry["unresolved"]:
        print(f"  {again.telemetry['unresolved']}")
    assert house.warnings and all("R-COMPRESS" not in p.heuristics for p in again.plans)
    hpu.reset_heuristics()

    banner("5. Apply the best plan, then roll everything back")
    hpu.repair()
    done = hpu.apply_proposal(1)
    print(f"{done.change_id}: {done.summary}\n  resolved: {', '.join(done.resolved)}\n  hard problems left: "
          f"{len(done.uncovered + done.invalid + done.conflicts)}")
    print(telemetry_text(done.telemetry))
    hpu.rollback(done.change_id)
    hpu.rollback(report.change_id)
    assert not hpu.status().findings and hpu.store.to_document() == result.hpu().store.to_document()
    with tempfile.TemporaryDirectory() as tmp:
        hpu.save(Path(tmp) / "plan.db")
        assert HPU.load(Path(tmp) / "plan.db").store.hashes == hpu.store.hashes
    print("Back to the compiled memo. Audit trail:", ", ".join(f"{e['id']} {e['kind']}" for e in hpu.history()))

    banner("6. Locality, on independent copies and on a densely connected plan (identical results in both modes)")
    seed = json.loads((DATA / "seed_plan.json").read_text())
    print(f"{'plan':32}{'edit':28}{'nodes evaluated':>17}{'chunks':>12}{'incremental':>13}{'full':>10}")
    for label, doc, suffix, repeats in (("seed", seed, "", 15), ("independent copies", replicate(seed, 20), ".0", 6),
                                        ("shared resources, chained work", dense(seed, 20), ".0", 6)):
        for name, loc, ms in measure(doc, suffix, repeats):
            print(f"{label:32}{name:28}{loc['nodes_evaluated']:>8} of {loc['nodes_total']:<5}{loc['chunks_rewritten']:>5} of {loc['chunks_total']:<4}"
                  f"{ms['incremental']:>10.1f} ms{ms['full']:>7.0f} ms")


if __name__ == "__main__":
    main()
