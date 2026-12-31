# Heuristic Processing Unit (HPU)

A prototype of **compressed (compiled) structured reasoning** over a business plan.

- **Knowledge is data**: a typed, versioned graph.
- **Heuristics are instructions**: records in a JSON file, run by one interpreter.
- **A domain is a pack**: business plans are the built-in one, and others can be added.
- **Reasoning is applying heuristics to knowledge**, with the least reasoning that settles the question.
- **Compression is lossy by design**: a memo becomes a graph plus a log of what was thrown away and why.

The core needs no LLM and no network. `DESIGN.md` has the formulas and policies.

```
 memo ──► [ingest] ──graph + discard log──►  [HPU core: deterministic]  ◄── heuristics.json
                                              store.py   chunked graph, delta log      (instructions)
 edit ──► [compiler] ──typed Change──►        interpreter.py
                                              impact.py  findings + graded facts
                                                   │ ImpactReport + telemetry
                                              [router]  L0 lookup → L1 rules → L2 graded → L3 search → L4/L5 model
                                                   │ ranked repairs, each checked by the core, never auto-applied
```

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/python demo.py
.venv/bin/python -m pytest
```

```bash
.venv/bin/hpu ingest data/strategy_memo.md --dismiss 29,87 --save   # compile prose into the plan database
.venv/bin/hpu source O2                                    # the sentences behind an element; without an id, what was discarded
.venv/bin/hpu change --objective O2 --set target_value=4.4M --set deadline=2027-08-31
.venv/bin/hpu ask risk                                     # graded: which objectives, how strongly, why
.venv/bin/hpu repair                                       # lowest sufficient order; ranked plans
.venv/bin/hpu propose --apply-proposal 1
.venv/bin/hpu heuristics --load data/house_rules.json      # change behaviour without touching Python
.venv/bin/hpu rollback CH0001
```

`hpu init` starts from the hand-written `data/seed_plan.json` instead. Other commands: `summary`, `status`,
`add-objective`, `add-plan`, `add-action`, `remove`, `remove-action`, `link`, `unlink`, `set-date`, `apply`, `propose`, `history`,
`rules`, `verify`, `export`, `dismiss`. All take `--json`, `--db` and `--max-order`. State is in `.hpu/plan.db`.

```python
from hpu import HPU, ingest
hpu = ingest("data/strategy_memo.md", dismiss=[29, 87]).hpu()
report = hpu.edit_objective("O2", target_value="4.4M", deadline="2027-08-31")
print(report.to_text(), hpu.repair().to_text())
hpu.apply_proposal(1)
```

## 1. Lossy compression

`ingest` reads sentences, compiles the binding ones, and files every other one as `negative_value` (obsolete, or
contradicts a commitment), `zero_value` (filler or a restatement) or `low_value` (colour), with a reason.

| The sample memo, 1,573 words | Memo | Graph | Ratio |
|---|---|---|---|
| As JSON | 70,224 bits | 51,240 bits | 1.37x |
| As rows (schema shared) | 70,224 bits | 36,368 bits | 1.93x |
| JSON, both gzipped | 29,664 bits | 14,336 bits | 2.07x |

36 nodes and 61 edges; 48 of 109 sentences compiled. The ratio is modest because the memo is dense with real
commitments. The larger effect is on later work: an edit reads a few nodes, not the memo.

**Nothing with a figure in it is dropped silently.** A sentence that was not compiled goes to review if it sounds binding, or if it holds
any amount, date, month or count. The exceptions are sentences that call themselves obsolete, restate a target, or are hearsay about
one; each is logged with that reason. While anything is under review, the retention check fails and `--save` refuses. You can reword the
memo, use `--llm`, or judge a sentence yourself with `--dismiss N,N`, which is recorded. `--accept-loss` saves anyway; `status`, `summary` and `export`
then warn about the unresolved sentences every time, until you settle them with `hpu dismiss N,N --note "why"`.

The sample memo has two such sentences: an anecdote from October, and a guess about "five or six thousand" signups. The database keeps the
discard log and the sentences behind every element; `hpu source` shows them. `hpu export` and `ingest --out` include that record, which holds
the memo's full text. Use `hpu export --plan-only` for a file to share without it.

**A commitment with no figure can still be missed.** Plain wordings go to review: "We are closing the Berlin office", "Headcount is frozen",
"needs legal sign-off", "one more seller". Unusual ones do not: of 14 commitments written after that rule was fixed, it caught 1, missing for example
"The free tier goes away". So the report counts the discards that nobody double-checked, even when the retention check passes. Read them
with `--all`, or use `--decide`.

**`--decide` closes most of that gap.** It caught 13 of those 14 and flagged none of 13 harmless sentences. It asks the Decision Engine about every discard, except restated targets and superseded sentences,
and sends likely commitments to review. It can only add to the review list, never clear a sentence. The scores are saved with the plan. The
cut-off is 0.35, below one half on purpose: a needless review costs a glance. If the server is unreachable, the command fails instead of
skipping the check. It sends those sentences to the server in `HPU_DECISION_BASE_URL`; see [docs/live-tests.md](docs/live-tests.md).

**A chat model can do the same check**, from Python: `ingest_text(memo, client=client, decider=ChatDecider(client))`. It gives a verdict and a short
reason instead of a probability. Sentences it does not answer for still count as not double-checked. With Qwen4-35B it caught 45 of 45
commitments and wrongly flagged 2 to 4 of 55 other sentences, on a set written by an author who had not seen the instructions. The sentences are
invented and only that model was tried. `hpu.reopen([12], "why")` sends a discarded sentence back to review.
`hpu.draft(12, client)` asks a model for the change that would add such a sentence to the plan, with whatever the sentence does not say marked as a guess.
Nothing is applied until you pass the change to `hpu.adopt(12, draft.change)`; rolling that back opens the sentence again.

A model reads the same memo a little differently each time. Fixed rules in `hpu/steady.py` make the calls it wavers on: when work starts, what waits for what
when one project depends on another, and which spending the memo really states. A goal link the memo does not state is kept apart, for a person to confirm. A plan also keeps the model's
reading: pass it as `before` to `ingest_text` with a new version of the memo, and the model is asked only about the sentences that changed (`hpu/revise.py`).
They also keep what a model tends to drop: a risk the memo names is kept as an assumption of the plans it bears on, and work that repeats becomes an action due the next time it comes round.

Memos seldom say which work serves which goal. `hpu.loose_work()` lists the actions that serve none, with the goal the plan itself points to where there is
one, `hpu.suggest_links(client)` asks a model about them, and `hpu.connect({"A3": "O1"})` makes the links a person agrees with. A link never carries a figure
for how much the work adds, so it cannot make a measured goal look covered. `hpu.connect({}, ["A9"])` records that work such as reporting needs no goal.

An action with `candidate: true` is work that nobody has decided to do yet. No budget, team, rule or goal counts it, and it may lack dates. Set `candidate` to
false to take it into the plan, which needs its dates. Planned work that waits for a candidate is reported.

`hpu.estimate("O1", {"A3": 1_500_000})` records what a person thinks an action adds, and `hpu.coverage("O1")` compares the total with what the goal still
needs. Estimates stay marked: `firm` is the total without them.

The default extractor is a pattern parser for this kind of English, not general language understanding. It expects:
`committed to growing X from A to B by DATE`; `we have N <team>`; `the <x> budget is $N`; `<x> spend must not exceed $N`;
`Project <Name>` with `from DATE to DATE`, people, spend, `add N to X`, `depends on`, `must not start until`; and
`assumes that`. Plans and links to strategies are inferred, and the report lists them. `--llm` swaps in a model; its
output goes through the same validation and retention check, and it cannot discard a figure on its own say-so.

## 2. Heuristics are instructions

`hpu/packs/strategy_plans/heuristics.json` holds 55 records: 21 `evaluate` (findings), 15 `derive` (graded facts), 19 `repair` (typed edits).
`hpu heuristics [ID]` prints what actually executes:

```
A-OVERDUE  evaluate Action  salience 45  certainty 0.9  layer 1
    if today := meta('as_of')
    and today and get(self, 'status') != 'done' and get(self, 'due_date') < today
    then stale: slipped: due {get(self, 'due_date')}, still {get(self, 'status')} on {today}
```

- Load a file of new records or patches, such as `{"id": "R-COMPRESS", "enabled": false}`. They are saved with the plan and
  logged; `--disable`, `--enable` and `--reset` do the obvious things.
- `salience` settles conflicts: which cause explains a node, which producer of a fact wins, the order of repairs.
- Python keeps the interpreter and about 45 named primitives (`overflow`, `peak`, `unmet`, `ramp`, ...). A heuristic that
  needs a new primitive does need Python.
- Expressions are parsed to a whitelist, never passed to `eval`. Mistakes are refused and the old set stays.

**Heuristics come in three layers.** Layer 0, the core, is what must always hold: hard limits, contradicting limits and over-allocated resources.
Nothing can change, disable or supersede it. Layer 1 is how business plans are judged. Layer 2 is whatever a workspace loads on top. These layers have nothing
to do with the reasoning orders L0 to L5 below.

**A layer 2 heuristic can be an exception to one in layer 1.** It names what it `supersedes`, and in `requires_facts` the deeper facts that justify it, which
must come from layers 0 and 1. While they hold, the finding is hidden (`"suppress": true`) or replaced, and it comes back by itself when they stop holding. Hidden findings
are listed in the report with the reason. `covers` says which finding is meant when there can be several on one element.

**Every set has a `pack_hash`**, a SHA-256 over what the heuristics do. It is on each log entry and in exports, and a database keeps the heuristics behind it.
`HPU.load(db, strict_replay=True)` judges the plan by exactly the set it was saved with; `hpu.upgrade_rules()` moves it to the engine's own. A normal load always uses the engine's own.

**What the engine reasons about is a domain pack**: node and link types, rules, and the primitives those rules may call. `strategy-plans` is built in and the default.
Another pack is a normal Python package that announces itself, and is asked for by name:

```toml
[project.entry-points."hpu.domain_packs"]
my-domain = "my_package.pack:PACK"
```
```python
hpu = HPU.from_document(doc, packs=["my-domain"])   # or packs=[PACK], for one that is not installed
```

- `ml-audit` is a second pack that ships with the engine: datasets, models, the evaluations that speak for them, and releases. It shares nothing with business plans but the engine. It is an example
  to build on, with thresholds that are starting points, and not legal or compliance advice.
- `tests/toy_pack.py` is a complete pack in 50 lines. `hpu/packs/protocol.py` says what each part is for.
- A saved plan remembers its packs, and is refused when they are not installed. Plans with different packs can be open side by side.
- Several packs can share a plan. Two that use the same name for a type, link or primitive are refused, as is one that redefines a core primitive.
- Everything typed works in any domain: edits, findings, repairs, search, undo, saving. Reading memos, plain-English edits and asking models work on business plans only.
- A pack is code. Install only those you trust: the engine checks what a pack declares, not what its functions do.

## 3. Graded reasoning

Each finding has a `confidence` (how sure), a `degree` (how bad) and an `order`. Soft limits strain gradually from 5% below the
limit. Doubt about an action combines supporting and weakening evidence with MYCIN certainty factors and flows down
dependencies. Objectives get an expected coverage, a risk, and an exposure that ranks them. Every score lists its evidence.
The certainties are my starting judgements, not calibrated against outcomes: use them to rank, not as probabilities.

## 4. Trade-off search

A beam search over one to three moves, scored by an explicit utility whose weights are in `heuristics.json`. For the edit
above (more revenue, a month sooner), with O2's target kept in the first and given up in the second:

| Plan | Utility |
|---|---|
| Finish Lighthouse a month sooner with 4 sellers, and add $49K to the Launchpad budget | 89.6 |
| Best single step that gives up part of the goal | 71.6 |
| Do nothing | 63.6 |

- The weights encode a preference: changing a goal is expensive. Set them differently and the ranking changes.
- Moves that need something the graph does not record say so, for example that extra spend returns 60% of its average so far.
  The 60% is an assumption in the data file.
- A plan that clears every problem but scores below doing nothing is shown and marked as not acceptable.

## 5. Reasoning orders

| Order | Nominal scale | Used for |
|---|---|---|
| `L0_BOOLEAN` | 10^0 | lookups; edits that break nothing |
| `L1_RULES` | 10^5 | consequences by chaining; the one obvious repair |
| `L2_GRADED` | 10^5 to 10^7 | matters of degree; choosing among several single-step repairs |
| `L3_SEARCH` | 10^9 to 10^12 | multi-step trade-offs |
| `L4_MODEL` | 10^12 to 10^13 | a small model, via `HPU_SMALL_LLM_MODEL` and `HPU_SMALL_LLM_BASE_URL` |
| `L5_LLM` | 10^14 to 10^17 | a large model, via `HPU_LLM_MODEL`, `HPU_LLM_BASE_URL`, `HPU_LLM_API_KEY` |

Every report carries the order used, why it escalated, and measured counts: nodes evaluated, fact reads, active subgraph in
bits, chunks rewritten, time. The scales are the nominal ones from the brief, not measurements; the prototype's own searches
explore about a hundred states, far below 10^9. For edits, L0 to L2 share one engine pass, so the order says what was
needed to settle the edit. For repairs the tiers run one after another.

The default ceiling is L3. Models are called only with `--max-order L4` or `L5`, or an explicit `--llm`, and that sends plan
content to the configured endpoint.

A model's repair must clear every problem by itself. It may not say what work adds when the plan has no figure for it, change a
metric, or invent a resource. It may raise a figure the plan has only in proportion to a resource the action already uses and gets more of. Such a
raise is marked as an estimate; like an earlier finish, it is shown as an assumption and costs utility.

The default tests use scripted replies. The [live tests](docs/live-tests.md) have been run against Qwen4-35B-A3B (FP8) and the Decision
Engine (pplx-decider v1.3) on RunPod; results are in that guide. The Decision Engine checks
ingestion (`hpu ingest --decide`) and repair plans (`hpu repair --decide`).

**`hpu repair --decide` asks whether a plan's claims are believable.** The verifier checks that a plan is consistent; it cannot tell whether two
people can do four people's work. Each claim that an action finishes sooner or adds more is written out with its people, budget and dates, and
the Decision Engine scores it. At 0.75 or more likely unrealistic, the plan is marked `DOUBTED`, ranked below the others and never counted as a
solution. If every plan is doubted, the router moves to the next order, and an L4 or L5 model is told which claim was not believed. It can only
object: a plan the verifier refused stays refused. If the server cannot answer about a claim, the command fails. The claims, including action descriptions
and budgets, go to the server in `HPU_DECISION_BASE_URL`.

## Locality

Every evaluation records the facts it read, and that record is the reverse dependency index. Measured by `demo.py`
(medians on one machine). "Dense" plans share teams, budgets and limits across 20 divisions whose work is chained.

| Plan | Edit | Nodes evaluated | Chunks | Incremental | Full |
|---|---|---|---|---|---|
| Seed | Objective target and date | 7 of 69 | 1 of 9 | 3.1 ms | 12 ms |
| Seed | One action slips 7 weeks | 21 of 69 | 5 of 9 | 7.5 ms | 13 ms |
| Seed | A team loses 20% | 11 of 69 | 2 of 9 | 3.6 ms | 12 ms |
| Independent copies | Objective target and date | 7 of 1361 | 1 of 142 | 3.9 ms | 277 ms |
| Independent copies | One action slips 7 weeks | 21 of 1361 | 5 of 142 | 10.1 ms | 293 ms |
| Independent copies | A team loses 20% | 11 of 1361 | 2 of 142 | 5.7 ms | 309 ms |
| Dense | Objective target and date | 10 of 1190 | 2 of 142 | 6.2 ms | 308 ms |
| Dense | One action slips 7 weeks | 157 of 1190 | 12 of 142 | 94.7 ms | 338 ms |
| Dense | A team loses 20% | 201 of 1190 | 31 of 142 | 101.3 ms | 333 ms |

On a dense plan an edit to shared work reaches much further, as it should. Rules as data cost speed: the seed objective
edit took 1.1 ms with hardcoded Python rules.

## Learning from use

**Nothing is recorded unless you ask for it.** Give the engine a trace store, or set `--traces FILE` (or `HPU_TRACES`) on the command line, and it notes what people do: memo
sentences dismissed or added, repairs asked for and applied, changes rolled back, and findings marked wrong or missing. Each note comes with a copy of the plan at that moment. It does
not say who acted and leaves out their comments, but the copy holds whatever is in the plan, names included. Delete the file to delete it all.

```python
from hpu.metalearn.traces import TraceStore
hpu = HPU.load(db, trace_store=TraceStore.open("traces.db"))     # or traces.jsonl, one record a line
hpu.feedback("A13", "stale", "wrong")                            # a person's word: wrong, or missed
hpu.outcome("A13", "stale", real=False, snapshot=earlier)        # what really happened, which outranks it
```

**`hpu backtest rules.json --traces traces.db` tries changed heuristics on those plans.** It changes nothing, and prints a card in plain English. A change has to pass four gates:

| Gate | The change... |
|---|---|
| a | is valid, leaves the core alone, and runs on every plan without an error |
| b | gives the same answer step by step as from scratch, over up to 40 edits on each plan, 400 in all |
| c | finds no fewer real problems and raises no more false alarms, on what is known to be right or wrong |
| d | stays within a budget of steps and time on every plan |

Without a single known finding, gate c fails: nothing can be said. Findings that come or go without anybody having said which is right are listed, not scored.

**`hpu calibrate --traces traces.db --out tuned.json` works out better numbers**: how certain each heuristic is, named thresholds such as when a soft limit starts to strain, and
what repairs cost, judged by which of several offered repairs people took. It writes no rules and applies nothing. The result has to pass the same four gates before the file is written,
and `hpu heuristics --load tuned.json` is then up to you.

- With fewer than 10 cases that bear on a number, that number stays as it is.
- In one cycle a certainty moves by 0.2 at most and stays between 0.1 and 1. A threshold or cost moves by a fifth at most. Core and locked heuristics are never touched.
- The same traces always give the same file. The fit it reports is on the cases it was tuned on, so treat it as the best case.
- People see the best-rated repair first and may take it for that reason. Their choices therefore favour the costs that were in force.
- So far this has only been tried on made-up cases.

**`hpu metalearn` lets a model propose new heuristics, and you decide.**

```bash
hpu metalearn propose --traces traces.db      # asks the model set in HPU_LLM_MODEL; changes nothing
hpu metalearn review ID                       # what it changes, the evidence, and the record itself
hpu metalearn promote ID --by "Ada" --traces traces.db
hpu metalearn rollback 1 --by "Ada"           # version 1 is in force again
hpu metalearn compress --traces traces.db     # say once what several learned heuristics each say; asks no model
```

- `propose` gathers three kinds of mistake: real problems that nothing flagged, false alarms, and problems that took a model to repair. It needs at least three alike.
- The model answers in the heuristic format, never in code. An answer that does not compile, fails on past plans or works only on the cases it was shown goes back with the reason, up to three times, and is then dropped.
- `compress` finds learned heuristics that open with the same tests and gives those tests a name. It is offered only if every finding, fact and reason stays the same on all past plans and on edits
  of them, and like the rest it waits for `promote`. One thing does change: a threshold they shared is one number afterwards.
- If a heuristic needs a function that does not exist, the request is listed under `requests`. Nothing is built from it.
- The model is told ids, dates, numbers, choices and links of the plans concerned. Names, descriptions, owners and messages are left out.
- A proposal takes effect only when somebody promotes it by name, and it has to pass the backtest again at that moment.
- Versions are never deleted. A plan saved under a version you rolled back from can still be loaded with `strict_replay` and gives the same answers.
- Whoever can write to the registry file can enter any name: it is a record, not a sign-in.
- So far this has only been tried with a stand-in for the model and made-up cases.

## What is checked

- Incremental equals full recompute, graded facts included, under random edits on sparse and dense plans.
- While porting, the 21 JSON rules were compared with the Python rules they replaced on 2,930 random edits, with salience
  set equal: identical findings, traces and suggestions.
- Search leaves the store identical, down to chunk versions.

## Limits

- Each CLI call loads the plan and rebuilds the index, so it costs a full pass. A long-lived `HPU` object does not.
- The edit grammar covers target edits, deadline edits and removing an action, in English.
- Contributions add up linearly and are only as good as the estimates entered.
- Repair plans are options to discuss. "Accepted" means valid and not harmful to the plan as modelled.
- One writer at a time: a second process that saves over newer work is refused.

## Research grounding

Design references, not reimplementations.

| Idea used here | Source |
|---|---|
| Generator plus external verifiers | [LLM-Modulo, 2024](https://arxiv.org/abs/2402.01817); [travel planning case study, 2024](https://arxiv.org/abs/2405.20625) |
| Translate language into a formal plan, solve symbolically | [LLM+P, 2023](https://arxiv.org/abs/2304.11477) |
| Ontology-constrained graph construction | [Text2KGBench, ISWC 2023](https://arxiv.org/abs/2308.02357) |
| Compression into named, reusable structure | [LILO, ICLR 2024](https://arxiv.org/abs/2310.19791) |
| Hierarchical plans with LLM heuristics | [HTN planning, 2026](https://arxiv.org/abs/2605.07707) |
| Symbolic consistency over beliefs | [BeliefBank, EMNLP 2021](https://arxiv.org/abs/2109.14723) |
| Knowledge edits with rollback | [OneEdit, 2024](https://arxiv.org/abs/2409.07497) |
| Change history over a graph | [Zep, 2025](https://arxiv.org/abs/2501.13956) |
| Independent validation, dependency tracking, transactions | [SagaLLM, 2025](https://arxiv.org/abs/2503.11951) |
| Formal verification of LLM-assisted plans | [VeriPlan, 2025](https://arxiv.org/abs/2502.17898); [plan verification case study, 2025](https://arxiv.org/abs/2510.03469) |

See `DESIGN.md` for the design note.

## Embedding it in a server

```python
hpu = HPU.load(storage, actor="user-17", clients={Order.L5_LLM: LLMClient(url, model, key)})
hpu.expect(head_the_user_saw)      # ConflictError, with the changes made since, if the plan moved on
hpu.edit_objective("O3", target_value="4.4M")
hpu.save()                         # ConflictError if another writer got there first
```

- `storage` is any object with `read` and `write` (`hpu/storage.py`). SQLite is built in. Test your own with `hpu.storage_check.check(make)`.
- Every log entry and dismissal names its `actor`. The engine records the name it is given; checking who that is remains your job.
- The library never reads model settings from the environment. Only the `hpu` command does, and `from_env()` if you call it.
- Use `ingest_text` for text from outside. `ingest` treats a string without a line break as a file path.
- `result.dismiss([29], actor, note)` settles sentences on the stored result, without running the extraction again.

## License

The source is available for noncommercial use under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). This is not an open source license.

- **Allowed without asking:** any noncommercial purpose, including personal study, research and hobby projects, and use by charities, schools, public research organizations and government institutions.
- **Commercial use needs a separate license.** To ask for one, open an issue.
- If you pass on a copy, include `LICENSE.md` and the line in `NOTICE`.

This is a summary. The terms in `LICENSE.md` are what counts.
