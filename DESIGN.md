# Design note: compressed (compiled) structured reasoning

## Framing
| Principle | Where it lives |
|---|---|
| **Knowledge is data** | typed graph: `schema.py`, `store.py`, and the types of a domain pack |
| **Heuristics are instructions** | records of a domain pack, executed by one interpreter: `hif.py`, `interpreter.py` |
| **Reasoning applies heuristics to knowledge** | `impact.py` (chaining), `search.py` (options), `router.py` (how much reasoning) |
| **Compression is lossy by design** | `ingest.py`: prose becomes a graph plus a log of what was thrown away |

The LLM is one end of a spectrum, not the default. Each request goes to the lowest order that settles it.

## What changes in the existing modules
| Module | Change |
|---|---|
| `ontology`, `expr`, `store` | none |
| `impact` | keeps a second derived table, *facts* (graded scores), at the same fixpoint as findings; report gains risks and telemetry |
| `rules` | the 21 `@rule` functions go; `Reader`, graph primitives and the interpreter stay |
| `heuristics` | `TemplateProposer` runs `repair` instructions; its handlers and the `suggest` if/else chain go |
| `api`, `cli`, `scale` | hot-loading, `repair`, `ask`, `ingest`; a densely connected benchmark plan |
| new | `hif` (instruction format), `ingest`, `search`, `router` |

## Heuristic Instruction Format
```json
{"id": "A-SCHEDULE", "kind": "evaluate", "target_type": "Action", "salience": 50, "certainty": 0.95,
 "when": ["get(self, 'status') != 'done'",
          {"edge": "self -depends_on-> ?b", "as": "e"},
          {"let": {"ready": "days(get(b, 'due_date'), lag)"}},
          "ready > get(self, 'start_date')"],
 "then": {"level": "stale", "message": "starts before {b} is ready on {ready}",
          "degree": "ramp(days_between(get(self, 'start_date'), ready), 0, 30)"}}
```
- `when` is a conjunctive query. A step is a test, a `let`, an `each ... in`, an `edge` pattern (`?x` binds),
  an `expr` (a constraint in the `expr.py` language), or `none` (no solution exists). Each solution fires once.
- `then` depends on `kind`. **evaluate**: a finding (level, message, cause, degree). **derive**: a fact, either a
  `value` or `evidence` to be combined. **repair**: a title, a rationale and `Op` templates.
  It may be a list of branches, each with its own extra `when`.
- Expressions use Python syntax but are parsed to a whitelist and run by our interpreter, never `eval`: no
  assignment, no loops beyond comprehensions, only named primitives (`overflow`, `peak`, `unmet`, ...).
- Unknown fields, functions and unbound names are refused at load time. Reading findings "upwards" (say, an
  action reading its objective) is refused at run time, so any loaded set still has exactly one fixpoint.
- **Salience** is conflict resolution. It decides which cause explains a node with several, which producer of a
  `value` fact wins, and the order of repairs. Identical repairs fire once.

A file loaded later is an overlay: a record with a known id patches it (`{"id": "A-OVERDUE", "enabled": false}`),
a new id adds one.

## Domain packs
A `DomainPack` (`hpu/packs/protocol.py`) is declared by one party; `build` checks one or more of them and merges them into an immutable `DomainContext`, which the store carries
and everything else reads from. Nothing about a domain is in a module global, except in `rules.py`, `ontology.py` and `expr.py`, which are shorthand for the built-in pack.

- **Required:** node types, edge types, id prefixes, and a `rank` per node type. Results flow from lower to higher rank, and within a rank only along the pack's `chain`, an edge type the
  store keeps free of loops. That is all the fixpoint needs to stay unique.
- **Optional:** rules, primitives, constraint terms, checks beyond single fields, chunk placement, a repair evaluator, `ingest_adapter` and `outcome_evaluator`. A missing one has a plain default or says it is missing.
- **Together:** names of types, edges, prefixes, terms, primitives and rules must be unique across packs and the core. The first pack decides what repairs cost.
- **Primitives** are pure functions that see the plan through the `Reader` only. That is a rule for authors: Python cannot enforce it.
- **Version:** part of the `pack_hash`, to be raised when a type or primitive changes an answer. `strategy-plans` 1 is left out, so that older plans keep their hash.

## Rule layers and exceptions
`RuleStack` lays core (0), domain (1) and learned (2) records over each other. A patch that only tunes a record (`enabled`, `salience`, `certainty`, `params`, `note`) leaves it in
its layer; one that rewrites it moves it to layer 2. Core and `locked` records take no patch from above.

```json
{"id": "W-SCHEDULE", "kind": "evaluate", "target_type": "Action", "salience": 65, "supersedes": ["A-SCHEDULE"], "suppress": true,
 "requires_facts": ["buffer_verified"], "when": [{"edge": "self -depends_on-> ?b"}, "..."],
 "then": {"level": "warning", "message": "its buffer absorbs {b}", "covers": "f.data.upstream == b"}}
```
- Per node the order is: facts that some heuristic requires, findings, exceptions, all other facts. A required fact may therefore not be derived from the node's own findings.
  This is checked on loading, and it is what keeps the fixpoint unique.
- An exception needs a higher salience than its target, and cannot supersede another exception. Where two cover the same finding, the higher salience wins.
- Its facts must come from layers 0 and 1 only, so that nothing learned can justify itself.
- Without `covers` it applies only where the target found a single thing. `A-SCHEDULE` fires once per predecessor, and an exception for one must not hide another.
- With `suppress` the finding goes to `Engine.suppressed`; without, the exception's own finding replaces it, with the old one in its trace.

`pack_hash` covers the resulting records and weights, but not notes or loading order, plus `INTERPRETER`, a number to raise when a primitive changes its answer. A strict replay
recomputes the hash and refuses if it differs.

## Traces and backtests
`hpu/metalearn` is imported only when a trace store is given or a backtest is run; the engine never reads what is recorded.

- **`TraceStore`** (SQLite or JSON lines) is append-only: records in order, and plan documents under their SHA-256. A document that no longer matches its name is not used.
  A store that fails gives a warning, not an error: by then the person's change has been made.
- **Seven signals:** `dismiss`, `adopt`, `proposal`, `rollback`, `repair` (with the escalations and the plans offered), `wrong` and `missed`. The last two and `OutcomeRecord` are labels:
  (snapshot, element, level) -> was it real? An outcome outranks a person's word, and the later word the earlier.
- **`ShadowBacktester`** lays a candidate over the set in force as `load_heuristics` would, and judges each snapshot with both. Aggregate recall and false alarms decide gate (c);
  single cases that got worse are listed on the `EvidenceCard`.
- **Gate (b)** edits half on fact keys that the changed heuristics read, half spread over the plan, so that a primitive reading behind the Reader's back is caught where an edit hits it.
  That is a sample, not a proof.
- **Gate (d)** counts Python calls with a profile hook, which is the same on every machine and can stop a rule in the middle. It also stops text or lists above a million parts.
  The limit is three million calls, or three times what the present set needs. The clock is only a backstop.

## Calibration
`Tier1Calibrator` lowers two losses by coordinate descent, with fixed steps and no randomness.

- **Findings:** for each label, `(p - real)^2`, where `p` is the highest confidence of a finding of that level on the element, or 0 without one. If the pack has an `outcome_evaluator`,
  the same again for what its graded facts expect. That is how the certainties of `derive` records, and thresholds in `params`, come within reach. For business plans it is `doubt` for an action and `risk` for a plan or objective.
- **Costs:** the negative log-likelihood of the repair that was applied among those offered, `exp(-cost / 5)` normalised. Costs are linear in the weights, so each plan is priced once
  per weight. A choice is left out if it was rolled back, or if its recorded utility cannot be reproduced: other weights or heuristics were in force then.
- **Pull:** each number pays `0.25 x (move / largest move)^2`, which keeps it home unless the cases insist.
- A number is tuned only if at least 10 cases bear on it: for a certainty or cost, cases that change when it moves; for a threshold, all cases its heuristic could speak about.
- While trying values, only the nodes a number can matter to are judged again. That is the same incremental engine, and the backtest afterwards starts from scratch.

`C-STRAIN` and `O-COVERAGE-GRADED` name their thresholds in `params` for this. They answer as before, but the `pack_hash` of the built-in set is a new one.

## Proposing and promoting heuristics
`TraceClusterer` judges past plans with the present set and groups what it gets wrong by kind, node type, level and, for false alarms, the heuristics that raise them.
`Tier2Proposer` asks for one record per cluster and checks it in this order: the format and what the cluster calls for, `compile_rule` against the whitelist, nothing learned by heart
(ids or text of the plans), the four gates under their step budget, and at least one case put right both among those shown and among the third held back.
For an escalation the new repair has to clear the problem in a preview, with ops that the present repairs do not offer. Such a candidate changes no finding, so gate (c) has nothing to compare.

`Layer2Registry` is an SQLite log that is only ever added to. It holds candidates, rejections, versions and which version is active. A version stores the whole rule set, so its `pack_hash` can be
checked when it is read back. `promote_candidate` needs a name, a candidate that nobody has decided on, a base equal to the active version, and a fresh pass of all four gates.
`rollback_layer2` only moves the pointer. `install` gives a plan the active version's learned part over the plan's own core and domain set, as a logged change.
Nothing in `propose` can reach `promote`, `install` or a plan.

## Compressing what was learned
`MotifMiner` compares the openings of a workspace's own `evaluate` and `derive` heuristics, whatever their variables are called, and takes the one that saves the most words, then the next. The opening
becomes a derive heuristic at salience 100, and the others ask for its fact.

- **Only a common opening is moved.** Its tests then run in the same order on the same elements as before, so nothing fails that did not fail before. Tests from the middle would lose the guards in front of them.
- **It ends at the first link or list.** Those can hold several times and give several findings, while a fact is there once.
- **Same node type only.** Another type has another rank, and may read less.
- **Left alone:** exceptions, since they may rest on layers 0 and 1 only; anything that opens with a fact of its own element; and repairs, which also run on elements that have no facts.
- **Then it is checked.** `Tier3Compressor` judges every past plan and edits of it by both sets. The first finding, fact, hidden finding or repair that differs, or an edit on which only one of them fails, rejects the whole proposal.
- **Promotion does it all again** on the set in force, and refuses a record that is not exactly what compressing that set gives.

## Graded reasoning
- `confidence = certainty(rule) x evidence`, where the evidence for a chained finding is its cause's confidence.
- `degree` in 0..1. `saturate(x) = x / (1 + x)` for overruns (15% gives 0.13, 100% gives 0.5);
  `ramp(x, lo, hi)` for soft limits, which start to strain just below the limit instead of at a cliff.
- Certainty factors, per node: `P = 1 - prod(1 - cf)` over supporting evidence, `N` likewise over weakening
  evidence, then `(P - N) / (1 - min(P, N))`. For two same-sign signals this is MYCIN's `a + b - ab`. Combining each
  sign first makes the result independent of order, which pairwise MYCIN is not.
- Actions get a `doubt`, which flows down `depends_on`. An objective's `coverage` is
  `sum(contribution x (1 - doubt) x (1 - lateness)) / needed`; its `risk` combines shortfall and thin margin;
  `exposure = risk / priority` ranks objectives.

Scores are facts, not findings, so a healthy plan still reports nothing wrong.

## Search and utility
Beam search over sequences of 1 to 3 moves. The moves are the `repair` instructions that match the state reached so
far. `HPU.preview` applies a candidate, scores it, collects its next moves, and undoes it.

`U = 100 - (unresolved findings + goal loosened + deadline slip + limits raised + risk moved to other objectives
+ budget used + budget cut + edits + assumptions)`, weights in `heuristics.json`. Changing a goal costs a flat charge on top of its
size, so it is a last resort. A plan is acceptable only if it clears every hard problem, introduces none, and scores
above doing nothing.

Some moves need an estimate the graph does not hold, such as what extra spend returns. Those instructions state
the assumption, it is shown with the plan, and it costs utility.

A budget cut assumes the action delivers as much with less money. For a share `s` cut it costs `budget_cut x s / (1 - s)`: 1 point at
9%, 10 at half, 49 at 83%. Taking more than half counts as giving up work, so a single step that does it is weighed against other plans.
Work that is done keeps its money. Two actions are offered for a cut: the one that fits the budget last, and the one with the most
money, which loses the smallest share.

A budget can be `part_of` a larger one. What an action uses then counts at every level, once: an amount entered against the larger budget is the
whole, so the larger of it and the sum of its parts is used. A cut lands where the money was entered, and free money is what every level leaves.
Only people set these links; models are not told of them and may not change them.

## Router
| Order | Scale | Settles | Escalates when |
|---|---|---|---|
| `L0_BOOLEAN` | 10^0 | lookups; edits after which every check still passes | something new is flagged |
| `L1_RULES` | 10^5 | consequences by chaining; the one single-step repair with no concession | partial or competing findings; several fixes, or none |
| `L2_GRADED` | 10^5-10^7 | how much and which first; choosing among several single-step repairs | no single step is enough |
| `L3_SEARCH` | 10^9-10^12 | multi-step trade-offs | no acceptable plan |
| `L4_MODEL` | 10^12-10^13 | small local model | not configured, or its proposals fail the verifier |
| `L5_LLM` | 10^14-10^17 | frontier model | - |

The default ceiling is L3: nothing reaches a model unless the caller raises it. L0 to L2 share one engine pass, so for
an edit the order names what was needed to settle it, not a separate run. The scales are the nominal ones from the brief;
telemetry prints measured counts (nodes, fact reads, states) beside them.

Optionally a decision model judges the plans each order returns (`judge.py`). It sees one claim at a time, in words, not the whole plan: asked
whether whole plans looked sensible, it gave no useful ranking. A doubted plan does not settle the problem, so the router escalates. The model
can veto but never approve, and its answers do not change utilities.

## Ingestion
Sentences are matched against patterns for objectives, resources, projects, limits, ordering and assumptions. Every
other sentence goes to the discard log as `negative_value` (obsolete, or contradicts a commitment), `zero_value` (filler,
or a restatement) or `low_value` (colour). A separate detector looks for binding language, plainly
worded decisions, and any figure or date. A sentence it flags that was neither compiled nor explained, or a compiled sentence whose figures are missing from the
graph, fails the retention check until a person dismisses it by number. The record is saved with the plan, in the
database and in exported JSON.

Optionally a decision model scores every discard that was not checked against the graph. At 0.35 or more the sentence goes to review. The
model can add to the review list but not remove from it, so a wrong answer costs a person a glance and never loses content.

## Storage
The engine hands a storage one batch: changed chunks, new log entries, and the log length it had read. The storage applies all of it or none, and
refuses if the length has moved. `storage_check.py` holds the tests any backend must pass, including simultaneous writers. Dismissals add a
log entry, so they take part in the same check.

## Kept from the first version
Chunks, tombstones, the delta log, the reverse dependency index built from recorded reads, and the rule that proposals
are never applied by the layer that makes them. Incremental results must equal a full recompute, scores included.
