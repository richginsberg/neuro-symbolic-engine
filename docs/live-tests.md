# Testing against real models

The default test run never calls a model. These tests do, and only when you ask for them.

| Server | What it can do here | Config file |
|---|---|---|
| A text model: Qwen3.8-27B, Qwen4-35B, ... | compile a memo, parse free-form edits, propose repairs (tiers L4 and L5) | `config/llm.env` |
| The Decision Engine: decision-rust or decision-python | give probabilities: did a discarded sentence matter, is a plan's claim realistic | `config/decision.env` |

The Decision Engine writes no text, so it cannot fill L4 or L5. `hpu ingest --decide` uses it to double-check
discards, and `hpu repair --decide` to judge what each plan claims.

## 1. Start the servers

**Text model on a local 24 GB GPU, such as a 3090.** Needs a recent llama.cpp built with CUDA. The download is 16.6 GB.
Replace `change-me` with a key of your own.

```bash
llama-server -hf unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M --no-mmproj --alias qwen3.8-27b -ngl 99 -c 32768 -np 1 --jinja --host 0.0.0.0 --port 8080 --api-key change-me
```

`--host 0.0.0.0` is only needed when the tests run on another machine.

**Text model on RunPod.** Any OpenAI-compatible server works. Give it a context of at least 32,768 tokens and an API key: a Pod's
proxy URL is public. vLLM lists 39.7 GB of GPU memory for the Qwen4-35B-A3B FP8 weights, so it does not fit a 3090.

**Decision Engine on RunPod.** An RTX 5090 or other Blackwell GPU, the `decision-rust` image, a 40 GB volume at `/workspace`, HTTP port 8000
and `AUTOJEV_API_KEY`. For v1.3, set `DECISION_MODEL_ID` and `DECISION_MODEL_REVISION` to that checkpoint. Its README says v1.3 support had
not run on a GPU when it was written, so read the startup log first.

## 2. Fill in the config files

```bash
cp -n config/llm.env.example config/llm.env; cp -n config/decision.env.example config/decision.env; chmod 600 config/*.env
```

Edit both. Git ignores `config/*.env`; only the `.example` files are tracked. They are plain shell files, so values with
spaces or braces need single quotes. RunPod Pod URLs look like `https://POD_ID-PORT.proxy.runpod.net`; the text model's URL also needs `/v1`. The decision URL works with or without its route.

## 3. Check the connections

These print the model names the text server reports, then the decision server's status.

```bash
set -a && . config/llm.env && set +a && curl -sS -H "Authorization: Bearer $HPU_LLM_API_KEY" "$HPU_LLM_BASE_URL/models"
```

```bash
set -a && . config/decision.env && set +a && curl -sS "$HPU_DECISION_BASE_URL/health"
```

A 404 from the second does not prove that the server is down: some deployments do not pass `/health` on, yet answer questions. Run the tests in step 4 to be sure.

`HPU_LLM_MODEL` must match a name in the first reply. The second should say `"status": "ready"` and must not say `"checkpoint": "fake"`.

## 4. Run the tests

```bash
.venv/bin/python -m pytest -m live -s
```

One side only: add `-k "llm and not decider"` or `-k "deci and not llm"`. A server without a config file is skipped, so check that the summary says `passed`, not `skipped`.

| Test | Passes when |
|---|---|
| `llm_replies_with_json` | the server answers, and the reply is usable JSON |
| `llm_keeps_what_the_patterns_lose` | the reworded memo's $1.2M cap and four hires reach the graph, and a joke about $50M does not |
| `llm_compiles_an_edit_the_grammar_cannot` | "shoot for five million" becomes one correct edit |
| `llm_proposes_a_repair_that_verifies` (L4, L5) | a proposal clears the problem by itself, invents no resources or unbacked figures, and beats doing nothing |
| `decision_server_contract` | routes, auth and answer shapes match |
| `decision_model_is_not_a_stand_in` | three obvious questions are answered correctly |
| `decider_rescues_commitments_without_figures` | at most 1 of 8 commitments is missed and at most 1 of 8 harmless sentences is flagged |
| `llm_second_look` | on 100 sentences, at most 4 of 45 commitments are missed and at most 11 of 55 others flagged |
| `decider_tells_realistic_claims_from_fantasy` | 4 modest claims score below the 0.75 cut-off and 4 absurd ones at or above it |
| `decider_judges_search_plans` | search plans are judged, and a doubted plan does not count as a solution; scores are printed |
| `llm_and_decider_together` (needs both servers) | the same for L4 proposals; finding no plan is reported, not failed |

A failure in the middle rows can simply mean the model is not good enough. That is a result worth recording.

**Read the `assumes` lines of a proposed repair.** They are the model's own claims, such as finishing a month early. The verifier checks that a
plan is consistent, not that its claims are true. `--decide` adds a second opinion on them, not proof.

### Results on 2026-12-22

**Read these as smoke checks, not a benchmark.** They show that the pieces work together on one memo and a few dozen sentences, most written by the
same author as the prompts and cut-offs. They do not estimate accuracy on your documents. The heuristics' `certainty` values are hand-set and
uncalibrated, and the 10^n labels on reasoning orders are nominal, not measured.

Qwen4-35B-A3B FP8 and pplx-decider v1.3 (NVFP4), both on RunPod. All eleven tests have passed with the current code, though the
repair tests may not pass every time. These are single small
examples, not an accuracy measurement.

- **Ingestion:** Qwen compiled the reworded memo in about 7 s: the $1.2M cap and the four hires are kept, the $50M joke went to review.
- **Repairs without the Decision Engine:** 8 of 9 runs passed, in 6 to 32 s; in the other, Qwen used all five attempts without a valid plan.
  Both runs since the feedback was made more specific passed, too few to say the problem is gone. Passing plans rest on the model's own claims, such as a new action adding $700K. Before those rules,
  Qwen closed the gap by declaring larger contributions or inventing a budget.
- **Decision Engine on ingestion:** on 16 sentences written after the question and cut-off were fixed, it scored the 8 commitments 0.73 or more
  and the 8 harmless ones 0.02 or less. On the sample memo it was asked about 60 sentences and added one needless review (39). An earlier
  wording of the question missed several commitments without figures, so treat the wording as part of the model.
- **Decision Engine against the word rule:** on 14 more figureless commitments and 13 harmless sentences, new to both, the Decision Engine caught 13
  and flagged no harmless one. The word rule caught 1, the one the Decision Engine missed, and flagged 2 harmless ones.
- **Decision Engine on plans:** asked whether a whole plan was sound, it scored the three search plans 0.34, 0.32 and 0.49, which is no use for
  ranking. Asked about single claims it does better: on 8 claims written after the question and cut-off were fixed, the modest ones scored 0.25 or
  less and the absurd ones 1.00. In between it is less sure: "4 sellers instead of 2 finish in half the time" scored 0.45 to 0.51.
  It doubted none of the search plans.
- **Qwen with the Decision Engine:** it doubts Qwen's favourite claim, finishing A11 a month early with no extra resources (0.89). At first that left
  Qwen with no plan in 4 of 4 runs. Once the feedback spelled out how to add people to an action, 5 of 5 runs found one.
- **Stalls:** two Qwen requests during development had not returned after 80 s or more. The cause is not known.

### The two models side by side, 2026-12-24

`tests/live/compare.py` asks both models about the 163 examples in `comparison.json`. Another author invented and labelled them after the questions and
cut-offs were fixed. Qwen4-35B was asked in three orders, the Decision Engine twice.

| | Qwen4-35B | Decision Engine | arithmetic, no model |
|---|---|---|---|
| unrealistic claims called doubtful (18) | 17, 17, 18 | 18, 18 | 17 |
| realistic claims called fine (18) | 15, 18, 18 | 18, 18 | 18 |
| commitments caught (32) | 32, 31, 32 | 31, 31 | |
| other sentences flagged (38) | 1, 0, 0 | 1, 1 | |
| clear goal links right (40) | 40, 40, 40 | 39, 39 | |

The differences in accuracy are too small to mean anything. The Decision Engine gave the same probabilities both times and took about 0.13 s for an answer. Qwen
gives reasons, and its verdicts moved a little with the order. **The claims are too easy:** the size of a change gives most labels away, as the
arithmetic shows. One author labelled everything.

## 5. Try the whole path by hand

```bash
set -a && . config/llm.env && set +a && export HPU_DB=.hpu/live.db && .venv/bin/hpu ingest data/strategy_memo.md --llm --save
```

```bash
set -a && . config/llm.env && set +a && export HPU_DB=.hpu/live.db && .venv/bin/hpu change --objective O2 --set target_value=2x --set deadline=2027-06-30 && .venv/bin/hpu repair --max-order L4
```

Double-check the pattern extractor with the Decision Engine. Expect a refusal listing sentences 29, 39 and 87; add `--dismiss 29,39,87` once
you agree that none is a commitment.

```bash
set -a && . config/decision.env && set +a && .venv/bin/hpu ingest data/strategy_memo.md --decide --save --db .hpu/decided.db
```

Judge repair plans with it:

```bash
set -a && . config/decision.env && set +a && .venv/bin/hpu repair --decide
```

A model picks its own ids, so check which objective is `O2` with `hpu summary`. Search is expected to find nothing acceptable for this
edit, so the last command should escalate to `L4_MODEL`. The commands use their own database, `.hpu/live.db`.

## When something fails

| Symptom | Cause |
|---|---|
| `ran out of tokens before finishing` | thinking is still on, or `max_tokens` is too low: see the comment in `llm.env` |
| HTTP 401 | wrong key |
| HTTP 404 | the text model's URL lacks `/v1`, or the Pod is not running |
| timeout, or HTTP 524 on RunPod | the Pod proxy drops requests after 100 s: use a faster GPU or run the memo against a local server |
| HTTP 503 or 502 | the model is still loading; the first start downloads the weights |
| HTTP 529 | the decision server's queue is full: retry |
