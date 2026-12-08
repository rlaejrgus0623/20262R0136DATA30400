# Autoresearch protocol — DATA304 final project (review → product matching)

This file is the research organisation's code: it tells the agent what to optimise, what it may and may
not do, and how to run the loop. The human edits it; the agent follows it and edits research code.

## Objective
Maximise **J** on the locked validation benchmark (`autoresearch/bench.py`), our proxy for the Kaggle
private Recall@10:

    J = 0.54 · R@10(real holdout) + 0.46 · R@10(seen proxy holdout)

`real` = 2,000 holdout queries with 5 reviews whose gold product has no known reviews (54% of test);
`seen` = the same queries with 3 reviews whose gold product has 2 known reviews (46% of test);
`unseen` (same 3-review queries, nothing known) is reported as a shortcut detector. The split, the proxy
construction and J are frozen; the worker scores every run with its own pinned copy of `bench.py` and
`evaluate.py`, so editing them in an experiment changes nothing but invalidates the run.

Incumbent at start: v10 (Kaggle public 0.83805; previous holdout J 0.7523, real 0.744, seen 0.762).

## Hard rules (course rules + user instructions; never trade these for score)
1. **No review text to any LLM.** Review text, summaries and rewrites must never reach an external LLM
   service — this includes the agent itself. The agent never runs commands on the data machine and only
   reads firewall-checked numeric results. Experiment code must never print review text on purpose,
   and keys written to `aux.json` must be static identifiers written in code (never derived from data).
2. **No external data.** Only the provided files. Public pretrained models are allowed only if not
   fine-tuned on Amazon product data: check the model card/paper first and record the provenance in the
   worklog and in README's model table. No LLM API calls in the pipeline.
3. **No label leakage.** Holdout labels are read only by the scorer. Models used for validation
   predictions are trained on `fit` only; `tune` is for selection. Refits for test predictions may use
   all labelled data (as v1–v10 do).
4. **Locked files are not edited:** `autoresearch/{bench,evaluate,firewall,worker}.py`. Changing the
   evaluation needs the user's approval and starts a new segment.
5. **The human submits to Kaggle.** The agent prepares candidate files on the data machine and reports.
6. **Reproducibility.** Seeds fixed as the course requires (`random`, `numpy`, `torch`,
   `torch.cuda.manual_seed_all` = 42). Every experiment is a commit kept on branch `ar/exp/<id>`. The final solution
   must run end to end from `reproduce.sh` without modification.
7. **Preserve the best.** `v10-depth-stage` (v10, Kaggle 0.83805) and every kept commit stay; never rewrite published history,
   never push to `main` or `kaggle-*`.

## Budget and stopping
- AWS: 40 h total. Research ≤ 20 h of instance time and ends **Dec 15, 23:59 KST**; the rest is for
  reproduction checks and the final run (deadline Dec 19, 23:59 KST).
- `maxRuns` 60 logged experiments (baseline, crashes and invalid runs count).
- Per-run timeout by tier: **A** final stage only ≤ 45 min · **B** new reranker/encoder inference ≤ 150 min
  · **C** model training ≤ 360 min. Prefer A; spend C only on hypotheses with a clear, measured rationale.
- Stop early on: budget/deadline reached, a blocker needing the user, or a rule conflict.

## How to run an experiment
1. Edit research code (`retrieval.py`, `ranking.py`, `exp/*`, new modules). `exp/run.sh` is the entry the
   worker runs; it must leave `$AR_OUT/preds/*`, `$AR_OUT/aux.json`, `$AR_OUT/test_final.csv`
   (`retrieval.py --ar-dump` does this).
2. Test locally on the synthetic fixture when the change touches pipeline logic (no real data here).
3. `git commit`, then
   `python autoresearch/client.py submit --compare-to <incumbent id> --timeout <min> --note "<hypothesis>"`
   (`--args` appends options to `exp/run.sh`; `--entry` picks another script).
4. While it runs, prepare the next experiment (at most two queued). Wait with scheduled wake-ups, not
   busy loops. Read with `client.py status` / `client.py result <id>`.

## Decision rule
- **keep** if the run is valid and `dJ > max(noise_floor, 0.0015)` and `p_not_better ≤ 0.10` (paired
  bootstrap over holdout queries) and the real-query guard holds (`d_real ≥ -0.003` or
  `p_sign_real ≥ 0.2`). A borderline result (within 2× the floor) is confirmed with a second stage seed.
- **keep (simplification)**: `|dJ| ≤ noise_floor` and the change removes code, a model or a dependency.
- **discard** otherwise; **crash/invalid** never become the incumbent. Fix trivial bugs (≤ 3 attempts per
  idea), otherwise log and move on.
- `seen` up while `real` and `unseen` go down is the v8 shortcut signature → discard and investigate.
- Kaggle check: after a keep that moves J by ≥ 0.5%p since the last check, flag a submission candidate for
  the user; a contradicting public score is a reason to re-examine, not to tune on the leaderboard.

## Logging (after every result)
- `python autoresearch/vendor/ar_state.py append --path autoresearch/session/autoresearch.jsonl auto
  <commit> <J> <status> auto "<description>" real=<..> seen=<..> unseen=<..> dJ=<..> run_min=<..>`
- `autoresearch/session/worklog.md`: hypothesis, exact change, numbers, keep/discard, **why** (mechanism,
  not just the number), what it teaches, next idea. Failed ideas are as valuable as wins.
- `autoresearch/session/ideas.md`: re-rank the backlog with what was learned.
- `autoresearch/session/dashboard.md`: regenerate (`python autoresearch/dashboard.py`).
- Commit the session files on `autoresearch/dec08` and push, so the record survives the container.

## Research strategy
- Start from analysis, not tuning: identify where J is lost (real vs seen, candidate ceiling vs ranking,
  same-category confusion, short reviews) and target the largest recoverable loss.
- Diverse drafts before refinement: when a family is new, try 2–3 structurally different variants cheaply.
- **Plateau rule:** 4 consecutive discards in one family, or no keep in the last 8 runs → switch to a
  different family (below) or a more radical redesign; write down why the family stalled.
- Combine near-misses only when their mechanisms are complementary.
- Simplicity: equal score with less code/fewer models wins (also helps reproducibility).

### Families
- **A. Final stage** (cheap): objectives (pointwise/LambdaMART/listwise), features from existing scores,
  model ensembling, seen/unseen mixture weighting, candidate set composition.
- **B. Candidates and fusion:** channels, depth, extra training-product candidates, new sparse/dense
  signals computed from metadata only.
- **C. Reranker** (largest loss: real-query ranking, ceiling 0.94 vs R@10 0.744): stronger cascade
  reranker on the top-K, per-review (multi-view) scoring to avoid truncating 5 reviews into 256 tokens,
  listwise training on the final stage's hard negatives, out-of-fold rerankers so the final stage can
  learn from all labelled queries instead of 2,000.
- **D. Representations:** bi-encoder retraining/ensembles (expensive end to end).
- **E. Simplification/reproducibility:** remove components whose contribution is within noise (e.g. the
  MiniLM second reranker whose training settings are unrecorded).
