# Worklog — autoresearch dec08

Every run: hypothesis, change, numbers, decision, why, lesson, next.

## Setup (2026-12-08)
- Harness: locked benchmark (`bench.py`) reproducing the v1–v10 split; locked scorer computing J from
  dumped predictions; firewall + air-gapped worker on SageMaker; client for the agent.
- Verified on the synthetic fixture: v9/v10 outputs byte-identical to the previous code; caches do not
  change results; the scorer's J equals the pipeline's internal holdout J; crash and aux leak tests return
  no text (exception class and our own frames only; text aux values dropped).
- Reproducibility gaps found while reading the course PDF: no single script for the v10 chain; the MiniLM
  second reranker (`outputs_v3b`) was trained with unrecorded settings; seeds lacked
  `np.random.seed`/`torch.cuda.manual_seed_all` (fixed). → first research items include removing the MiniLM
  dependency if its contribution is within noise, and a `reproduce.sh`.

## Worker runs 001–004 (2026-12-08) — crash (setup)
New AWS account: the model backup lacked `outputs_v2/metrics.json`, which `exp/run.sh` read to choose the
bi-encoder → FileNotFoundError within 1 s. Fixed (fall back to `outputs_v2/full_model`, check model
folders) and re-queued as 005–008. Not counted as experiments.

## Run 005 — baseline (keep) — J 0.7514 (real 0.7440, seen 0.7600, unseen 0.6485)
v10 configuration through the harness, all caches recomputed on the new account (266 min after a restart:
the instance auto-stopped ~2.5 h into the first attempt because the notebook looked idle; a keep-alive
cell now runs while the worker works). Reproduces v10 (J 0.7523 / real 0.744 / seen 0.762) within noise;
test top-1 training-product share 57.3% (v10 57.2%).
Where the gold ends up (real holdout): R@1 0.388, R@3 0.552, R@5 0.639, R@10 0.744, R@20 0.839, R@30 0.882,
R@50 0.921, R@100 0.940 (candidate ceiling). → 13.8% of real queries have the gold at ranks 11–30: a
second-pass reranker on the top 30 can address most of the recoverable loss; only 6% are beyond 30.
Real R@10 by review-length quartile: 0.688 / 0.740 / 0.774 / 0.774 → shortest reviews lose most.
Lesson: ranking among close candidates, not recall, is the bottleneck (R@1 0.39).

## Runs 006, 007 — noise calibration (stage seeds 43, 44)
J 0.7501 and 0.7516 (005: 0.7514). Seed noise: sd 0.0008 → noise floor 0.0008; keep threshold
dJ > 0.0015 (program.md) with bootstrap p ≤ 0.10. Paired p vs 005: 0.79 and 0.46 (as expected for noise).

## Run 008 — drop the MiniLM second reranker — discard — J 0.7488 (dJ −0.0025, p 0.82)
Hypothesis: MiniLM adds nothing (linear weight 0 in v6), so removing it simplifies reproduction (its
training settings are unrecorded). Result: J −0.25%p (real −0.3, seen −0.2, unseen +0.4; real queries
won/lost 34/40); larger than the noise floor, so the simplification rule does not apply. In the GBDT the
second reranker's scores carry information the linear stage could not use. Decision: keep MiniLM;
reproduce.sh retrains it with the recorded v3 settings (approximation of v3b, documented).

## Run 009 — TextMatcher features — discard — J 0.7523 (dJ +0.0009, p 0.34)
Hypothesis: explicit evidence (title/text IDF overlap, brand, numbers, colours, gaps) separates
same-category look-alikes. Result: tune CV +0.38%p but holdout only +0.09%p; real R@10 unchanged
(won/lost 23/23); R@1 0.388→0.398 and R@3 0.552→0.562 improved, R@10–R@50 flat. Interpretation: the
lexical evidence is largely already in BM25/char channels and the reranker; it sharpens the very top
but does not move golds across the top-10 boundary. Lesson: lexical attribute features are not where
the remaining loss is; the 11–30 band needs a stronger cross-encoder signal (→ run 010).
