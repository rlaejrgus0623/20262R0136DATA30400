# Autoresearch session: maximise validation J (Recall@10) — run tag dec08

## Objective
Review-group → product matching (50k catalog). Maximise J on the locked holdout benchmark as the proxy for
the Kaggle private Recall@10. Start: v10 (Kaggle public 0.83805; holdout J 0.7523, real 0.744, seen 0.762).
Known losses (v10 analysis): real queries lose ~14%p of Kaggle Recall@10 vs ~3%p for seen queries; for real
holdout queries the gold is among the 100 candidates for 94% but in the top 10 for 74% → ranking, not
recall, is the main loss; most misses pick a same-leaf-category product.

## Metrics
Primary: J = 0.54·R@10(real) + 0.46·R@10(seen), direction higher (locked scorer, worker's pinned copy).
Secondary: R@10 real/seen/unseen, rank distribution of the gold (aux rank.*), real R@10 by review-length
quartile, paired dJ with bootstrap p and queries won/lost vs the incumbent.
Noise floor: to be measured with stage seeds 42/43/44 on the baseline (runs 001–003).

## Budget
maxRuns 60; research until 2026-12-15 23:59 KST and ≤ 20 h of AWS instance time (40 h total, the rest for
reproduction and the final run). Timeouts: tier A 45 min, B 150 min, C 360 min.

## How to run
Agent: commit → `python autoresearch/client.py submit --compare-to <id> --timeout <min> --note "..."` →
`client.py status/result`. Worker (SageMaker): `autoresearch/worker.py` from branch `ar/worker`, entry
`exp/run.sh` with AR_* paths; caches shared in `$AR_CACHE` (seeded from outputs_v10).

## Files in scope
retrieval.py, ranking.py, exp/*, new modules, run scripts, README (documentation of kept changes).

## Off limits
Locked (sha256 prefix at start): bench.py 41099797ac538db1, evaluate.py 7ba426c77f4233d4,
firewall.py c9c589751fe6f06c, worker.py 727c202186d03fce. Data files, split/proxy definition, J weights.
No review text to any LLM, no external data, no LLM API calls, no Kaggle submissions by the agent.

## Constraints
Validation models trained on fit only (tune for selection). Public pretrained models only after a
provenance check (no Amazon-product fine-tuning). Seeds fixed (random/numpy/torch/cuda = 42).

## What's been tried
(updated every few runs — see worklog.md for every run)
