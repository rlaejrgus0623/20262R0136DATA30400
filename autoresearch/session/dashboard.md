# Autoresearch dashboard

Updated 2026-12-11 09:14 UTC. Worker: stopped by request, uptime 7.697 h.
Best valid run (raw J, before keep/discard rules): 025 J=0.7605

| run | commit | status | J | real | seen | unseen | dJ vs ref | p(not better) | min | hypothesis |
|---|---|---|---|---|---|---|---|---|---|---|
| 001 | 992f2c77 | crash |  |  |  |  |  |  | 0 | baseline: v10 configuration through the harness (depth 100, gbdt_bag+x, seen 10); first ru |
| 002 | 992f2c77 | crash |  |  |  |  |  |  | 0 | noise calibration: final-stage seed 43 |
| 003 | 992f2c77 | crash |  |  |  |  |  |  | 0 | noise calibration: final-stage seed 44 |
| 004 | 9c04eca8 | crash |  |  |  |  |  |  | 0 | simplification: drop the MiniLM second reranker (settings unrecorded); keep if |dJ| within |
| 005 | 6b7c2f2e | ok | 0.7514 | 0.7440 | 0.7600 | 0.6485 |  |  | 266 | baseline: v10 configuration through the harness; first run computes all caches (new AWS ac |
| 006 | 6b7c2f2e | ok | 0.7501 | 0.7425 | 0.7590 | 0.6510 | -0.0013 | 0.7865 | 18 | noise calibration: final-stage seed 43 |
| 007 | 6b7c2f2e | ok | 0.7516 | 0.7435 | 0.7610 | 0.6490 | +0.0002 | 0.4550 | 17 | noise calibration: final-stage seed 44 |
| 008 | 0a0e574c | ok | 0.7488 | 0.7410 | 0.7580 | 0.6525 | -0.0025 | 0.8180 | 16 | simplification: drop the MiniLM second reranker (settings unrecorded); keep if |dJ| within |
| 009 | d7b92212 | ok | 0.7523 | 0.7440 | 0.7620 | 0.6455 | +0.0009 | 0.3440 | 19 | family A: TextMatcher features in the final stage (title/text overlap, brand, numbers, col |
| 010 | 9fa39149 | ok | 0.7563 | 0.7505 | 0.7630 | 0.6500 | +0.0049 | 0.0440 | 257 | family C: second-pass reranker (v4 continued 1 epoch on fit, same-category hard negatives  |
| 011 | 2498ee55 | ok | 0.7556 | 0.7510 | 0.7610 | 0.6530 | +0.0055 | 0.0225 | 17 | confirmation: incumbent (second-pass reranker) with stage seed 43, paired vs baseline seed |
| 012 | 2498ee55 | ok | 0.7584 | 0.7545 | 0.7630 | 0.6505 | +0.0022 | 0.1960 | 19 | combine: incumbent + TextMatcher features (009 sharpened R@1-R@3) |
| 013 | 2498ee55 | ok | 0.7557 | 0.7525 | 0.7595 | 0.6585 | -0.0005 | 0.5740 | 83 | variant: second-pass reranker scores the top-50 instead of top-30 (gold in ranks 31-50: 3. |
| 014 |  | stopped |  |  |  |  |  |  | 0 | end of batch 3: stop the worker so the idle instance can shut down |
| 015 | d5c06acc | ok | 0.7591 | 0.7520 | 0.7675 | 0.6510 | +0.0035 | 0.0670 | 26 | confirmation: incumbent + TextMatcher with stage seed 43 vs 011 (012 was +0.0022, p 0.20) |
| 016 | d5c06acc | ok | 0.7549 | 0.7485 | 0.7625 | 0.6515 | -0.0013 | 0.7745 | 29 | family A: 15 bagged final-stage models instead of 5 (variance reduction) |
| 017 | 7b35bf99 | ok | 0.7537 | 0.7480 | 0.7605 | 0.6495 | -0.0047 | 0.9815 | 25 | TextMatcher2 (best single review overlap, bigrams, per-field, model tokens) on top of incu |
| 018 | 7b35bf99 | ok | 0.7548 | 0.7490 | 0.7615 | 0.6505 | -0.0044 | 0.9815 | 25 | seed-43 pair of 017: TextMatcher+TextMatcher2 vs 015 (TextMatcher, seed 43) |
| 019 | d1453ae9 | ok | 0.7584 | 0.7545 | 0.7630 | 0.6505 | +0.0000 | 1.0000 | 269 | test-only: second-pass reranker retrained on all labelled queries from reranker_full; hold |
| 020 | 349057b4 | ok | 0.7580 | 0.7460 | 0.7720 | 0.6450 | -0.0005 | 0.5905 | 19 | final stage regularised (15 leaves, min leaf 200, l2 5, 50% features) vs 012: 017 suggeste |
| 021 | 349057b4 | ok | 0.7546 | 0.7415 | 0.7700 | 0.6450 | -0.0038 | 0.9480 | 22 | final stage slower learning (lr 0.025, 500 trees, 15 leaves, min leaf 100) vs 012 |
| 022 | 349057b4 | ok | 0.7569 | 0.7500 | 0.7650 | 0.6505 | -0.0015 | 0.7610 | 48 | second MiniLM second-pass reranker (same recipe from outputs_v3b) as extra final-stage fea |
| 023 |  | stopped |  |  |  |  |  |  | 0 | end of batch 7 |
| 024 | d44b50f2 | ok | 0.7588 | 0.7505 | 0.7685 | 0.6515 | +0.0004 | 0.4295 | 261 | second pass continued one more epoch (round 2, fresh same-category negatives) vs 012 |
| 025 | d44b50f2 | ok | 0.7605 | 0.7550 | 0.7670 | 0.6510 | +0.0014 | 0.2725 | 19 | seed-43 pair of 024 vs 015 |
| 026 | c0b53665 | ok | 0.7566 | 0.7485 | 0.7660 | 0.6515 | -0.0019 | 0.7965 | 180 | per-review cross-encoder (one review vs product, full 128-token budget per review; max/mea |
| 027 |  | stopped |  |  |  |  |  |  | 0 | end of batch 8 |

Decisions (keep/discard) and analysis: worklog.md. Metric definitions: ../program.md.
