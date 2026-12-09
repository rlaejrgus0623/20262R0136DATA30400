# Autoresearch dashboard

Updated 2026-12-09 17:42 UTC. Worker: stopped by request, uptime 11.984 h.
Best valid run (raw J, before keep/discard rules): 012 J=0.7584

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

Decisions (keep/discard) and analysis: worklog.md. Metric definitions: ../program.md.
