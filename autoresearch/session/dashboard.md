# Autoresearch dashboard

Updated 2026-12-09 15:09 UTC. Worker: idle, uptime 9.902 h.
Best valid run (raw J, before keep/discard rules): 010 J=0.7563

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

Decisions (keep/discard) and analysis: worklog.md. Metric definitions: ../program.md.
