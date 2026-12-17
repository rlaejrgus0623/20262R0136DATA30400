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

## Run 010 — second-pass reranker — KEEP — J 0.7563 (dJ +0.0049, p 0.044)
Hypothesis: the first reranker never saw the system's actual confusions; continuing it on fit queries
with same-predicted-category hard negatives (bi-encoder top-50, same category first; group 16, 1 epoch,
lr 1e-5) and scoring only the top-30 gives the final stage a sharper signal in the 11–30 band.
Result: real R@10 0.7440 → 0.7505 (+0.65%p; queries won/lost 40/27, sign p 0.14), seen +0.3, unseen +0.15
(no shortcut signature). R@20 0.839 → 0.832 and R@1 0.388 → 0.385: the new signal reorders the top-10
boundary rather than the very top. Short-review quartile 0.688 → 0.698.
Caution: tune CV J did not move (0.7507 → 0.7497) while holdout improved; confirm with stage seeds
(run 011) before building on it. Cost: training 143 min (longer than the 60 min estimate), total 257 min.
Model and scores are cached (key in pool cache), so final-stage-only follow-ups are cheap.
Decision: keep (rule satisfied); --rerank2 becomes the default in exp/run.sh.

## Run 011 — confirmation of 010 with stage seed 43 — J 0.7556 vs 006 (baseline seed 43): dJ +0.0055, p 0.022
Real +0.85%p (won/lost 38/21, sign p 0.036). The second-pass gain holds under a different final-stage seed
(010: +0.49%p, p 0.044) → the 010 improvement is real, not seed luck. (Logged as a confirmation, not a
new incumbent.)

## Run 012 — incumbent + TextMatcher — discard for now — J 0.7584 (dJ +0.0022 vs 010, p 0.20)
Real 0.7505 → 0.7545 (won/lost 29/21), seen flat; R@1 0.385 → 0.400 again (as in 009). Two weak positives
(009: +0.09%p alone, 012: +0.22%p on top of the second pass). Above 0.0015 but the bootstrap p (0.20) fails
the rule → confirm with stage seed 43 (vs 011) before adopting.

## Run 013 — second pass on the top-50 — discard — J 0.7557 (dJ −0.0005)
Ranks 31–50 hold only 3.9% of real golds; scoring them added noise (seen −0.35, unseen +0.85) and cost
83 min. The top-30 cut-off stays.

## Kaggle check (user submission, 2026-12-10) — run 010: public 0.83976 (v10: 0.83805, +0.17%p)
Same direction as the holdout (+0.49%p J, real +0.65%p) but smaller; the public half has ~10k queries, so
+0.17%p is within about one standard error. No contradiction → 010 stays the incumbent and the current
best submission candidate.

## Kaggle check — run 012 (incumbent + TextMatcher): public 0.84268 (+0.29%p vs 010, +0.46%p vs v10)
Holdout favoured 012 too (J 0.7584 vs 0.7563, real +0.40%p) but with p 0.20. Two independent signals now
agree (holdout and one leaderboard comparison of two candidates). Adoption still follows the protocol:
run 015 (same change, stage seed 43, vs 011) decides; 012 is the best submission candidate meanwhile.

## Batches 5-6 queued behind batch 4 (no restart needed; stop moved to 020)
- 017/018: `--stage-text --stage-text2` (TextMatcher2: best single review's IDF overlap with title/text, word bigrams,
  features/description field overlap, alphanumeric model tokens, gaps) vs 012 (seed 42) and vs 015 (seed 43).
  Hypothesis: 012's gain came from exact-word evidence; one precise review / phrase / model number can separate
  look-alikes that the averaged overlap blurs.
- 019: `--stage-text --rerank2-full`: test-only second-pass reranker retrained on all 20k labelled queries from
  reranker_full (as the bi-encoder and first reranker already do for test). Holdout must equal 012 exactly (sanity);
  benefit only measurable on Kaggle. Model + test scores are cached, so later stage configs reuse them.
- Refactor of r2 training into train_reranker2(): same fingerprint inputs -> validation model reused; synthetic
  outputs byte-identical.

## Batch 4 results
- **015 KEEP** (TextMatcher confirmation, stage seed 43, vs 011 = same seed without it): J 0.7591, dJ +0.0035,
  p 0.067, real +0.0010, seen +0.0065, R@1 real 0.4025 (vs 0.385). With 012 (+0.0022 at seed 42) and Kaggle
  (012 public 0.84268 vs 010 0.83976, +0.29%p) three independent estimates agree. --stage-text is now the
  exp/run.sh default; incumbent = 012 configuration (J 0.7584 at seed 42).
  Why it works: the reranker sees 256 tokens of 5 concatenated reviews and smooths exact evidence; explicit
  IDF word/number/colour/brand agreement separates same-category look-alikes (mostly visible in R@1 and seen).
- **016 discard** (15 bags instead of 5, vs 010): dJ -0.0013, inside noise. Variance of the final stage is not
  the bottleneck; more bags add no signal. Do not revisit bagging width.
- Note for 017/018: they pass --stage-text explicitly, so they are unaffected by the default change.

## 017 discard: TextMatcher2 on top of TextMatcher (seed 42, vs 012)
J 0.7537, dJ -0.0047 (p 0.98), real 0.7480 (won 12 / lost 25, sign p 0.047), tune CV J also lower (0.7536).
R@1 unchanged (0.403). Why: the 9 new features are mostly re-expressions of TextMatcher's overlap signals; the
final stage learns from only ~2,000 tune queries (x2 proxy parts), so 9 correlated extra columns add variance and
over-fit the GBDT instead of adding signal. Lesson: the final stage is sample-limited — new features must carry
information the existing ones do not (e.g. a different model), not finer slicing of the same lexical evidence.
018 (seed-43 pair) will confirm; unless it reverses strongly, TextMatcher2 is dropped.

## 018 confirms 017: TextMatcher2 dropped (seed 43: dJ -0.0044 vs 015, real 14 won / 20 lost)
Both seeds about -0.45 points: the extra lexical columns over-fit the sample-limited final stage.

## Batch 7 queued after 019 (stop moved to 023)
- 020 gbdt_bag_reg+x (15 leaves, min leaf 200, l2 5, 50% features per split), 021 gbdt_bag_slow+x (lr 0.025,
  500 trees, 15 leaves, min leaf 100): if the stage is sample-limited, stronger regularisation may gain on its own
  (and would then allow richer features).
- 022 --rerank2b: same second-pass recipe trained from the MiniLM reranker (outputs_v3b) -> a second, different
  model of the look-alike decision (new information, per the 017 lesson). MiniLM is ~4x cheaper than ELECTRA.

## Kaggle check — 019 (--rerank2-full, test only): public 0.84016 vs 012 0.84268 (-0.25 pt) -> rejected
The all-data second pass (started from reranker_full, trained on 20k queries) made test predictions worse.
Likely mechanism: the final stage learned its r2 feature mapping (gap / z / rank shapes) from the fit-trained r2
started from the fit reranker; a differently initialised, more confident model shifts those distributions at
test time, and the gain from 25% more data is smaller than the mismatch. Lesson: for learned stacking features,
keep the test-time model the same one whose scores the final stage was trained on. Kaggle final stays 012.

## 021 discard: slower/smaller-tree final stage (lr 0.025, 500 trees, 15 leaves, min leaf 100)
J 0.7546 (dJ -0.0038), real 0.7415 (-1.3 pt), seen +0.7 pt. Same pattern as 020: smaller trees lose the
real-query interactions and lean on the seen-product features. With 020 this closes the final-stage capacity
question: the incumbent's capacity (31 leaves, min leaf 50, lr 0.05, 300 trees) is the right side of the trade-off.

## 022 discard: MiniLM second pass (--rerank2b)
J 0.7569 (dJ -0.0015), real 0.7500 (10 won / 19 lost), R@1 0.397. Training took 18 min. The MiniLM second
pass is weaker than the ELECTRA one and mostly re-states it, so 4 more columns again cost more than they add.

## Where we stand after batches 4-7 (12 runs)
Kept: 010 (ELECTRA second pass), 012/015 (TextMatcher). Every other change at the final stage lost: more bags,
more lexical columns, stronger or weaker capacity, a second (weaker) second pass, a test-only all-data second pass
(Kaggle -0.25). The final stage is saturated on its ~2,000 tune queries; the only lever that clearly paid was a
*better ranking model* (the second pass). Next: make the second pass itself stronger -> 024 continues it for one
more epoch (--rerank2-more 1, new same-category negatives mined the same way), 025 is its seed-43 pair.

## 024/025 discard: second pass, one more epoch (--rerank2-more 1)
Seed 42: J 0.7588, dJ +0.0004 (p 0.43), real -0.4 pt (14/22). Seed 43: J 0.7605, dJ +0.0014 (p 0.27), real +0.3 pt
(23/17). Mean +0.0009: inside noise and below the 0.0015 rule; R@1 unchanged (0.397); round 2 cost 144 min.
Why: the second pass already learned what same-category bi-encoder negatives can teach in one epoch; another pass
on the same negatives mostly sharpens scores without changing the order. More of the same recipe is saturated;
the next gain has to come from a different input view -> 026 (per-review cross-encoder) is running.

## 026 discard: per-review cross-encoder (late fusion)
J 0.7566 (dJ -0.0019, p 0.80), real 0.7485 (11 won / 23 lost, sign p 0.058), seen +0.3 pt, R@1 real 0.399,
shortest-review quartile 0.682 (vs 0.698 for 015). Training 84 min, total 180 min.
Why: a single review is usually too vague to separate same-category look-alikes on its own; the concatenated
input lets the reranker combine weak clues across reviews, which is exactly what late fusion throws away. The
literature gain (reviewed-item retrieval) is for ranking items by many reviews per item, not for identifying one
product from a handful of short reviews.

## Research stopped (decision, 2026-12-11)
18 runs since 010/012 produced no further holdout or Kaggle gain; ~7 h AWS remain and reproducibility is required
for any Kaggle credit. Final configuration = 012 (exp/run.sh default: v10 + --rerank2 + --stage-text),
holdout J 0.7584 (seed 42) / 0.7591 (seed 43), Kaggle public 0.84268. Remaining AWS goes to the reproducibility
package (reproduce.sh + models on Google Drive + one verification run) and report numbers.

## Batch 9 (option B, user-approved last experiment): 028/029 queued
Hypothesis: r2 negatives come from the bi-encoder top-50 (same predicted category first), which differ from the products the
reranker itself confuses. 028 scores the bi-encoder top-20 non-gold products of every fit query with the first reranker
(~320k pairs, ~40 min on L4, cached under ce/r2neg_*) and puts its top-8 first, then the same-category dense negatives.
Replaces r2 (no new final-stage column). 029 = seed-43 pair vs 015. If not kept -> finalize 012 (no more experiments).
Synthetic: default path byte-identical to 8058359; mix path runs end to end.

## Reproducibility check (2026-12-11): PASSED
`MODELS_ONLY=1 REUSE_CACHE=ar/cache bash reproduce.sh` on a fresh clone of autoresearch/dec08 (617af71): exit 0, output
byte-identical to ar/runs/012/test_final.csv (pushed to branch ar/final). outputs_r2 zipped and downloaded by the user.

## Batch 9 result: option B DISCARDED -> research finished, final = 012
028 (seed 42) J 0.7548 (dJ -0.0037 vs 012, p_not_better 0.95; real -0.55 pt, won 13 / lost 24); 029 (seed 43) J 0.7561
(dJ -0.0030 vs 015; real -0.35 pt). Both seeds worse. r2 training took 181 min (pool scoring + harder groups).
Why: the first reranker's own top-scored non-gold products on its *training* (fit) queries include near-duplicates /
false negatives (variants of the gold); pushing them down teaches r2 to separate products the labels cannot separate,
which costs real queries. The bi-encoder same-category negatives were the better-calibrated hard set.
Final configuration: 012 (holdout J 0.7584, Kaggle public 0.84268), reproduced byte-identically by reproduce.sh.

## Batch 10: seen-review rare-word features (--stage-seenrev) KEPT — largest gain since v10
031 (seed 42) J 0.7701 vs 012 0.7584 (dJ +0.0117, p_not_better 0.000): real 0.7545 -> 0.7680 (won 31 / lost 4),
seen +0.95 pt, unseen -0.05 pt. 032 (seed 43) J 0.7708 vs 015 0.7591 (dJ +0.0117): real +1.65 pt (37/4), seen +0.6 pt,
unseen -0.4 pt. Both seeds, same size.
Why it works: real queries' gold is never a training product, and earlier analysis showed ~half of wrong top-1 picks
were training products. Their own buyers' reviews now testify whether the query describes them: a training product
whose reviews share no rare words with the query is demoted (real +1.4-1.7 pt); one whose reviews do share them is
promoted (seen +0.6-1.0 pt). Leakage guards: references are exactly the last 2 reviews for every product (the proxy
gold has 2), query and reference reviews are disjoint, features are shares (3- vs 5-review queries look alike),
IDF from fit reviews only. Next: Kaggle check of ar/runs/031/test_final.csv, then reproduce.sh re-check.

## Kaggle REFUTES 031/032: public 0.83664 / 0.83744 vs 012 0.84268 (-0.6 / -0.5 pt) -> discarded, final stays 012
Validation +1.17 pt was a review-count shortcut (flagged in review before the Kaggle result): the final stage trains on
real queries (5 reviews, gold never a training product) and proxy queries (3 reviews, gold seen or unseen). seenrev
features are computed over all query reviews, so their values differ by review count (overlap share in fifths vs
thirds; max/mean over 5 vs 3 reviews). The model could detect 5-review queries and learn "in 5-review queries,
training-product candidates are wrong" -> real +1.35-1.65 pt on validation, but every test query has 5 reviews and
~46% have a training-product gold, so test drops. Tell-tale in the numbers: the count-matched metric
J_proxy = 0.54*R(unseen proxy) + 0.46*R(seen proxy), which compares 3-review queries only, moved only +0.42 / +0.06 pt
(unseen proxy -0.05 / -0.4 pt) while real jumped. Rule from now on: any feature that touches training-product
candidates must be computed from the same number of reviews for every query, and is judged on J_proxy as well as J.
Next: variant B (--stage-seenrev-qrev 3: features from the first 3 reviews of every query).

## Batch 12 plan (2026-12-15): seenrev mismatch diagnosis
- 034 diag (exp/diag.sh): 012/015/031/032 prediction comparison on test + holdout parts; review-count AUC from seenrev features only (controlled = same queries and candidates in 5- and 3-review form; pipeline = each form with its own candidates).
- 035 A (--stage-seenrev-nofrac), 036 B (--stage-seenrev-qrev 3), 037 C (B + nofrac), all seed 42 vs 012. Report J and J_proxy = 0.54*unseen + 0.46*seen.
- Test top-1 training-product share (012: 0.56) is a distribution-shift diagnostic only, not an acceptance criterion (user instruction).
- 038 query-subsampling ensemble (--stage-seenrev-qrev 3 --stage-seenrev-qens 10): seenrev recomputed for each of the 10 3-review subsets of every 5-review query, every other feature fixed, final-stage raw scores averaged (score averaging, not feature averaging); trained as B. CPU only, no new GPU inference (all reranker scores come from the caches). Runs only if B looks promising; otherwise removed from the queue before it starts.

## 034 diagnosis result (seenrev, 031/032 vs 012; 015 = seed noise)
- 5-review parts (real holdout, test): 031 pushes training products down. top-10 train share real 0.341 -> 0.280, test 0.370 -> 0.306; training products dropped from top 10 per query 0.82 (real) / 0.84 (test) vs 0.14 / 0.11 for 015; mean rank shift of 012's training products +1.2 (015: +0.05); top-1 switched train -> other 9.1% (real) / 10.6% (test) vs ~1% for 015.
- 3-review parts (seen, unseen proxy): the opposite, training products slightly up (top-10 train share +0.01, top-1 +0.5..1.6 pt).
- Real holdout gold is never a training product, so demoting training products on 5-review queries is free J there; test has ~46% training golds -> Kaggle -0.56 pt. Seen gold top-10 only +1.0 pt (0.763 -> 0.773).
- Review-count AUC from seenrev features only (query-grouped 5-fold CV): all 0.913, frac 0.890, no_frac 0.759, max 0.558, mean 0.560; controlled ~= pipeline (0.913 vs 0.914), so candidate composition is not the cause. Any-match share 0.72 (5 reviews) vs 0.63 (3 reviews).
- Conclusion: A (drop frac) leaves AUC 0.76 -> not a fix. B/C (same 3 reviews for every query) remove the review-count signal by construction. General lesson: in this validation design, any feature whose distribution depends on the number of query reviews is a shortcut to "gold is not a training product".

## 035/036 result: the 031 gain was entirely the review-count shortcut
| run | J | real | seen | unseen | J_proxy | test top-1 train |
|---|---|---|---|---|---|---|
| 012 | 0.7584 | 0.7545 | 0.7630 | 0.6505 | 0.70225 | 0.5605 |
| 035 A (no frac) | 0.7594 | 0.7525 | 0.7675 | 0.6525 | 0.70540 | 0.5509 |
| 036 B (3 reviews) | 0.7584 | 0.7515 | 0.7665 | 0.6490 | 0.70305 | 0.5612 |
- B removes the shortcut by construction and leaves dJ 0.0000 (p=0.50), J_proxy +0.08 pt (seed noise ~0.3 pt). A keeps part of the shortcut (AUC 0.76) and moves test top-1 train share by -1 pt.
- 038 (subset score ensemble over B) dropped from the queue: B shows no signal to average, and the ensemble only changes 5-review queries, whose holdout golds are never training products, so its intended benefit (training-product golds in 5-review queries) cannot be measured on holdout at all; at most ~ the seen gain of B (+0.35 pt seen, ~+0.16 pt J-equivalent), within noise.
- 037 C (3 reviews + no share): J 0.7599 (+0.15 pt, p=0.25), J_proxy 0.70459 (+0.23 pt), test top-1 train 0.559. Same as B within noise; not adopted. seenrev direction closed, 012 remains final. AWS used this batch ~1.2 h.

## 043 — DeBERTa-v3-base second-pass profile (L4, group 8, batch 4, lr 2e-5, 150 steps)
- Training: 16.6 pairs/s with grad checkpointing (peak 5.6 GB); checkpointing off -> OOM on 22 GB. ELECTRA same setup: 29.4 pairs/s.
- Loss: flat at chance (2.079 -> 2.071..2.087) over 150 steps (lr still in warmup, 7.5e-6 at step 150). ELECTRA starts at 1.24 (already a reranker). No evidence of learning yet.
- Estimates (full run, 4000 steps, top-30 over 955,740 inference pairs): train 128 min + inference 192 min (83 pairs/s) = ~5.3 h + overhead.
- AWS left ~4.3 h -> full run plus reproduction does not fit. Reduced variant (256 tokens, top-20) ~3 h with no margin.
- Recommendation to user: finalize 012; DeBERTa only as an explicit gamble.

## Batch 13 (045-047): cross-query post-processing (user-approved, CPU only)
- 045: 012 config + --dump-final-scores (every candidate's raw final-stage score: test final/tune/fold-mean models,
  tune OOF, holdout). Must reproduce 012 exactly (holdout preds + test CSV).
- 046: exp/pp_eval.py on 045's scores. A = soft dual softmax, B = confidence-aware competition (z - lambda * max other
  query's softmax prob). Grid tau {0.5,1,2} x alpha {.05,.1,.2,.4} / lambda {.25,.5,1,2}. Competition sets: one
  validation part + 0..20k test queries (seed 42 subsets), validation rows scored by the matching validation model.
  Selection on tune at full test competition (J, seen >= base - 0.5 pt); holdout only for the 2 selected + baseline.
  Writes preds/test CSV of the better method (baseline if none beats tune J).
- Synthetic checks: default byte-identical to 012; weight 0 -> identical top 10 and byte-identical CSV;
  competition penalty == brute force; retrieval --postproc reproduces the study's test CSV byte for byte.
- Kaggle public is NOT used to tune; at most one confirmation submission of the selected setting.

## Batch 13b (047): review-metadata memory + belief propagation (hints from a classmate's report, own implementation)
- joint.py: memory model on metadata only (date, log helpful, rating, verified): mean/median/pairwise/min distances,
  Gaussian-kernel log-likelihood, smoothed Bernoulli; HGB vs LR. Trained on tune seen proxies only (3 query vs 2 known
  reviews for gold AND competitors), never on 5-review real queries; 5-review queries/memories scored as the mean over
  paired 3/2-review subsets. Offset z + a (m - b), b an absolute log-odds level fixed on tune.
- bp_scores: sum-product BP on each query's top K, soft at-most-one per product (eps), optional null state, damping,
  log space, O(iters * N * K) with sorted reduceat; score u + beta * mu (beta 0 = original order, verified).
- exp/joint_eval.py: memory grid on tune (no competition), then dsm/comp/BP grids on memory-adjusted scores with the
  full test set as competition, chosen on tune J (seen guard); holdout for selected only; size sweep; duplicate-gold
  robustness (unseen twins of 10% / 25% of real queries); review-count probe of m (5 vs 3 reviews, same pairs).
- `joint.py apply` reproduces the study's test CSV byte for byte (synthetic); no memory + no competition reproduces 012.

## Results batch 13 (045-047) — holdout, full test set as competition
- 045: dump run, identical to 012 (J 0.7584; test CSV byte-identical).
- 046 (dsm tau 2, alpha 0.4 on raw scores): J 0.7640 (+0.56, p 0.02); real 0.7525 (-0.2), seen 0.7775 (+1.45), unseen 0.6545.
- 047 (memory HGB a 0.5, b -3.395 + BP K50 T2 iters16 damping .5 eps 0 null 0 beta .5): J 0.7762 (+1.78, p<0.001),
  real 0.7530 (-0.15, +42/-45), seen 0.8035 (+4.05, +99/-18), unseen 0.6550 (+0.45); J_proxy 0.7233 vs 0.7023.
  Ablations: memory only J 0.7669 (real -1.2, seen +3.25, unseen -1.05); BP only (raw) J 0.7708 (real +0.85,
  seen +1.7, unseen +1.5). Memory pair AUC (tune OOF): HGB 0.787, LR 0.778, days-only 0.738.
  Review-count probe on m: AUC 0.501 (HGB), 0.497 (LR) -> no shortcut. Duplicate twins 10/25%: real 0.754/0.753
  (memory-only 0.7425) -> robust. Gain grows with competition size (tune real 0.735 at n=0 -> 0.758 at 19,858).
  Test top-1 training share 0.56 -> 0.66 (diagnostic only).
- Prepared: configs/final_joint.json + reproduce.sh step 7 (joint.py apply). Pending: Kaggle check of 047, reproduction.

## Kaggle check — 047 (memory + BP): public 0.85728 vs 012 0.84268 (+1.46 pt). Single confirmation submission,
no setting chosen on it. Validation predicted +1.78 J; direction and size agree. Pending: reproduction (cell B).
