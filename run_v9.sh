#!/usr/bin/env bash
# v9: v8 without its validation shortcut.
#
#   bash run_v9.sh <STUDENT_ID> [DATA_DIR]
#
# v8 gained 2%p in validation but lost 0.2%p on Kaggle. Real queries (5 reviews) all had unseen
# gold and proxy queries (3 reviews) all had known gold, and v8 gave the learned stage the spread
# of a query's review years, which depends on the number of reviews: it could tell the cases apart
# by length. v9 drops that input and adds the same proxy queries with nothing known about their
# gold (weight: half of the unseen share), so 3-review queries of both kinds are seen in training.
# Reuses the reranker scores saved by v8 (outputs_v8/ce): ~20 minutes.
#
# v8 description:
#   - every proxy query (not only 46%) is a "gold has known reviews" example: 2,000 instead of ~920,
#     at no cost (same candidates, reranker scores already saved)
#   - review-statistic matching passed per statistic (time, helpful votes, rating, verified) and
#     the query's own review spread, besides the combined meta_seen score
#   - candidates: the 50 of the fused ranking + the top 10 of the fused ranking with meta_seen
#     (a training-product gold outside the 50 can now be found); only these new pairs are scored
# Reuses the reranker scores saved by v6/v7 (outputs_v7/ce): ~50 minutes.
#
# v7 description:
# Reuses the reranker scores saved by v6 (outputs_v6/ce): only pairs that were never scored are
# scored again.
#   gbdt       the final stage becomes gradient-boosted trees over the stage features plus context
#              (is the candidate a training product, reranker rank, best meta_seen match in the
#              query). Trained and judged on J = 0.54 x R@10(real queries, gold never a training
#              product) + 0.46 x R@10(proxy queries whose gold has known reviews); used only if its
#              5-fold tune J beats the v6 linear final stage by >= 0.5%p; holdout J is reported.
#   era_knn    second era estimate: review years of the most similar labelled products in the
#              bi-encoder's product space (final stage only, so the candidates do not change).
#
# v6 description:
# Needs outputs_v2/ (bi-encoders), outputs_v4/reranker (ELECTRA trained on fit, for tune/holdout)
# and outputs_v5/reranker_full (ELECTRA trained on all labelled data, for test).
#   era        product text -> the years it was reviewed; compared with the query's review years.
#              For every product; weight tuned on tune, judged on holdout.
#   meta_seen  for training products: their own reviews vs the query's reviews in time, helpful
#              votes, rating and verified share. Weight tuned on the proxy split (3 query reviews,
#              46% of gold products with 2 known reviews), judged on the proxy holdout.
#   final      a weight per channel and per reranker (ELECTRA, plus the v3b/v3 MiniLM if found)
#   stage      instead of z(reranker) + lambda * z(fused); kept only if it gains >= 0.5%p on tune.
set -euo pipefail

STUDENT_ID=${1:?usage: bash run_v9.sh STUDENT_ID [DATA_DIR]}
DATA=${2:-data}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

for d in outputs_v2/finetuned_model outputs_v4/reranker outputs_v5/reranker_full outputs_v8/ce; do
  [ -d "$d" ] || { echo "missing $d"; exit 1; }
done
FULL=$(python -c "import json; print(json.load(open('outputs_v2/metrics.json'))['final_model'])")
EXTRA=()
for d in outputs_v3b/reranker outputs_v3/reranker; do
  if [ -d "$d" ]; then EXTRA=(--rerank-extra "$d"); break; fi
done
echo "bi-encoder: $FULL; second reranker: ${EXTRA[1]:-none}"

mkdir -p outputs_v9
# reuse v8's reranker scores, test encodings and candidate pools
for d in outputs_v8/ce outputs_v8/cache outputs_v8/pools_test_*; do
  [ -d "$d" ] && cp -rn "$d" outputs_v9/ 2>/dev/null || true
done

nice -n 10 python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
  --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
  --neighbor --meta --era-knn --stage-model gbdt --seen-candidates 10 \
  --rerank --rerank-model outputs_v4/reranker --rerank-epochs 0 --rerank-bf16 \
  --rerank-test-model outputs_v5/reranker_full ${EXTRA[@]+"${EXTRA[@]}"} --rerank-weights \
  --cache-dir outputs_e5/cache --output outputs_v9 > run_v9.log 2>&1

echo "Done: outputs_v9/${STUDENT_ID}_final.csv"
grep -E "Era model|Era from|Era channel|Holdout Recall|Training-product channels|Reranker epoch 0|Final-stage weights|Reranker: tune|Gold within the final|Learned final stage|Final ranking|Done" run_v9.log || true
