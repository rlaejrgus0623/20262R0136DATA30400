#!/usr/bin/env bash
# v10: rerank deeper (50 -> 100 candidates) and widen the learned final stage; every choice on tune.
#
#   bash run_v10.sh <STUDENT_ID> [DATA_DIR]
#   DEPTH=75 bash run_v10.sh <STUDENT_ID>           # shallower if the reranker is too slow
#   VARIANTS=gbdt,gbdt_bag bash run_v10.sh <ID>     # fewer final-stage variants
#
# v9 leaves ~14%p of Kaggle Recall@10 on queries whose gold is not a training product (holdout 0.741)
# against ~3%p on the others. Two things aimed at that, no neural training:
#   depth     the reranker and the learned final stage see the top 100 fused candidates instead of 50.
#             A gold ranked 51-100 by the fused score (~5% of queries in the v2 analysis) can never be
#             found at depth 50. Reranker scores of v9 are reused (outputs_v9/ce), so only the new
#             pairs are scored.
#   variants  the learned final stage is compared as a grid: depth (50, 100) x model
#               gbdt          v7-v9 (pointwise gradient-boosted trees)
#               gbdt_bag      5 models on 80% of queries / 80% of features each, averaged
#               lgb_rank      LightGBM LambdaMART (learns the order within a query; pip install lightgbm)
#               +x            extra features relative to the query's candidates: gap to the best
#                             candidate, rank under each main score, top-10 agreement between scores
#             Each configuration gets 5-fold CV J on tune; the baseline (depth 50, gbdt) reproduces
#             v9. Another one is chosen only if its tune(CV) J is >= 0.3%p higher. Holdout J and
#             queries won/lost against the baseline (sign test) are logged for every configuration
#             but never used to choose. Per-query hits: outputs_v10/stage_hits.npz.
# Output: outputs_v10/<ID>_final.csv (chosen configuration), ablation_stage_baseline.csv (baseline)
# when another configuration was chosen. Reranker caches keep every scored pair, so a rerun (e.g.
# with other VARIANTS) only takes ~20-30 minutes.
set -euo pipefail

STUDENT_ID=${1:?usage: bash run_v10.sh STUDENT_ID [DATA_DIR]}
DATA=${2:-data}
DEPTH=${DEPTH:-100}
STAGE_DEPTHS=${STAGE_DEPTHS:-50,$DEPTH}
VARIANTS=${VARIANTS:-gbdt,gbdt_bag,lgb_rank,gbdt+x,gbdt_bag+x,lgb_rank+x}
SRC=${SRC:-outputs_v9}
OUT=${OUT:-outputs_v10}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

for d in outputs_v2/finetuned_model outputs_v4/reranker outputs_v5/reranker_full "$SRC/ce"; do
  [ -d "$d" ] || { echo "missing $d"; exit 1; }
done
if [[ "$VARIANTS" == *lgb_rank* ]] && ! python -c "import lightgbm" 2>/dev/null; then
  echo "lightgbm is not installed: the lgb_rank variants will be skipped (pip install lightgbm to include them)"
fi
FULL=$(python -c "import json; print(json.load(open('outputs_v2/metrics.json'))['final_model'])")
EXTRA=()
for d in outputs_v3b/reranker outputs_v3/reranker; do
  if [ -d "$d" ]; then EXTRA=(--rerank-extra "$d"); break; fi
done
echo "bi-encoder: $FULL; second reranker: ${EXTRA[1]:-none}; depth $DEPTH; stage depths $STAGE_DEPTHS; variants $VARIANTS"

mkdir -p "$OUT"
# reuse the reranker scores, test encodings and candidate pools of $SRC (same models and channels)
for d in "$SRC"/ce "$SRC"/cache "$SRC"/pools_test_*; do
  [ -d "$d" ] && cp -rn "$d" "$OUT"/ 2>/dev/null || true
done

nice -n 10 python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
  --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
  --neighbor --meta --era-knn --stage-model gbdt --seen-candidates 10 \
  --rerank --rerank-model outputs_v4/reranker --rerank-epochs 0 --rerank-bf16 --rerank-depth "$DEPTH" \
  --rerank-test-model outputs_v5/reranker_full ${EXTRA[@]+"${EXTRA[@]}"} --rerank-weights \
  --stage-depths "$STAGE_DEPTHS" --stage-variants "$VARIANTS" \
  --cache-dir outputs_e5/cache --output "$OUT" > run_v10.log 2>&1

echo "Done: $OUT/${STUDENT_ID}_final.csv"
grep -E "Gold within the top|Gold within the final|Final-stage config|holdout, depth|configuration chosen|Learned final stage|Test final stage|Final ranking|Done" run_v10.log || true
COMPARE=()
[ -f "$SRC/${STUDENT_ID}_final.csv" ] && COMPARE=(--compare "$SRC/${STUDENT_ID}_final.csv")
python check_submission.py "$OUT/${STUDENT_ID}_final.csv" --data "$DATA" ${COMPARE[@]+"${COMPARE[@]}"}
