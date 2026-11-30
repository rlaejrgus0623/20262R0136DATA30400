#!/usr/bin/env bash
# v11: more training-product candidates in the learned final stage (10 -> 20), chosen on tune.
#
#   bash run_v11.sh <STUDENT_ID> [DATA_DIR]
#   KNOWN=5 bash run_v11.sh <STUDENT_ID>      # 5 new training-product candidates instead of 10
#
# v10's whole gain came from queries whose gold is a training product (holdout seen 0.7385 -> 0.7620,
# Kaggle +0.85%p) as wider candidates let the training-product match find more golds (seen
# candidate ceiling 0.839 -> 0.897). v11 pushes the same lever: after v10's 10 extras, KNOWN more
# training products (best under the fused ranking with the training-product channels) that are not
# candidates yet join the candidates, so every one of them is new. Only these pairs are scored
# (v10's reranker scores are reused from outputs_v10/ce): KNOWN per query and query type.
# The grid compares seen 10 (= v10 exactly: depth 100, gbdt_bag+x) with seen 10+KNOWN by 5-fold tune CV;
# holdout and queries won/lost are logged, outputs_v11/stage_hits.npz has the per-query hits.
# Output: outputs_v11/<ID>_final.csv, and ablation_stage_baseline.csv (= v10) if 10+KNOWN was chosen.
set -euo pipefail

STUDENT_ID=${1:?usage: bash run_v11.sh STUDENT_ID [DATA_DIR]}
DATA=${2:-data}
KNOWN=${KNOWN:-10}
SEEN=$((10 + KNOWN))
VARIANTS=${VARIANTS:-gbdt_bag+x}
SRC=${SRC:-outputs_v10}
OUT=${OUT:-outputs_v11}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

for d in outputs_v2/finetuned_model outputs_v4/reranker outputs_v5/reranker_full "$SRC/ce"; do
  [ -d "$d" ] || { echo "missing $d"; exit 1; }
done
FULL=$(python -c "import json; print(json.load(open('outputs_v2/metrics.json'))['final_model'])")
EXTRA=()
for d in outputs_v3b/reranker outputs_v3/reranker; do
  if [ -d "$d" ]; then EXTRA=(--rerank-extra "$d"); break; fi
done
echo "bi-encoder: $FULL; second reranker: ${EXTRA[1]:-none}; depth 100; training-product candidates 10 vs $SEEN; variants $VARIANTS"

mkdir -p "$OUT"
# reuse the reranker scores, test encodings and candidate pools of $SRC (same models and channels)
for d in "$SRC"/ce "$SRC"/cache "$SRC"/pools_test_*; do
  [ -d "$d" ] && cp -rn "$d" "$OUT"/ 2>/dev/null || true
done

nice -n 10 python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
  --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
  --neighbor --meta --era-knn --stage-model gbdt --seen-candidates 10 --seen-known-candidates "$KNOWN" \
  --rerank --rerank-model outputs_v4/reranker --rerank-epochs 0 --rerank-bf16 --rerank-depth 100 \
  --rerank-test-model outputs_v5/reranker_full ${EXTRA[@]+"${EXTRA[@]}"} --rerank-weights \
  --stage-depths 100 --stage-seen "10,$SEEN" --stage-variants "$VARIANTS" \
  --cache-dir outputs_e5/cache --output "$OUT" > run_v11.log 2>&1

echo "Done: $OUT/${STUDENT_ID}_final.csv"
grep -E "Gold within the final|Final-stage config|holdout, depth|configuration chosen|Learned final stage|Test final stage|Final ranking|Done" run_v11.log || true
COMPARE=()
[ -f "$SRC/${STUDENT_ID}_final.csv" ] && COMPARE=(--compare "$SRC/${STUDENT_ID}_final.csv")
python check_submission.py "$OUT/${STUDENT_ID}_final.csv" --data "$DATA" ${COMPARE[@]+"${COMPARE[@]}"}
