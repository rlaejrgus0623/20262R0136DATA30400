#!/usr/bin/env bash
# v6: review metadata + a fuller final stage, with the existing models (no training).
#
#   bash run_v6.sh <STUDENT_ID> [DATA_DIR]
#
# Needs outputs_v2/ (bi-encoders), outputs_v4/reranker (ELECTRA trained on fit, for tune/holdout)
# and outputs_v5/reranker_full (ELECTRA trained on all labelled data, for test).
#   era        product text -> the years it was reviewed; compared with the query's review years.
#              For every product; weight tuned on tune, judged on holdout.
#   meta_seen  for training products: their own reviews vs the query's reviews in time, helpful
#              votes, rating and verified share. Weight tuned on the proxy split (3 query reviews,
#              46% of gold products with 2 known reviews), judged on the proxy holdout.
#   final      a weight per channel and per reranker (ELECTRA, plus the v3b/v3 MiniLM if found)
#   stage      instead of z(reranker) + lambda * z(fused); kept only if it gains >= 0.5%p on tune.
# Reranker scores are saved under outputs_v6/ce/, so an interrupted run resumes where it stopped.
set -euo pipefail

STUDENT_ID=${1:?usage: bash run_v6.sh STUDENT_ID [DATA_DIR]}
DATA=${2:-data}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

for d in outputs_v2/finetuned_model outputs_v4/reranker outputs_v5/reranker_full; do
  [ -d "$d" ] || { echo "missing $d"; exit 1; }
done
FULL=$(python -c "import json; print(json.load(open('outputs_v2/metrics.json'))['final_model'])")
EXTRA=()
for d in outputs_v3b/reranker outputs_v3/reranker; do
  if [ -d "$d" ]; then EXTRA=(--rerank-extra "$d"); break; fi
done
echo "bi-encoder: $FULL; second reranker: ${EXTRA[1]:-none}"

mkdir -p outputs_v6
# same bi-encoder as v5: reuse its test encodings and candidate pools (saves ~30 minutes)
for d in outputs_v5/cache outputs_v5/pools_test_*; do
  [ -d "$d" ] && cp -rn "$d" outputs_v6/ 2>/dev/null || true
done

nice -n 10 python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
  --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
  --neighbor --meta \
  --rerank --rerank-model outputs_v4/reranker --rerank-epochs 0 --rerank-bf16 \
  --rerank-test-model outputs_v5/reranker_full ${EXTRA[@]+"${EXTRA[@]}"} --rerank-weights \
  --cache-dir outputs_e5/cache --output outputs_v6 > run_v6.log 2>&1

echo "Done: outputs_v6/${STUDENT_ID}_final.csv"
grep -E "Era model|Era channel|Holdout Recall|Training-product channels|Reranker epoch 0|Final-stage weights|Reranker: tune|Final ranking|Done" run_v6.log || true
