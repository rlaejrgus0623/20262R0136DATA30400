#!/usr/bin/env bash
# v5: the remaining improvements in one run, each one gated on the tune split and reported
# on the holdout split (run_v5.log), so the final file only uses steps that helped.
#
#   bash run_v5.sh <STUDENT_ID> [DATA_DIR]
#
# Needs the v2 bi-encoders (outputs_v2/) and the v4 ELECTRA reranker (outputs_v4/reranker).
#   C  round-3 bi-encoder: 2 more epochs from the v2 model with negatives it mines itself.
#      Kept only if tune beats the v2 model (epoch 0); otherwise the v2 models are reused.
#   B  training-review channel: similarity between the query and the training reviews of each
#      training product. Its weight is tuned on a proxy split (tune queries keep 3 reviews; for
#      46% of them the other reviews become "known" reviews of the gold product); weight 0 if
#      it does not gain >= 0.5%p on proxy tune.
#   A  the v4 ELECTRA reranker on the new candidates (lambda re-tuned on tune).
#   D  a fresh ELECTRA reranker trained the same way on all 20,000 labelled queries (v4's epoch
#      count). Not measurable on holdout (it trains on it); a sanity check falls back to A's
#      reranker if training went wrong.
set -euo pipefail

STUDENT_ID=${1:?usage: bash run_v5.sh STUDENT_ID [DATA_DIR]}
DATA=${2:-data}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

for d in outputs_v2/finetuned_model outputs_v4/reranker; do
  [ -d "$d" ] || { echo "missing $d"; exit 1; }
done
FULL=$(python -c "import json; print(json.load(open('outputs_v2/metrics.json'))['final_model'])")
EPOCHS=$(python -c "import json; print(json.load(open('outputs_v4/metrics.json'))['reranker']['epoch'])")
echo "v2 full model: $FULL; final reranker epochs (from v4): $EPOCHS"

mkdir -p outputs_v5
# If round 3 loses on tune, the v2 full model predicts again: reuse its test encodings and pools.
for d in outputs_v4/cache outputs_v4/pools_test_*; do
  [ -d "$d" ] && cp -rn "$d" outputs_v5/ 2>/dev/null || true
done

nice -n 10 python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
  --init-model outputs_v2/finetuned_model --init-full-model "$FULL" \
  --negatives model --hard-negatives 2 --epochs 2 --learning-rate 1e-5 --grad-checkpointing \
  --neighbor \
  --rerank --rerank-model outputs_v4/reranker --rerank-epochs 0 \
  --rerank-group 16 --rerank-batch 4 --rerank-lr 2e-5 --rerank-grad-checkpointing \
  --rerank-full --rerank-full-from cross-encoder/ms-marco-electra-base --rerank-full-epochs "$EPOCHS" \
  --cache-dir outputs_e5/cache --output outputs_v5 > run_v5.log 2>&1

echo "Done: outputs_v5/${STUDENT_ID}_final.csv"
grep -E "Epoch [0-9] tune|Holdout Recall|Training-review channel weight|Reranker epoch 0|Reranker: tune|never beat|sanity|Refitting|did not beat|Done" run_v5.log || true
