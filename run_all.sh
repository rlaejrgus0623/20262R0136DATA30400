#!/usr/bin/env bash
# Reproduce the best submission (Kaggle public Recall@10 0.73743) from scratch.
#
#   bash run_all.sh <STUDENT_ID> [DATA_DIR]
#
# Stage 1 (~3 h on an NVIDIA L4): contrastive fine-tuning with BM25 hard negatives
#   -> outputs_e5/finetuned_model (fit split) and outputs_e5/full_model (all training data)
# Stage 2 (~1-3 h): round-2 training from those models with hard negatives mined by the
#   models themselves, tuned score fusion + category channel
#   -> outputs_v2/finetuned_model, outputs_v2/full_model
# Stage 3 (~3-4 h): ELECTRA-base cross-encoder reranking of the top 50 fused candidates
#   -> outputs_v4/<STUDENT_ID>_final.csv  (the file submitted to Kaggle)
#
# A stage is skipped when its models already exist. GPU nondeterminism means scores can
# differ slightly from the reported ones.
set -euo pipefail

STUDENT_ID=${1:?usage: bash run_all.sh STUDENT_ID [DATA_DIR]}
DATA=${2:-data}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

for f in catalog.json train_gold.json test_queries.json; do
  [ -f "$DATA/$f" ] || { echo "missing $DATA/$f"; exit 1; }
done
have() { [ -f "$1/finetuned_model/model.safetensors" ] && [ -f "$1/full_model/model.safetensors" ]; }

echo "[stage 1] fine-tuning with BM25 hard negatives -> outputs_e5/ (log: run_stage1.log)"
if have outputs_e5; then
  echo "  outputs_e5 models already exist, skipping"
else
  python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
    --negatives bm25 --hard-negatives 1 --epochs 3 --learning-rate 2e-5 --no-category \
    --cache-dir outputs_e5/cache --output outputs_e5 > run_stage1.log 2>&1
fi

echo "[stage 2] round-2 training + fusion -> outputs_v2/ (log: run_stage2.log)"
if [ -f outputs_v2/metrics.json ] && grep -q '"final_model"' outputs_v2/metrics.json; then
  echo "  stage 2 already finished, skipping"
else
  python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
    --init-model outputs_e5/finetuned_model --init-full-model outputs_e5/full_model \
    --negatives model --hard-negatives 2 --epochs 2 --learning-rate 1e-5 --grad-checkpointing \
    --cache-dir outputs_e5/cache --output outputs_v2 > run_stage2.log 2>&1
fi

# stage 2 keeps its starting model when round 2 does not beat it on tune: read the real paths
FULL=$(python -c "import json; print(json.load(open('outputs_v2/metrics.json'))['final_model'])")
echo "[stage 3] ELECTRA cross-encoder reranking of $FULL -> outputs_v4/ (log: run_stage3.log)"
mkdir -p outputs_v4
# reuse stage 2's test embeddings and candidate scores (same model), saves ~20 minutes
[ -d outputs_v2/cache ] && cp -rn outputs_v2/cache outputs_v4/ 2>/dev/null || true
for d in outputs_v2/pools_test_*; do [ -d "$d" ] && cp -rn "$d" outputs_v4/ 2>/dev/null || true; done
python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
  --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
  --rerank --rerank-model cross-encoder/ms-marco-electra-base --rerank-epochs 3 --rerank-group 16 \
  --rerank-batch 4 --rerank-lr 2e-5 --rerank-grad-checkpointing \
  --cache-dir outputs_e5/cache --output outputs_v4 > run_stage3.log 2>&1

echo "Done: outputs_v4/${STUDENT_ID}_final.csv"
grep -E "Tune Recall|Holdout Recall|Reranker: tune|Selected method" run_stage3.log || true
