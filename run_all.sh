#!/usr/bin/env bash
# Reproduce the best submission (Kaggle public Recall@10 0.71094) from scratch.
#
#   bash run_all.sh <STUDENT_ID> [DATA_DIR]
#
# Stage 1 (~3 h on an NVIDIA L4): contrastive fine-tuning with BM25 hard negatives
#   -> outputs_e5/finetuned_model (fit split) and outputs_e5/full_model (all training data)
# Stage 2 (~1-3 h): round-2 training from those models with hard negatives mined by the
#   models themselves, tuned score fusion + category channel
#   -> outputs_v2/<STUDENT_ID>_final.csv  (the file submitted to Kaggle)
#
# GPU nondeterminism means scores can differ slightly from the reported ones.
set -euo pipefail

STUDENT_ID=${1:?usage: bash run_all.sh STUDENT_ID [DATA_DIR]}
DATA=${2:-data}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

for f in catalog.json train_gold.json test_queries.json; do
  [ -f "$DATA/$f" ] || { echo "missing $DATA/$f"; exit 1; }
done

echo "[stage 1] fine-tuning with BM25 hard negatives -> outputs_e5/ (log: run_stage1.log)"
if [ -f outputs_e5/full_model/model.safetensors ] && [ -f outputs_e5/finetuned_model/model.safetensors ]; then
  echo "  outputs_e5 models already exist, skipping stage 1"
else
  python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
    --negatives bm25 --hard-negatives 1 --epochs 3 --learning-rate 2e-5 --no-category \
    --cache-dir outputs_e5/cache --output outputs_e5 > run_stage1.log 2>&1
fi

echo "[stage 2] round-2 training + fusion -> outputs_v2/ (log: run_stage2.log)"
python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
  --init-model outputs_e5/finetuned_model --init-full-model outputs_e5/full_model \
  --negatives model --hard-negatives 2 --epochs 2 --learning-rate 1e-5 --grad-checkpointing \
  --cache-dir outputs_e5/cache --output outputs_v2 > run_stage2.log 2>&1

echo "Done: outputs_v2/${STUDENT_ID}_final.csv"
grep -E "Tune Recall|Holdout Recall|Selected method" run_stage2.log || true
