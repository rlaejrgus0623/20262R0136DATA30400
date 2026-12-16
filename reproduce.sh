#!/usr/bin/env bash
# Reproduce the final submission from the provided data, end to end.
#
#   bash reproduce.sh <STUDENT_ID> [DATA_DIR]
#   MODELS_ONLY=1 bash reproduce.sh <STUDENT_ID>   # skip training, use downloaded models (see README)
#
# Stages (L4 GPU, approximate):
#   1. bi-encoder round 1: Contriever + BM25 hard negatives            -> outputs_e5/   (~3 h)
#   2. bi-encoder round 2: model-mined hard negatives                 -> outputs_v2/   (~2 h)
#   3. ELECTRA cross-encoder trained on the fit split (epochs on tune) -> outputs_v4/   (~3.5 h)
#   4. ELECTRA cross-encoder trained on all labelled queries           -> outputs_v5/   (~3 h)
#   5. (USE_MINILM=1) MiniLM cross-encoder, second reranker feature    -> outputs_v3b/  (~1 h)
#   6. final: candidates from 5 channels + era, ELECTRA reranking (depth 100), second-pass ELECTRA reranker
#      on the top 30 (trained here on the fit split with same-category hard negatives -> outputs_r2/, ~2.5 h,
#      skipped when outputs_r2/ holds the downloaded model), lexical-evidence features (TextMatcher), learned
#      final stage (bagged gradient-boosted trees + candidate-relative features)
#   7. review-metadata memory (gradient-boosted classifier on date / helpful votes / rating / verified
#      distances between the query's reviews and a candidate's known reviews) + sum-product belief
#      propagation over all test queries' top 50 candidates (joint.py, CPU)
#                                                                     -> outputs_final/<ID>_final.csv (~5 h)
# Run 047 configuration (validation J 0.7762 vs 0.7584 for 012; 012 = stage 6 alone, public LB 0.84268).
#
# REUSE_CACHE=<dir>: reuse reranker scores / encodings / candidate pools computed earlier with the same code
# (keys include the model paths and a fingerprint of the code), e.g. to re-check a finished run quickly.
# A stage is skipped when its output already exists, so an interrupted run resumes.
# Seeds are fixed in retrieval.py (random, numpy, torch, torch.cuda = 42); GPU arithmetic can still
# make scores differ slightly from run to run.
set -euo pipefail

STUDENT_ID=${1:?usage: bash reproduce.sh STUDENT_ID [DATA_DIR]}
DATA=${2:-data}
USE_MINILM=${USE_MINILM:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

for f in catalog.json train_gold.json test_queries.json; do
  [ -f "$DATA/$f" ] || { echo "missing $DATA/$f"; exit 1; }
done
have_model() { [ -f "$1/model.safetensors" ]; }

if [ -z "${MODELS_ONLY:-}" ]; then
  if ! have_model outputs_e5/full_model; then
    echo "[1/6] bi-encoder round 1"
    python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
      --negatives bm25 --hard-negatives 1 --epochs 3 --learning-rate 2e-5 --no-category \
      --cache-dir outputs_e5/cache --output outputs_e5 > reproduce_stage1.log 2>&1
  fi
  if ! have_model outputs_v2/full_model; then
    echo "[2/6] bi-encoder round 2"
    python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
      --init-model outputs_e5/finetuned_model --init-full-model outputs_e5/full_model \
      --negatives model --hard-negatives 2 --epochs 2 --learning-rate 1e-5 --grad-checkpointing \
      --cache-dir outputs_e5/cache --output outputs_v2 > reproduce_stage2.log 2>&1
  fi
fi
if [ -f outputs_v2/metrics.json ]; then
  FULL=$(python -c "import json; print(json.load(open('outputs_v2/metrics.json'))['final_model'])")
else
  FULL=outputs_v2/full_model
fi

if [ -z "${MODELS_ONLY:-}" ]; then
  if ! have_model outputs_v4/reranker; then
    echo "[3/6] ELECTRA reranker on the fit split"
    python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
      --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
      --rerank --rerank-model cross-encoder/ms-marco-electra-base --rerank-epochs 3 --rerank-group 16 \
      --rerank-batch 4 --rerank-lr 2e-5 --rerank-grad-checkpointing \
      --cache-dir outputs_e5/cache --output outputs_v4 > reproduce_stage3.log 2>&1
  fi
  if ! have_model outputs_v5/reranker_full; then
    echo "[4/6] ELECTRA reranker on all labelled queries"
    EPOCHS=$(python -c "import json; print(json.load(open('outputs_v4/metrics.json'))['reranker']['epoch'])")
    python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
      --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" --neighbor \
      --rerank --rerank-model outputs_v4/reranker --rerank-epochs 0 \
      --rerank-group 16 --rerank-batch 4 --rerank-lr 2e-5 --rerank-grad-checkpointing \
      --rerank-full --rerank-full-from cross-encoder/ms-marco-electra-base --rerank-full-epochs "$EPOCHS" \
      --cache-dir outputs_e5/cache --output outputs_v5 > reproduce_stage4.log 2>&1
  fi
  if [ "$USE_MINILM" = 1 ] && ! have_model outputs_v3b/reranker; then
    echo "[5/6] MiniLM reranker (second reranker feature)"
    python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
      --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
      --rerank --rerank-model cross-encoder/ms-marco-MiniLM-L6-v2 --rerank-epochs 2 --rerank-group 8 \
      --rerank-batch 8 --rerank-lr 3e-5 --cache-dir outputs_e5/cache --output outputs_v3b > reproduce_stage5.log 2>&1
  fi
fi

EXTRA=()
[ "$USE_MINILM" = 1 ] && EXTRA=(--rerank-extra outputs_v3b/reranker)
CACHE_ARGS=(--cache-dir outputs_e5/cache --pool-cache outputs_final/pool_cache)
mkdir -p outputs_final
if [ -n "${REUSE_CACHE:-}" ]; then
  ln -sfn "$REUSE_CACHE/ce" outputs_final/ce
  ln -sfn "$REUSE_CACHE/enc" outputs_final/cache
  for p in "$REUSE_CACHE"/pools/pools_test_*; do [ -d "$p" ] && ln -sfn "$p" "outputs_final/$(basename "$p")"; done
  CACHE_ARGS=(--cache-dir "$REUSE_CACHE/e5" --pool-cache "$REUSE_CACHE/pools")
fi
echo "[6/6] final predictions"
python retrieval.py --data "$DATA" --student-id "$STUDENT_ID" \
  --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
  --neighbor --meta --era-knn --stage-model gbdt --seen-candidates 10 \
  --rerank --rerank-model outputs_v4/reranker --rerank-epochs 0 --rerank-bf16 --rerank-depth 100 \
  --rerank-test-model outputs_v5/reranker_full ${EXTRA[@]+"${EXTRA[@]}"} --rerank-weights \
  --stage-depths 100 --stage-variants gbdt_bag+x --rerank2 --rerank2-dir outputs_r2 --stage-text \
  "${CACHE_ARGS[@]}" --output outputs_final --dump-final-scores > reproduce_final.log 2>&1
# 7. review-metadata memory + belief propagation across all test queries (CPU, a few minutes; joint.py,
#    configuration chosen on tune in run 047: configs/final_joint.json)
mv "outputs_final/${STUDENT_ID}_final.csv" "outputs_final/${STUDENT_ID}_final_stage_only.csv"
python joint.py apply --dump outputs_final/final_scores.npz --data "$DATA" --config configs/final_joint.json \
  --out "outputs_final/${STUDENT_ID}_final.csv" >> reproduce_final.log 2>&1
python check_submission.py "outputs_final/${STUDENT_ID}_final.csv" --data "$DATA"
echo "Done: outputs_final/${STUDENT_ID}_final.csv"
