#!/usr/bin/env bash
# Experiment entry point run by the autoresearch worker on the data machine (editable research code).
#
# The worker provides AR_ID, AR_OUT (this run's folder), AR_CACHE (cache shared by all runs),
# AR_PROJECT (folder with data/ and the outputs_* of earlier versions; treated as read-only),
# AR_DATA and AR_SID. Contract with the locked scorer: write $AR_OUT/preds/{real,seen,unseen}.npz,
# $AR_OUT/preds/manifest.json, $AR_OUT/aux.json and $AR_OUT/test_final.csv (retrieval.py --ar-dump).
# Nothing here may print or copy review text: the run log stays on the data machine, and only the
# firewall-checked numbers go back.
#
# Incumbent: v10 configuration + second-pass reranker (run 010) + TextMatcher features (runs 012/015;
# holdout J 0.7584 at seed 42, Kaggle public 0.84268).
set -euo pipefail
: "${AR_OUT:?}" "${AR_CACHE:?}" "${AR_PROJECT:?}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
SID=${AR_SID:-ar}

# Same relative model paths as run_v10.sh: cache keys contain them, so the v10 caches are reused.
for d in data outputs_v2 outputs_v3b outputs_v4 outputs_v5; do
  [ -e "$d" ] || ln -s "$AR_PROJECT/$d" "$d"
done

# Shared caches, seeded once from the v10 run (reranker scores, encodings, test candidate pools).
mkdir -p "$AR_CACHE/ce" "$AR_CACHE/enc" "$AR_CACHE/pools" "$AR_CACHE/e5"
if [ ! -e "$AR_CACHE/.seeded" ]; then
  [ -d "$AR_PROJECT/outputs_v10/ce" ] && cp -rn "$AR_PROJECT/outputs_v10/ce/." "$AR_CACHE/ce/" 2>/dev/null || true
  [ -d "$AR_PROJECT/outputs_v10/cache" ] && cp -rn "$AR_PROJECT/outputs_v10/cache/." "$AR_CACHE/enc/" 2>/dev/null || true
  [ -d "$AR_PROJECT/outputs_e5/cache" ] && cp -rn "$AR_PROJECT/outputs_e5/cache/." "$AR_CACHE/e5/" 2>/dev/null || true
  for p in "$AR_PROJECT"/outputs_v10/pools_test_*; do
    if [ -d "$p" ]; then cp -rn "$p" "$AR_CACHE/pools/" 2>/dev/null || true; fi
  done
  touch "$AR_CACHE/.seeded"
fi
OUT="$AR_OUT/out"
mkdir -p "$OUT"
ln -sfn "$AR_CACHE/ce" "$OUT/ce"
ln -sfn "$AR_CACHE/enc" "$OUT/cache"
for p in "$AR_CACHE"/pools/pools_test_*; do
  [ -d "$p" ] && ln -sfn "$p" "$OUT/$(basename "$p")"
done

# v2's selected all-data bi-encoder (metrics.json may be missing from model backups: v6-v10 used full_model)
if [ -f outputs_v2/metrics.json ]; then
  FULL=$(python -c "import json; print(json.load(open('outputs_v2/metrics.json'))['final_model'])")
else
  FULL=outputs_v2/full_model
fi
for m in outputs_v2/finetuned_model "$FULL" outputs_v4/reranker outputs_v5/reranker_full outputs_v3b/reranker; do
  [ -d "$m" ] || { echo "missing model folder: $m" >&2; exit 3; }
done
# DeBERTa-v3 tokenizers need sentencepiece (protobuf is left as installed: the slow tokenizer is used
# when the fast conversion fails, see load_tokenizer)
case " $* " in
  *" --rerank2c "*) python -c "import sentencepiece" 2>/dev/null || python -m pip install -q sentencepiece ;;
esac
python retrieval.py --data data --student-id "$SID" \
  --init-model outputs_v2/finetuned_model --epochs 0 --predict-from "$FULL" \
  --neighbor --meta --era-knn --stage-model gbdt --seen-candidates 10 \
  --rerank --rerank-model outputs_v4/reranker --rerank-epochs 0 --rerank-bf16 --rerank-depth 100 \
  --rerank-test-model outputs_v5/reranker_full --rerank-extra outputs_v3b/reranker --rerank-weights \
  --stage-depths 100 --stage-variants gbdt_bag+x --rerank2 --stage-text \
  --cache-dir "$AR_CACHE/e5" --pool-cache "$AR_CACHE/pools" --output "$OUT" --ar-dump "$AR_OUT" "$@"

# Keep newly computed test candidate pools for later runs.
for p in "$OUT"/pools_test_*; do
  if [ -d "$p" ] && [ ! -L "$p" ]; then mv "$p" "$AR_CACHE/pools/"; fi
done
