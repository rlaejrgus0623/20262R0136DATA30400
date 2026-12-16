#!/usr/bin/env bash
# Post-processing study (CPU only): reads final_scores.npz of the given run (default 045, written by
# exp/run.sh --dump-final-scores) and evaluates cross-query post-processing (exp/pp_eval.py).
set -euo pipefail
: "${AR_OUT:?}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
python exp/pp_eval.py "${1:-045}"
