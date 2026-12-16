#!/usr/bin/env bash
# Review-metadata memory + cross-query competition study (CPU only) on the final-stage scores saved by
# run ${1:-045} (exp/run.sh --dump-final-scores). See exp/joint_eval.py.
set -euo pipefail
: "${AR_OUT:?}" "${AR_DATA:?}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
python exp/joint_eval.py "${1:-045}"
