#!/usr/bin/env bash
# Diagnostic run (no predictions): compares the test/holdout predictions of runs 012/015/031/032 and
# measures how well the seenrev features alone reveal a query's review count. Numbers only, in aux.json.
set -euo pipefail
: "${AR_OUT:?}" "${AR_DATA:?}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
python exp/diag_seenrev.py
