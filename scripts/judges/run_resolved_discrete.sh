#!/bin/sh
# The resolution-matched windows with the spectrum stated to be discrete: exactly diagonalised
# lines and exact bands, and bands of 64 lines, at beta = 8 and an error bar of 1e-3.
#
#   sh scripts/judges/run_resolved_discrete.sh out/step3/F3L_60k_s1.pt out/step3/resolved_F3L_60k_s1/judge_discrete
set -u
FLOW=$1
OUT=$2
export PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 JUDGE_DISCRETE=1
mkdir -p "$OUT"
J="python scripts/judges/resolved_judge.py run $OUT $FLOW"
$J known 8 1e-3 > "$OUT/run_known_b8_n1e-3.log" 2>&1 &
$J density:64 8 1e-3 > "$OUT/run_density64_b8_n1e-3.log" 2>&1 &
wait
python scripts/judges/resolved_judge.py fig "$OUT"
