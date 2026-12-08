#!/bin/sh
# The resolution-matched windows of the report, judged: draws of the prior (for the band table of
# those windows), exact answers at the five settings and the seven edge settings, bands of lines,
# Lorentzians / Gaussians / pole sets.
#
#   sh scripts/judges/run_resolved.sh out/step3/F3L_60k_s1.pt out/step3/bank_lines/label_bank_merged.pt out/step3/resolved_F3L_60k_s1
set -u
FLOW=$1
BANK=$2
OUT=$3
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CAL_THREADS=1
mkdir -p "$OUT/cal" "$OUT/judge"
J="python scripts/judges/resolved_judge.py run $OUT/judge $FLOW"

# 1. draws of the prior (8 repetitions of the design, 2304 truths), the five settings, bands of lines
for s in 0 1 2 3 4 5; do
    CAL_P_SMOOTH=0.45 CAL_P_EXACT=0.10 python scripts/train/calibration.py "$FLOW" "$BANK" "$OUT/cal" $s 6 10 8 \
        > "$OUT/cal.shard$s.log" 2>&1 &
done
for st in "8 1e-3" "8 1e-4" "8 1e-2" "2 1e-3" "16 1e-3"; do
    set -- $st
    $J known $1 $2 > "$OUT/judge/run_known_b$1_n$2.log" 2>&1 &
done
for st in "8 1e-3" "8 1e-4" "2 1e-3"; do
    set -- $st
    (for N in 4 8 16 32 64 128 256 512; do $J density:$N $1 $2; done > "$OUT/judge/run_density_b$1_n$2.log" 2>&1) &
done
wait
echo "$(date +%H:%M:%S) stage 1 done"

# 2. the edges of the trained range, and the basic spectra
for st in "1 1e-3 0.05" "20 1e-3 0.125" "8 1e-5 0.125" "8 1e-3 0.02" "8 1e-3 0.5" "20 1e-5 0.05" "1 1e-2 0.1"; do
    set -- $st
    $J known $1 $2 $3 > "$OUT/judge/run_known_b$1_n$2_dt$3.log" 2>&1 &
done
for st in "8 1e-3" "8 1e-4" "2 1e-3" "16 1e-3"; do
    set -- $st
    $J basic $1 $2 > "$OUT/judge/run_basic_b$1_n$2.log" 2>&1 &
done
wait
echo "$(date +%H:%M:%S) stage 2 done"
python scripts/judges/resolved_judge.py fig "$OUT/judge"
