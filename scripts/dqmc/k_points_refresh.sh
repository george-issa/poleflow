#!/bin/sh
# Scores and figures of the momentum runs again, from whatever is finished.
#
#   sh scripts/dqmc/k_points_refresh.sh DATA HOLSTEIN_OUT RING_SIM RING_OUT [RING_OUT ...]
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
DATA=$1; H=$2; SIM=$3; shift 3
python scripts/dqmc/k_points.py score "$DATA" "$H" > "$H/score.log" 2>&1 && python scripts/dqmc/k_points.py fig "$DATA" "$H" >> "$H/score.log" 2>&1
for R in "$@"; do
    python scripts/dqmc/judge_ring_k.py deac "$SIM" "$R" > "$R/deac.log" 2>&1 && python scripts/dqmc/judge_ring_k.py fig "$R" >> "$R/deac.log" 2>&1
done
