#!/bin/sh
# Hubbard rings by DQMC, several independent runs of each, for the test at every
# momentum (judge_ring_k.py).  400 bins of 50 measurements, dtau = 0.05.  Half
# filled unless MU is given, which needs U < 0 (see hubbard_ring.jl).
#
#   sh scripts/dqmc/run_rings.sh OUT U BETA "4 6 8" "1 2 3" [JOBS] [MU]
#
# Run s of a ring is OUT/s<s>/hubbard_ring<L>_U..._b..._dt0.050-1; one that is
# there is not run again.
OUT=$1; U=$2; BETA=$3; SIZES=$4; SEEDS=$5; JOBS=${6:-4}; MU=${7:-0}
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
for s in $SEEDS; do
    for L in $SIZES; do
        echo "$L $s"
    done
done | xargs -P "$JOBS" -n 2 sh -c '
    L=$1; s=$2; d="'"$OUT"'/s$s"
    mkdir -p "$d"
    ls -d "$d"/hubbard_ring${L}_U*_b*-1 > /dev/null 2>&1 && exit 0
    julia --project=scripts/dqmc scripts/dqmc/hubbard_ring.jl "$L" "'"$U"'" "'"$BETA"'" 0.05 400 50 "$d" $((1000 + s)) "'"$MU"'" \
        > "$d/ring${L}.log" 2>&1' sh
