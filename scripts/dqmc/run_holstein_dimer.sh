#!/bin/sh
# Holstein dimers by DQMC, several independent runs (holstein_dimer.jl), 400 bins, dtau = 0.05.
#
#   sh scripts/dqmc/run_holstein_dimer.sh OUT OMEGA ALPHA MU BETA "1 2 3" [JOBS] [BIN_SIZE]
#
# Run s is OUT/s<s>/holstein_dimer_...-1; one that is there is not run again.
OUT=$1; OMEGA=$2; ALPHA=$3; MU=$4; BETA=$5; SEEDS=$6; JOBS=${7:-4}; BIN=${8:-50}
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
for s in $SEEDS; do echo "$s"; done | xargs -P "$JOBS" -n 1 sh -c '
    s=$1; d="'"$OUT"'/s$s"
    mkdir -p "$d"
    ls -d "$d"/holstein_dimer_*-1 > /dev/null 2>&1 && exit 0
    julia --project=scripts/dqmc scripts/dqmc/holstein_dimer.jl "'"$OMEGA"'" "'"$ALPHA"'" "'"$MU"'" "'"$BETA"'" 0.05 400 "'"$BIN"'" "$d" $((1000 + s)) \
        > "$d/dimer.log" 2>&1' sh
