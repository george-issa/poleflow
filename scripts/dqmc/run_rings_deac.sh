#!/bin/sh
# SmoQyDEAC on the runs of run_rings.sh (or run_holstein_dimer.sh), one after another,
# with the settings of k_points_deac.jl; then its spectra are put into the judge's results.
#
#   sh scripts/dqmc/run_rings_deac.sh OUT BETA "4 6 8" "1" [THREADS] [JUDGE]
#
# JUDGE is the folder of run_rings_judge.sh (OUT/judge by default); the spectra go to
# JUDGE/s<s>_ring<L>/deac.  A momentum that has its spectrum is not run again.
OUT=$1; BETA=$2; SIZES=$3; SEEDS=$4; THREADS=${5:-8}; J=${6:-$OUT/judge}
export PYTHONPATH=src
for s in $SEEDS; do
    for L in $SIZES; do
        o="$J/s${s}_ring$L"; pat="hubbard_ring${L}_U*_b*-1"
        [ "$L" = dimer ] && { o="$J/s${s}_dimer"; pat="holstein_dimer_*-1"; }
        [ "$L" = disorder ] && { o="$J/s${s}_disorder"; pat="disorder_ring*-1"; }
        sim=$(ls -d "$OUT/s$s"/$pat) || continue
        python scripts/dqmc/judge_ring_k.py export "$sim" "$o/bins" > "$o/deac.log" 2>&1
        julia --threads="$THREADS" --project=@deac scripts/dqmc/k_points_deac.jl "$o/bins" "$o/deac" "$BETA" > "$o/deac_run.log" 2>&1
        [ -f "$o/ring_k.json" ] && python scripts/dqmc/judge_ring_k.py deac "$sim" "$o" >> "$o/deac.log" 2>&1 \
            && python scripts/dqmc/judge_ring_k.py fig "$o" >> "$o/deac.log" 2>&1
    done
    python scripts/dqmc/rings_summary.py "$J" > "$J/rings.log" 2>&1
done
