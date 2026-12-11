#!/bin/sh
# The MaxEnt of ACFlow (scripts/acflow/solve.jl, its settings for imaginary-time data)
# on the runs that run_rings_judge.sh has judged; its spectra are put into the results.
#
#   sh scripts/dqmc/run_rings_acflow.sh OUT BETA "4 6 8" "1 2 3" [JUDGE]
#
# Sizes as in run_rings_judge.sh (a number, dimer or disorder).  The solver gets the
# mean of the bins and its error bar at every time slice, on -10 < omega < 10.
OUT=$1; BETA=$2; SIZES=$3; SEEDS=$4; J=${5:-$OUT/judge}
export PYTHONPATH=src
for s in $SEEDS; do
    for L in $SIZES; do
        o="$J/s${s}_ring$L"; pat="hubbard_ring${L}_U*_b*-1"
        [ "$L" = dimer ] && { o="$J/s${s}_dimer"; pat="holstein_dimer_*-1"; }
        [ "$L" = disorder ] && { o="$J/s${s}_disorder"; pat="disorder_ring*-1"; }
        sim=$(ls -d "$OUT/s$s"/$pat) || continue
        [ -f "$o/ring_k.json" ] || continue
        python scripts/dqmc/judge_ring_k.py green "$sim" "$o/green" > "$o/acflow.log" 2>&1
        julia --project=scripts/acflow scripts/acflow/solve.jl --data "$o/green" --out "$o/acflow" --solver MaxEnt \
            --beta "$BETA" --wmin -10 --wmax 10 --nmesh 1001 >> "$o/acflow.log" 2>&1
        python scripts/dqmc/judge_ring_k.py add acflow "$sim" "$o" >> "$o/acflow.log" 2>&1 \
            && python scripts/dqmc/judge_ring_k.py fig "$o" >> "$o/acflow.log" 2>&1
    done
done
python scripts/dqmc/rings_summary.py "$J" > "$J/rings.log" 2>&1
