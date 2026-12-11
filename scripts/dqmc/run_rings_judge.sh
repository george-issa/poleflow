#!/bin/sh
# The runs of run_rings.sh through judge_ring_k.py, a few at a time, then the summary.
#
#   sh scripts/dqmc/run_rings_judge.sh OUT U FLOW "4 6 8" "1 2 3" [JOBS] [discrete | gaussian]
#
# A size "dimer" is the Holstein dimer of run_holstein_dimer.sh, "disorder" a ring of
# run_disorder.sh (U is then not used).
# Results in OUT/judge[_discrete]/s<s>_ring<L> (s<s>_dimer); a run that is finished is not judged again.
OUT=$1; U=$2; FLOW=$3; SIZES=$4; SEEDS=$5; JOBS=${6:-3}; MODE=$7
J="$OUT/judge${MODE:+_$MODE}"
mkdir -p "$J"
export PYTHONPATH=src OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
for s in $SEEDS; do
    for L in $SIZES; do
        echo "$L $s"
    done
done | xargs -P "$JOBS" -n 2 sh -c '
    L=$1; s=$2; J="'"$J"'"; o="$J/s${s}_ring$L"; pat="hubbard_ring${L}_U*_b*-1"
    [ "$L" = dimer ] && { o="$J/s${s}_dimer"; pat="holstein_dimer_*-1"; }
    [ "$L" = disorder ] && { o="$J/s${s}_disorder"; pat="disorder_ring*-1"; }
    [ -f "$o/ring_k.png" ] && exit 0
    sim=$(ls -d "'"$OUT"'/s$s"/$pat) || exit 0
    grep -q "ring_k.json" "$o.log" 2> /dev/null \
        || python scripts/dqmc/judge_ring_k.py run "$sim" "'"$U"'" "'"$FLOW"'" "$o" '"$MODE"' > "$o.log" 2>&1 \
        || exit 0
    python scripts/dqmc/judge_ring_k.py fig "$o" >> "$o.log" 2>&1' sh
python scripts/dqmc/rings_summary.py "$J" > "$J/rings.log" 2>&1
