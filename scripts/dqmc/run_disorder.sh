#!/bin/sh
# Rings in random site energies (disorder_ring.py): the exact averaged spectrum once,
# then several independent runs of 400 bins, for the test at every momentum with a
# smooth known answer (judge_ring_k.py).
#
#   sh scripts/dqmc/run_disorder.sh OUT L W D MU BETA "1 2 3" [PER]
#
# Run s is OUT/s<s>/disorder_ring<L>_W.._D.._mu.._b..-1 with seed 1000 + s; PER draws
# make a bin (16 gives error bars of about 1% of G, the size of the DQMC rings).
OUT=$1; L=$2; W=$3; D=$4; MU=$5; BETA=$6; SEEDS=$7; PER=${8:-16}
ls "$OUT"/exact_disorder_ring*.npz > /dev/null 2>&1 || python scripts/dqmc/disorder_ring.py exact "$OUT" "$L" "$W" "$D" "$MU"
for s in $SEEDS; do
    ls -d "$OUT/s$s"/disorder_ring*-1 > /dev/null 2>&1 && continue
    python scripts/dqmc/disorder_ring.py bins "$OUT" "$L" "$W" "$D" "$MU" "$BETA" 400 "$PER" $((1000 + s))
done
