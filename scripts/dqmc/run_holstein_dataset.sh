#!/bin/sh
# The Holstein DQMC dataset through the report, eight cells at a time, then its figures.
# A run that was interrupted goes on from the cells already in OUT.
#
#   sh scripts/dqmc/run_holstein_dataset.sh FLOW.pt OUT [NSHARDS=8]
set -u
FLOW=$1
OUT=$2
N=${3:-8}
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $OUT
k=0
while [ $k -lt $N ]; do
    python scripts/dqmc/holstein_dataset_judge.py run $OUT $FLOW $k $N > $OUT/run_shard$k.log 2>&1 &
    k=$((k + 1))
done
wait
python scripts/dqmc/holstein_dataset_judge.py fig $OUT
