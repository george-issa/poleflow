#!/bin/sh
# Second batch of the arm test: a ten times smaller error bar, and dense bands of lines.
# usage: sh scripts/step3/run_positivity_arm2.sh FLOW OUT
FLOW=$1; O=$2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
J="python scripts/step3/resolved_judge.py run"
for arm in off tol1e-3 tol3e-3; do
  D=$O/batch2_$arm
  mkdir -p $D
  case $arm in off) T=off ;; tol1e-3) T=1e-3 ;; tol3e-3) T=3e-3 ;; esac
  for s in 0 1 2; do
    JUDGE_NEG_TOL=$T $J $D $FLOW known 8 1e-4 0.125 $s 3 > $D/known.$s.log 2>&1 &
  done
  JUDGE_NEG_TOL=$T $J $D $FLOW density:64 8 1e-3 > $D/density.log 2>&1 &
done
wait
date +"%H:%M:%S done"
