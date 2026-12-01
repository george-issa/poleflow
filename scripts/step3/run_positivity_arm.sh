#!/bin/sh
# Arm test: the fit stage with a restraint on negative spectral weight, next to the fit as it is.
# usage: sh scripts/step3/run_positivity_arm.sh FLOW OUT
FLOW=$1; O=$2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
mkdir -p $O/off $O/tol1e-3 $O/tol3e-3
for s in 0 1 2; do
  JUDGE_NEG_TOL=off python scripts/step3/resolved_judge.py run $O/off $FLOW known 8 1e-3 0.125 $s 3 > $O/off/known.$s.log 2>&1 &
  JUDGE_NEG_TOL=1e-3 python scripts/step3/resolved_judge.py run $O/tol1e-3 $FLOW known 8 1e-3 0.125 $s 3 > $O/tol1e-3/known.$s.log 2>&1 &
  JUDGE_NEG_TOL=1e-3 python scripts/step3/resolved_judge.py run $O/tol1e-3 $FLOW basic 8 1e-3 0.125 $s 3 > $O/tol1e-3/basic.$s.log 2>&1 &
done
for s in 0 1; do
  JUDGE_NEG_TOL=3e-3 python scripts/step3/resolved_judge.py run $O/tol3e-3 $FLOW known 8 1e-3 0.125 $s 2 > $O/tol3e-3/known.$s.log 2>&1 &
done
wait
date +"%H:%M:%S done"
