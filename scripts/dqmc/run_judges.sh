#!/bin/sh
# The three DQMC runs of exactly solvable clusters through the report, at the defaults and with the
# spectrum stated to be discrete, then from subsets of their bins.
#
#   sh scripts/dqmc/run_judges.sh out/step3/F3L_60k_s1.pt out/step2/data_arm/D24_60k.pt F3L_60k_s1
set -u
FLOW=$1
VAE=$2
M=$3
export PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
J="python scripts/dqmc/judge_dimer.py"
B8=out/dqmc/hubbard_dimer_U4.00_b8.00_dt0.050-1
R4=out/dqmc/hubbard_ring4_U4.00_b8.00_dt0.050-1
B2=out/dqmc/hubbard_dimer_U4.00_b2.00_dt0.050-1
$J $B8 4.0 $FLOW $VAE out/dqmc/$M > out/dqmc/$M.log 2>&1 &
$J $B8 4.0 $FLOW $VAE out/dqmc/${M}_discrete discrete > out/dqmc/${M}_dimer_discrete.log 2>&1 &
$J $B2 4.0 $FLOW $VAE out/dqmc/${M}_b2 > out/dqmc/${M}_b2.log 2>&1 &
$J $B2 4.0 $FLOW $VAE out/dqmc/${M}_b2_discrete discrete > out/dqmc/${M}_b2_discrete.log 2>&1 &
wait
$J $R4 4.0 $FLOW $VAE out/dqmc/$M > out/dqmc/${M}_ring4.log 2>&1 &
$J $R4 4.0 $FLOW $VAE out/dqmc/${M}_discrete discrete > out/dqmc/${M}_ring4_discrete.log 2>&1 &
wait
sh scripts/dqmc/run_bin_count.sh $FLOW out/dqmc/bin_count_$M
