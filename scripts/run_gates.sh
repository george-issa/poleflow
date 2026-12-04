#!/bin/sh
# Every judge of the report, one after another, for one flow checkpoint.  Run it after any change to
# the report or the fit and set the result beside the last run before the change is kept.
#
#   sh scripts/run_gates.sh FLOW.pt BANK.pt VAE.pt NAME > out/gates_NAME.log 2>&1
#   sh scripts/run_gates.sh out/step3/F3L_60k_s1.pt out/step3/bank_lines/label_bank_merged.pt \
#        out/step2/data_arm/D24_60k.pt F3L_60k_s1_new
#
# NAME is what the folders of this run carry (`out/actest/NAME_n1e-3`, `out/step3/line_fit_NAME`, ...).
# Each stage writes its own json and figure; a line with the time is printed when it ends.  About a
# day on 18 cores.  Afterwards:
#
#   python scripts/step3/compare_runs.py out/compare_NAME NAME F3L_60k_s1
#
# sets ACT100, the basic spectra and the line fit of two runs beside one another, case by case.
#
# Needs: the ACT100 data (`scripts/actest/export.jl` -> out/actest/data_n1e-3, data_n1e-4), the DQMC runs
# under out/dqmc, and the reference of the line-fit judge (out/step3/floor_option_F3L_60k_s1_table,
# out/step3/edges_F3L_60k_s1).
set -u
FLOW=$1
BANK=$2
VAE=$3
M=$4
export PYTHONPATH=src
stamp() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

# 1. ACT100 at error bars of 1e-3 and 1e-4
for n in 1e-3 1e-4; do
    mkdir -p out/actest/${M}_n$n
    for k in 0 1 2 3 4; do
        OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python scripts/actest/benchmark.py run out/actest/data_n$n \
            out/actest/${M}_n$n $FLOW $k 5 > out/actest/${M}_n$n/run.shard$k.log 2>&1 &
    done
    wait
done
python scripts/actest/benchmark.py fig out/actest/${M}_n1e-3 out/actest/${M}_n1e-4 > out/actest/${M}_fig.log 2>&1
stamp "ACT100 done"; tail -12 out/actest/${M}_fig.log

# 2. Lorentzians, Gaussians and pole sets at four settings
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 sh scripts/step3/run_basic_spectra.sh $FLOW out/step3/basic_spectra_$M \
    > out/step3/basic_spectra_$M.log 2>&1
stamp "basic spectra done"; tail -12 out/step3/basic_spectra_$M.log

# 3. lattice and line spectra with exact answers at twelve settings, sharp windows
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 sh scripts/step3/run_line_fit.sh $FLOW out/step3/line_fit_$M \
    out/step3/floor_option_F3L_60k_s1_table out/step3/edges_F3L_60k_s1 > out/step3/line_fit_$M.log 2>&1
stamp "line fit at twelve settings done"; tail -30 out/step3/line_fit_$M.log

# 4. the windows the data resolve: draws of the prior, exact answers, bands of lines, basic spectra;
#    then the same with the spectrum stated to be discrete
sh scripts/step3/run_resolved.sh $FLOW $BANK out/step3/resolved_$M > out/step3/resolved_$M.log 2>&1
stamp "resolved windows done"; tail -40 out/step3/resolved_$M.log
sh scripts/step3/run_resolved_discrete.sh $FLOW out/step3/resolved_$M/judge_discrete \
    > out/step3/resolved_$M/judge_discrete.log 2>&1
stamp "resolved windows, stated discrete, done"; tail -8 out/step3/resolved_$M/judge_discrete.log

# 5. measured DQMC bins of three exactly solvable clusters, and subsets of their bins
sh scripts/dqmc/run_judges.sh $FLOW $VAE $M
python scripts/dqmc/windows_figure.py out/dqmc/$M/ring4_judge.json out/dqmc/${M}_discrete/ring4_judge.json \
    out/dqmc/${M}_discrete/ring4_judge_windows.png
python scripts/dqmc/bin_statistics_judge.py out/dqmc/bin_statistics_$M out/dqmc/bin_count_$M > /dev/null
stamp "cluster runs and bin count done"

# 6. bands of 4 to 512 lines, sharp windows
OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 sh scripts/step3/run_line_density.sh $FLOW out/step3/line_density_$M \
    > out/step3/line_density_$M.log 2>&1
stamp "line density done"; tail -12 out/step3/line_density_$M.log

# 7. the Holstein dataset (no exact answers: agreement with SmoQyDEAC and MaxEnt)
mkdir -p out/dqmc/holstein_dataset_$M
sh scripts/dqmc/run_holstein_dataset.sh $FLOW out/dqmc/holstein_dataset_$M > out/dqmc/holstein_dataset_$M/fig.log 2>&1
python scripts/step3/holstein_report.py out/step3/holstein_$M $FLOW $VAE > out/step3/holstein_$M.log 2>&1
stamp "Holstein dataset done"; tail -30 out/dqmc/holstein_dataset_$M/fig.log

# 8. the control of the bin count: Gaussian bins around the exact G(tau) of the dimers
D=out/dqmc/gaussian_bins_$M/final
mkdir -p $D
for run in hubbard_dimer_U4.00_b2.00_dt0.050-1:dimer_b2 hubbard_dimer_U4.00_b8.00_dt0.050-1:dimer_b8; do
    sim=${run%%:*}; tag=${run##*:}
    OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python scripts/dqmc/gaussian_bins_check.py $D $FLOW out/dqmc/$sim 4.0 \
        out/dqmc/bin_count_$M/bins_$tag.json > $D/$tag.log 2>&1 &
done
wait
stamp "control with Gaussian bins done"; tail -3 $D/dimer_b2.log $D/dimer_b8.log
