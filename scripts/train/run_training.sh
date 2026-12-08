#!/bin/sh
# The whole recipe of the model, from nothing to the file `poleflow continue` reads:
#
#   1. the bank of pole labels: smooth and lattice spectra, then exactly diagonalised models (lines)
#   2. the flow, trained on pole motifs, the bank and broadened lines
#   3. calibration on held-out draws of the training prior (8 repetitions of the design, 2304 truths)
#   4. the band table of the report, fitted on that run and tested by leave-one-repetition-out
#   5. one file with the weights and the table
#
#   sh scripts/train/run_training.sh [SEED=1] [STEPS=60000]
#
# Writes out/step3/F3L_<k>k_s<seed>.pt (+ .bands.json), out/step3/cal_F3L_<k>k_s<seed>/ and
# out/step3/F3L_<k>k_s<seed>_packed.pt.  The published model is seed 1 at 60000 steps, called
# `F3L_60k_s1` in docs/TRAINING.md.  On a 2024 laptop (MPS): bank 110 min on 14 cores, training
# 2.4 h, calibration 2.4 h on 6 cores.  DEVICE is cuda, mps or cpu (default: the first that is there);
# WORKERS is the number of processes that build the bank (default 12).
#
# Afterwards `sh scripts/judges/run_gates.sh` runs every judge on the result.
set -eu
SEED=${1:-1}
STEPS=${2:-60000}
WORKERS=${WORKERS:-12}
export PYTHONPATH=src
DEVICE=${DEVICE:-$(python -c "import torch; print('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')")}
N=F3L_$((STEPS / 1000))k_s$SEED
BANK=out/step3/bank_lines/label_bank_merged.pt
stamp() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
mkdir -p out/step3

# 1. the bank (kept if it is there: it does not depend on the seed of the flow)
if [ ! -f $BANK ]; then
    python scripts/train/build_physics_bank.py --out out/step3/bank --n-per-family 64 --workers $WORKERS \
        > out/step3/bank.log 2>&1
    python scripts/train/build_physics_bank.py --out out/step3/bank_lines --seed 5 --workers $WORKERS \
        --families hubbard_atom hubbard_dimer hubbard_trimer hubbard_ring4 anderson_cluster holstein_atom \
        --base out/step3/bank/label_bank_trusted.pt > out/step3/bank_lines.log 2>&1
    stamp "bank built"
fi

# 2. the flow
python scripts/train/train_flow.py --out out/step3/$N.pt --steps $STEPS --seed $SEED --device $DEVICE \
    --smooth-bank $BANK --p-smooth 0.45 --p-exact 0.10 \
    --beta-choices 1 1.5 2 3 4 6 8 12 16 20 --noise-range 1e-5 3e-2 \
    --dtau-choices 0.02 0.05 0.1 0.125 0.2 0.25 0.5 --name lines-$((STEPS / 1000))k-s$SEED \
    > out/step3/$N.log 2>&1
stamp "trained $N on $DEVICE"

# 3. calibration: every truth goes through the report as a user's data would
CAL=out/step3/cal_$N
mkdir -p $CAL
for s in 0 1 2 3 4 5; do
    CAL_P_SMOOTH=0.45 CAL_P_EXACT=0.10 CAL_THREADS=1 python scripts/train/calibration.py out/step3/$N.pt $BANK \
        $CAL $s 6 10 8 > $CAL.shard$s.log 2>&1 &
done
wait
python scripts/train/calibration.py fig $CAL > $CAL.fig.log 2>&1
stamp "calibration run done"; tail -4 $CAL.fig.log

# 4. the band table, and 5. one file
python scripts/train/fit_band_calibration.py $CAL out/step3/$N.pt --strata noise --unflagged-only --cv \
    > $CAL.bands.log 2>&1
python scripts/train/pack_checkpoint.py out/step3/$N.pt out/step3/${N}_packed.pt
stamp "band table fitted; out/step3/${N}_packed.pt is the file for poleflow continue --checkpoint"
