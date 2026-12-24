# Changelog

## Unreleased

- A pool of training labels, built once by `scripts/train/build_label_pool.py`:
  the pole motifs and the exactly diagonalised models that training drew at
  every step, beside the entries of the bank, with a share of each kept out of
  training. `train_flow.py --pool` indexes it and computes the spectrum,
  G(τ) and the noise on the training device. Building a batch took two thirds
  of a training step and takes a sixth with the pool. The pool records the
  code version, the seed, the settings and the checksum of the bank.
- With a pool, the standardisation of the token coordinates is fitted on the
  pool, evenly over the temperatures. It no longer depends on which 8 batches
  a run draws first, so models of every size trained from one pool share it
  and their losses can be compared. `train_flow.py --coords-from` takes it
  from an existing checkpoint.
- Every training run writes `<checkpoint>.run.json`: the arguments, the
  number of parameters, the device, the evaluation losses, the wall time and
  the time of a step, split into building the batch and the model.
- A report takes about half the time: 1.8 and 2.2 times faster on the two
  bundled DQMC runs, 1.3 times on a cold run where most of the time goes into
  the range from the data alone. The fit integrates its derivatives in small blocks
  through a low-rank form of the kernel and leaves out samples that have
  finished. What it minimises is unchanged; answers agree to rounding.
- `CITATION.cff` has an abstract.
- The README opens with what the package does, why to use it and a quick
  start, then the figure of a report read panel by panel. The layout of the
  repository and the tests are in `CONTRIBUTING.md`.
- A GitHub release holds the wheel and the archive only.

## 0.3.0

- The name is written PoleFlow. The package, the import and the command stay
  `poleflow`.
- The package is on PyPI: `pip install poleflow`. A tag publishes it there by
  trusted publishing, with the links of the README made absolute at the tag
  (`scripts/release/absolute_links.py`).
- The README is short: what the report gives, the main results with three
  figures, one example. How to give the data and read the report is in
  `docs/USAGE.md`, the tables of the tests in `docs/RESULTS.md` and the limits
  in `docs/LIMITS.md`. No number changed.
- `figures/` holds every figure as PNG beside the PDF, two summaries drawn by
  `scripts/figures/summary.py` (how often the intervals hold, error and time
  next to StochSK and MaxEnt of ACFlow) and the figure of one report.
- The package holds the flow pipeline only. The earlier latent-variable model
  (VAE), its training, the commands `pretrain`, `finetune` and `eval`, and the
  scripts of experiments that did not enter the pipeline are removed. They are
  at the tag `v0.2.0`. `docs/FLOW_VS_VAE.md` says what changed between the two
  models.
- `sh scripts/train/run_training.sh` is the whole recipe of the model: bank,
  training, calibration, band table, packed file. `DEVICE` picks the GPU.
- Scripts are in `scripts/train/` and `scripts/judges/`. The judges take no
  VAE checkpoint any more (`run_gates.sh FLOW BANK NAME`).
- Two options that were tried and not adopted are gone from the flow model:
  simulator feedback and a scale of the base noise. So is resampling by a
  pole-count classifier in the report. Checkpoints of 0.2.0 load as before
  and give the same report.
- Fixed: decoding a sample whose poles are all zero-width lines gave NaN in
  single precision.
- `figures/` holds four reconstructions next to established methods, as PDF,
  in one theme: text set by LaTeX in Times, 6.75 in wide, the error W₁ of every
  method in each panel.
- `docs/DESIGN.md` describes the present model.

## 0.2.0

- The trained model has the name of the package, poleflow. A packed
  checkpoint carries this name and the name it was trained under, and
  `poleflow info` prints both. The checkpoint is not published yet.
- The sum rule G(0) + G(β) = 1 is allowed four standard errors of the sum
  over the bins where that is more than 0.005. Data with independent noise at
  the two ends were refused before.
- The warnings about the trained range fire at its edges (β from 1 to 20,
  relative error bars from 1e-5 to 3e-2). They fired at half and twice these.
- The band table of a checkpoint can be inside the `.pt`
  (`scripts/step3/pack_checkpoint.py`). The report and `poleflow info` say
  when a checkpoint came without its table.
- `--sigma-floor` on the command line. The options of the earlier
  latent-variable model are grouped apart in `--help`.
- `report.npz.json` is strict JSON: open-ended window edges are `"-inf"` and
  `"inf"`, and values that are not numbers are `null`.
- The coverage numbers the report prints are those of the README: the first
  table with and without the second fit, and bins far from Gaussian with and
  without `--discrete`.
- The summary of the bins says when the sign of G was changed. A file that is
  not a checkpoint, and bins that are not a table of numbers, are refused in
  one line. Output is written line by line when redirected.
- The scripts read the Holstein data from `POLEFLOW_HOLSTEIN_DATA`.
- The package and the command are renamed from `spevae` to `poleflow`, and
  the repository from `continue-flow` to `poleflow`.
- Bins that stop at β − Δτ are read: G(β) = 1 − G(0) is appended
  (`--endpoint`, decided from the data by default).
- A spin-summed G, a transposed file and values that are not numbers are
  refused with the reason.
- The report checks the bins: it warns when they are far from Gaussian, when
  there are too few to check, and when no non-negative spectrum fits the data
  within the error bars.
- `report.npz` holds the curve of the figure as `A_curve`, with `A_curve_q05`
  and `A_curve_q95` (`PosteriorReport.curve` in Python). Its area is the whole
  spectral weight. The galleries in `figures/` draw this curve; they drew the
  median at each frequency before, which is not a spectrum and had an area of
  0.24 to 0.96.
- The report leads with windows whose edges are as soft as the resolution of
  the data. Their weights do not depend on which side of an edge a line sits.
  The table of windows with sharp edges follows, with a sentence that it rests
  on the prior. `--edges` sets other edges.
- The range the data alone allow is taken over a box that grows with the
  number of time points, so that it holds the true spectrum with probability
  0.99. Two false warnings that a window was outside that range are gone.
- With bins, the misfit a sample may have and the box of the range from the
  data alone are measured on bins held out of the covariance estimate. Before,
  with few bins per time slice, the report could say that no sample fits sound
  data, and the range could miss the exact weight.
- A time slice where more than half of the bins hold the same value (bins
  written with too few digits) is left out of the fit, with a warning. Before,
  such bins could make the report accept every sample.
- The misfit is measured on held-out bins from 4 bins up (before: from 8).
  Fewer than 4 bins are refused. With bins, the box of the range from the data
  alone holds the exact G(τ) in 97 to 99.5% of Gaussian datasets.
- The linear programs of that range are solved by an interior-point method
  when the simplex method does not finish in ten seconds. On a DQMC dataset
  of 384 runs "the range was not computed" went from 163 runs to 19.
- The curve of the figure is the mean of the samples, not the median: the
  mean carries the whole spectral weight. Each sample is first smoothed over a
  quarter of what the data resolve, which removes the jaggedness of the mean
  and moves no peak. Bars under the axis show the width the data resolve.
- `PosteriorReport.resolved_band` gives the samples smoothed over any share of
  that width.
- When the data favour narrow features and the spectrum was not stated to be
  discrete, the report asks whether the system is an atom, a molecule or a
  finite cluster.
- The printed header gives the misfit the exact G(τ) would score, measured on
  the held-out bins.
- A window weight that the samples put below zero reads as zero.
- The fit has an optional restraint on negative spectral weight
  (`poleflow.models.flow.NEGATIVE_WEIGHT_TOLERANCE`). It is off: it shortens
  the intervals on line spectra below their stated level.
- A file that does not exist, a β that is not positive and `--edges` that are
  not ascending numbers are reported in one line, before anything is fitted.
- With fewer than 19 accepted samples the report says that the 90% intervals
  are the range of the samples. Before, this was not said for the first table
  from 13 samples up.
- The positivity certificate counts a negative far tail of a pole set decoded
  in single precision.
- The exact weights used by the judges of lattice spectra included a cut of
  the frequency axis. Corrected: the intervals of lattice spectra hold more
  often than was stated.
- Where the report flags no narrow features, every sample is fitted a second
  time, held more firmly to where the model put it. The curve, the samples
  and the means are then those of the second fit, and every interval spans
  both fits (`second_fit` and `first_fit` in each row of the tables). The
  error of the mean spectrum is 0.8 of what it was on lattice spectra and on
  the Gaussian peaks of ACT100, and 0.9 on Lorentzians, Gaussians and pole
  sets. The intervals are 8 to 20% wider and hold the exact weight more
  often. A report takes up to twice as long. `--no-second-fit`
  (`firm=False`) gives the report as it was.
- `--positive` (`positive=True`) fits every sample once more in a form that
  cannot go negative, A = |Σ c_p / (ω − E_p)|²
  (`poleflow.models.amplitude`). It halves the error on narrow peaks and line
  spectra and raises it on broad peaks, so it is off unless asked for.
- The fit stage of the report is its own module, `poleflow.fitting`
  (`fit_samples`, `FitOptions`, `FitResult`). `poleflow.posterior` keeps the
  constants, the tables and the warnings. Reports are unchanged to the last
  bit.
- `scripts/run_gates.sh` runs every judge of the report for one checkpoint.
- `scripts/acflow/exact_spectra.py` runs the solvers of ACFlow and the report
  on the lattice and line spectra with exact answers.
- The comparison with ACFlow on exact spectra now covers β = 2 and 16, and
  its four figures are in `figures/`. With independent noise of one size at
  every τ the intervals of the first table hold at about their stated level
  (0.48 to 0.71 and 0.88 to 0.97); the note of the report says so.

## 0.1.0

First tagged version, under the name `spevae`.

- `spevae continue` with a flow checkpoint prints the posterior report: how
  well the samples fit the bins, the spectral weight per frequency window with
  its 50% and 90% intervals, the range the data alone allow, and warnings.
- Sharp lines are fitted as zero-width lines when the data reject peaks of the
  model's minimum width. `--discrete` states that the system is an atom, a
  molecule or a finite cluster.
- Trained range: fermionic G(τ), β from 1 to 20, relative error bars from 1e-5
  to 3e-2, Δτ from 0.02 to 0.5. A warning is printed outside it.
- Tested against exact answers at twelve settings and on three DQMC runs of
  exactly solvable clusters (`docs/TRAINING.md`, `figures/`).
- The earlier VAE model, the MaxEnt and DEAC comparison and the evaluation
  suite are included.
- Stated intervals are never negative and never outside the range the data
  alone allow.
- Checkpoints are read with `weights_only=True`.
- No trained checkpoint is published yet.
