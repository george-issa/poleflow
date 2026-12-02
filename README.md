# poleflow

[![tests](https://github.com/george-issa/poleflow/actions/workflows/tests.yml/badge.svg)](https://github.com/george-issa/poleflow/actions/workflows/tests.yml)

Analytic continuation of imaginary-time Green's functions G(τ) from quantum
Monte Carlo to real-frequency spectral functions A(ω). The result is a set of
spectra that fit the data, reported with intervals on the spectral weight that
were tested against exact answers.

## Overview

Extracting A(ω) from G(τ) is an ill-posed inverse problem: many different
spectra reproduce the same G(τ) within its error bars. A method that returns
one curve hides this. This package returns many spectra that all fit the data,
and reports what they agree on.

```
G(τ) bins ──▶ flow model ──▶ 200 pole sets ──▶ fit each to the data ──▶ report
 any β, Δτ    (trained)       (samples)        (least squares)
```

1. A trained flow model draws 200 spectra given the measured G(τ). Each
   spectrum is a set of poles.
2. Each one is fitted to the data by least squares, starting from where the
   model put it.
3. The samples that fit within the noise are kept.
4. The report gives the spectral weight in frequency windows that the data can
   resolve, with its 50% and 90% intervals. Next to it is the range of weight
   that any non-negative, normalised spectrum consistent with the data could
   have. That second range uses no trained model.

## Model

- **Spectrum** — a sum of up to 12 poles in the lower half-plane,

  $$A(\omega) = -\frac{1}{\pi} \sum_p \text{Im}\!\left(\frac{r_p}{\omega - z_p}\right),$$

  evaluated at any ω. There is no frequency grid in training or in inference.
  A sharp line is a pole of zero width: a position and a weight.
- **Encoder** — a transformer with one token per time slice (the value of G,
  its error bar, and τ/β). With x = τ/β and ν = βω the fermionic kernel is
  1/(e^{xν} + e^{(x−1)ν}), which does not contain β, so one set of weights
  serves every β and Δτ in the trained range.
- **Flow** — a transformer over the pole tokens that attends to the encoder
  output, trained by flow matching on pole mixtures, smooth bands and exactly
  solvable models. About one million parameters.
- **Fit** — Levenberg–Marquardt on the pole parameters against the
  covariance-whitened χ² of the data.
- **Windows** — the kernel, the time grid and the error bars fix how finely the
  data resolve the frequency axis: about π/β at ω = 0 and about half of |ω|
  away from it. The edges of the report's windows are that soft, so the weight
  in a window does not depend on which side of an edge a line sits. Better data
  give more and narrower windows.
- **Intervals** — quantiles of the samples. For windows with sharp edges, which
  the report prints second, they are corrected by a table fitted on held-out
  draws of the training prior.
- **Range allowed by the data alone** — two linear programs per window over
  all non-negative, normalised spectra whose G(τ) stays within the error bars.

Every sample satisfies these by construction: causality (all poles in the
lower half-plane), positive weights that sum to the measured norm, a zero sum
of the imaginary parts of the residues (the 1/ω² tail), and a minimum width of
0.1π/β for every pole that is not a zero-width line. Positivity of A(ω) at
every ω is not imposed on the samples (see Known limits).

## Setup

```bash
conda env create -f environment.yml
conda activate poleflow
pip install -e ".[dev]"
```

## Usage

```bash
poleflow continue --bins mybins.txt --beta 8.0 --checkpoint flow.pt \
                --out report.npz --figure report.png
```

`--bins` is a whitespace-delimited text file with one row per bin and one
column per time slice, τ = 0 … β. A file that stops at β − Δτ is read too:
G(β) = 1 − G(0) is appended in every bin, and the printed summary says so. The
sign convention is detected from the sum rule G(0) + G(β) = 1. The run stops
with the reason if the data fit no convention: a spin-summed G, a transposed
file, a value that is not a number.

Write the bins with all their digits. Where G(τ) is small, a file with six
decimals holds the same rounded value in most bins; such time slices are left
out of the fit and the report says how many. If fewer than a quarter are left
the run stops. At least 4 bins are needed, and 16 for the report to check
that their error bars can be trusted.

The output on real DQMC bins of the half-filled Hubbard dimer (U = 4, β = 8,
400 bins, the file in `src/poleflow/evaluation/fixtures/`):

```
posterior from 200 of 200 samples (100% accepted, ...)
  fit      : chi2 / target median 0.44 [0.40, 0.51]
  resolution: the data hold 21 independent numbers about the spectrum. They resolve 0.31 in frequency at omega = 0 (0.80 pi/beta) and 51% of |omega| away from it.
  weight per window, edges as soft as that resolution (the +- after an edge is its width):
    window                              allowed by the data alone  |  posterior 5-95%
    below -30 ± 15                      0.000-0.047              |  0.000-0.001
    -30 ± 15 to -8.8 ± 4.3              0.000-0.064              |  0.000-0.008
    -8.8 ± 4.3 to -2.5 ± 1.3            0.095-0.304              |  0.172-0.190
    -2.5 ± 1.3 to -0.46 ± 0.47          0.176-0.383              |  0.299-0.314
    -0.46 ± 0.47 to 0.46 ± 0.47         0.002-0.043              |  0.019-0.021
    0.46 ± 0.47 to 2.5 ± 1.3            0.152-0.380              |  0.301-0.317
    2.5 ± 1.3 to 8.8 ± 4.3              0.098-0.333              |  0.167-0.186
    8.8 ± 4.3 to 30 ± 15                0.000-0.064              |  0.000-0.009
    above 30 ± 15                       0.000-0.047              |  0.000-0.001
  weight per window with sharp edges. The data do not fix on which side of a sharp edge weight near it sits: these intervals rest on the prior, ...
    window          posterior 5-95%  |  allowed by the data alone  |  share of the bracket
    [-∞, -3)       0.000-0.097  |  0.000-0.507  |  0.19
    [-3, -1.5)     0.404-0.514  |  0.000-0.523  |  0.21
    [-1.5, -0.5)   0.000-0.017  |  0.000-0.362  |  0.05
    [-0.5, 0.5)    0.000-0.001  |  0.000-0.013  |  0.09
    [0.5, 1.5)     0.000-0.017  |  0.000-0.325  |  0.05
    [1.5, 3)       0.424-0.520  |  0.000-0.520  |  0.19
    [3, ∞)         0.000-0.079  |  0.000-0.522  |  0.15
  WARNING  : the bins are far from Gaussian: at 85% of the time slices a few bins carry the variance ...
  WARNING  : 97% of the spectral weight sat on poles at the model's minimum width, ...
  WARNING  : 38% of the spectral weight still sits at the lowered minimum width ...
  WARNING  : if this system is an atom, a molecule or a finite cluster, its spectrum is a set of lines: state it (--discrete ...
```

The exact weights in the first table are 0, 0.004, 0.175, 0.309, 0.024, 0.309,
0.175, 0.004 and 0. All nine are inside the range allowed by the data alone,
and eight are inside their posterior intervals. The miss is the window around
ω = 0 (0.024 against 0.019–0.021). The first warning says why: the error bars
of this run cannot be trusted. For the same reason the range allowed by the
data alone is wide here: it is measured on bins held out of the covariance
estimate, and with bins like these it allows 15 error bars. In the second
table the exact weights are 0.073, 0.426, 0.001, 0, 0.001, 0.426 and 0.073, all
inside their intervals.

- **fit** — how many samples fit the bins, and how well. A value of 1 is a fit
  as good as the noise allows.
- **resolution** — what the data can resolve, from the kernel, the time grid
  and the error bars. The windows of the first table follow from it; `--edges`
  sets other edges.
- **weight per window** — the range allowed by the data alone, next to the
  5–95% interval of the samples. The first holds for any non-negative spectrum
  that fits the data. The second adds the training prior.
- **weight per window with sharp edges** — the same for seven fixed windows.
  The data do not fix on which side of a sharp edge weight near it sits, so
  these intervals rest on the prior. The share is the ratio of the two widths.
- **warnings** — bins that are far from Gaussian, narrow lines the model was
  not trained on, error bars smaller than the systematic errors, inputs outside
  the trained range, every pole in use.

`report.npz` holds A(ω) on a grid and every accepted pole set. `A_curve` is
the spectrum to plot, the curve of the figure, and its area is the whole
spectral weight. `A_q05` to `A_q95` are quantiles of the samples taken at each
frequency separately. They form a band; none of them is a spectrum, and the
area under the median `A_q50` is well below 1 where the samples put a narrow
peak at slightly different places.
`report.npz.json` holds the window tables, the warnings and the diagnostics.

The figure draws the mean of the samples and their 90% band. The samples put
narrow features at slightly different places, so each one is first smoothed
over a quarter of what the data resolve at that frequency. No peak moves by
this. Bars under the axis show the width the data resolve: detail finer than
a bar comes from the prior, not from the data.

From Python:

```python
from poleflow.data import read_text_bins
from poleflow.models.flow import load_flow
from poleflow.posterior import continue_measured

flow = load_flow("flow.pt")
bins = read_text_bins("mybins.txt", beta=8.0)
report = continue_measured(flow, bins)
print(report.summary())
```

Readers for other formats are in `poleflow.data`: SmoQyDQMC simulation
directories, the Holstein cubes, and long-format `[tau_index, G, err]` text.

### Atoms, molecules and finite clusters

If the system has a discrete spectrum, say so:

```bash
poleflow continue --bins mybins.txt --beta 8.0 --checkpoint flow.pt --discrete
```

The data often cannot tell a line from a narrow peak, or many close lines from
a continuous band. The statement settles it. Features at the minimum width are
fitted as zero-width lines, and the intervals allow every other feature to be
one sharp line. Do not use it for an extended system: it puts lines where
there are none and makes the intervals about ten times wider than needed.

Without the statement, zero-width lines are fitted only when the data reject
peaks of the model's minimum width. This happens at relative error bars near
1e-5, and the report says so in a warning.

### Checkpoint

No trained checkpoint is published yet. The training recipe is
`scripts/step3/run_lines.sh`, with the label bank from
`scripts/step3/build_physics_bank.py`. It takes about three hours on an Apple
GPU.

## Trained range

Fermionic G(τ), β from 1 to 20, relative error bars from 1e-5 to 3e-2, Δτ from
0.02 to 0.5, up to 401 time slices. Outside this range the report prints a
warning.

## Tests against exact answers

### Windows the data resolve

The first table of the report, on 1096 spectra with exact weights: β from 1 to
20, error bars from 1e-5 to 1e-2, Δτ from 0.02 to 0.5. The error is the mean
error of the weight in a window, for this model / MaxEnt on the same data.

| spectra | number | 50% interval holds | 90% interval holds | error: this model / MaxEnt |
|---|---|---|---|---|
| exact lattice spectra | 240 | 0.64 | 0.97 | 0.0007 / 0.0033 |
| exactly diagonalised lines | 288 | 0.64 | 0.96 | 0.0009 / 0.0031 |
| bands of 4 to 512 random lines | 288 | 0.59 | 0.96 | 0.0005 / 0.0012 |
| Lorentzians, Gaussians, pole sets | 280 | 0.58 | 0.94 | 0.0006 / 0.0023 |
| held-out draws of the training prior | 2304 | 0.58 | 0.94 | |

By setting, the 90% intervals hold between 0.89 and 1.00. They are conservative
at small error bars. The range allowed by the data alone held the exact weight
in every one of the 8333 windows where it was computed, and is 5 to 8 times
wider than the 90% interval.

### ACT100

The fixed test set of [ACTest](https://github.com/huangli712/ACTest): the 40
fermionic spectra that are positive and normalised, at β = 20 with 201 time
points. W₁ is the area between the reconstructed and the exact cumulative
spectral weight (in units of ω; lower is better).

| tests | error bar | W₁: this model / MaxEnt | lower on | window weight: this model / MaxEnt | lower on | 50% / 90% intervals hold |
|---|---|---|---|---|---|---|
| Gaussian peaks | 1e-3 | 0.102 / 0.262 | 20 of 20 | 0.0015 / 0.0053 | 20 of 20 | 0.52 / 0.92 |
| narrow peaks | 1e-3 | 0.140 / 0.431 | 20 of 20 | 0.0013 / 0.0063 | 20 of 20 | 0.53 / 0.90 |
| Gaussian peaks | 1e-4 | 0.047 / 0.052 | 9 of 20 | 0.0004 / 0.0012 | 19 of 20 | 0.55 / 0.94 |
| narrow peaks | 1e-4 | 0.060 / 0.132 | 18 of 20 | 0.0003 / 0.0016 | 19 of 20 | 0.68 / 0.97 |

The range allowed by the data alone held the exact weight in all 800 windows.

### Basic spectra

Lorentzians, Gaussians and pole sets with complex residues, with positions,
widths and weights drawn at random (10 spectra each). The error here is the
mean error of the weight in a window with sharp edges, for this model / MaxEnt
on the same data. The last column is how often the stated 50% and 90% intervals hold
the exact weight, over four settings.

| spectrum | β = 8, error bar 1e-3 | β = 8, error bar 1e-4 | intervals hold |
|---|---|---|---|
| 1 Lorentzian | 0.0034 / 0.0080 | 0.0015 / 0.0073 | 0.64 / 0.98 |
| 2 Lorentzians | 0.0044 / 0.0138 | 0.0015 / 0.0091 | 0.63 / 0.99 |
| 3 Lorentzians | 0.0082 / 0.0130 | 0.0028 / 0.0088 | 0.62 / 0.95 |
| 1 Gaussian | 0.0130 / 0.0119 | 0.0079 / 0.0025 | 0.72 / 0.97 |
| 2 Gaussians | 0.0095 / 0.0113 | 0.0049 / 0.0031 | 0.68 / 0.99 |
| 3 Gaussians | 0.0109 / 0.0126 | 0.0055 / 0.0062 | 0.60 / 0.95 |
| pole set, 3 to 8 poles | 0.0075 / 0.0107 | 0.0040 / 0.0072 | 0.60 / 0.96 |

### Lattice and line spectra

The error is W₁. MaxEnt is run on the same data, with a flat default model. Lattice spectra are continuous (tight-binding
bands, BCS, Falicov–Kimball and others); line spectra are exactly diagonalised
atoms and clusters.

W₁ counts weight by how far it is misplaced, so it is sensitive to tails, which
the pole model has built in and MaxEnt does not. On the window-weight error of
the table above, this model has about half of MaxEnt's error on lattice spectra
at β = 8 and 16, and 0.8 of it at β = 2.

| setting | lattice: this model / MaxEnt | lower on | lines: this model / MaxEnt | lower on |
|---|---|---|---|---|
| β = 8, error bar 1e-3 | 0.090 / 0.229 | 18 of 20 | 0.209 / 0.280 | 10 of 12 |
| β = 8, error bar 1e-4 | 0.040 / 0.172 | 18 of 20 | 0.124 / 0.124 | 6 of 12 |
| β = 8, error bar 1e-2 | 0.302 / 0.578 | 20 of 20 | 0.507 / 0.702 | 12 of 12 |
| β = 2, error bar 1e-3 | 0.132 / 0.465 | 18 of 20 | 0.367 / 0.323 | 5 of 12 |
| β = 16, error bar 1e-3 | 0.108 / 0.213 | 17 of 20 | 0.185 / 0.333 | 11 of 12 |

Seven more settings at the edges of the trained range are in
`docs/TRAINING.md`. Over all twelve, the model has the lower error on 17 to 20
of 20 lattice spectra at every setting. On line spectra it is ahead of MaxEnt
at eight settings and level with it at four.

In windows with sharp edges, the second table of the report, the stated 50%
and 90% intervals hold the exact weight this often:

| spectra | 50% interval | 90% interval |
|---|---|---|
| held-out draws of the training prior | 0.50 | 0.90 |
| exact lattice spectra | 0.59 | 0.97 |
| exact line spectra that the report flags | 0.62 | 0.91 |
| exact line spectra that the report does not flag | 0.35 | 0.62 |
| the same, stated to be discrete | 0.69 | 0.95 |
| bands of 16 to 256 random lines, β = 8 | 0.36 | 0.76 |
| the same, stated to be discrete | 0.81 | 0.98 |

Three real DQMC runs of exactly solvable clusters (SmoQyDQMC, U = 4, 400 bins).
The columns after MaxEnt count the windows whose 90% interval holds the exact
weight.

| run | W₁: this model | MaxEnt | windows the data resolve | sharp windows | sharp windows with `--discrete` |
|---|---|---|---|---|---|
| Hubbard dimer, β = 8 | 0.319 | 0.777 | 8 of 9 | 7 of 7 | 5 of 7 |
| four-site Hubbard ring, β = 8 | 0.326 | 0.657 | 7 of 9 | 4 of 7 | 7 of 7 |
| Hubbard dimer, β = 2 | 0.413 | 0.350 | 5 of 5 | 7 of 7 | 7 of 7 |

The range allowed by the data alone held in all 23 windows. The misses at
β = 8 are by 0.003 of the weight or less, and the report warns on both runs
that their bins are far from Gaussian. With `--discrete` W₁ is 0.291, 0.326 and
0.331.

### A DQMC dataset without exact answers

The Holstein model at half filling: 384 runs with 6 couplings, 4 phonon
frequencies and β from 5 to 20, each with a
[SmoQyDEAC](https://scipost.org/SciPostPhysCodeb.39) spectrum. There is no
exact answer here, so this counts agreement, not error.

The report is usable on 201 of the 384 runs: the bins pass its check and at
least half the samples fit. That is all runs at the weakest coupling and all
runs up to β = 7, and a quarter of them from β = 13, where the system orders.
On the other runs the report warns.

| on the 201 usable runs | this model | SmoQyDEAC | MaxEnt |
|---|---|---|---|
| χ² / target with the covariance of the bins | 0.97 | 2.39 | 0.94 |
| same with plain error bars | 0.68 | 0.65 | 0.09 |
| window weight inside the range allowed by the data alone | | 0.996 | 1.000 |
| window weight inside the report's 90% interval | | 0.61 | 0.96 |

The three methods agree within what the data allow. SmoQyDEAC is outside the
report's 90% interval in 39% of the windows. The interval is eight times
narrower than the range the data allow, so the data cannot say which is right.

The figures for all of this are in [`figures/`](figures/README.md), and the
full record of what was measured is [`docs/TRAINING.md`](docs/TRAINING.md).

## Known limits

- **Windows with sharp edges, for spectra with many features that the data do
  not resolve.** A cluster, the local spectrum of a small lattice, a disordered
  system. The data look like a smooth band and the report cannot tell. In the
  second table of the report the intervals are then too narrow and there is no
  warning: on bands of 16 to 256 random lines at β = 8 the 50% and 90%
  intervals hold the exact weight 0.36 and 0.76 of the time (0.81 and 0.98 with
  `--discrete`, at four times the width). The first table does not have this
  defect: its intervals hold 0.59 and 0.96 of the time on bands of 4 to 512
  lines. Read the first table for such systems.
- **Negative spectral weight in single samples.** A pole with a complex
  residue dips below zero on one side, and the fit to the data uses this. At
  β = 8 and error bars of 1e-3, one sample in ten has more than 1.3% of its
  weight negative on continuous bands, 3.6% on Gaussians and 13% on sharp
  lines. The mean and median curves have at most 1.3%. The window weights and
  their intervals were tested on these same samples. A single sample is not a
  spectrum to plot.
- **DQMC runs in an ordered phase at low temperature.** On the Holstein
  dataset above the report is usable on a quarter of the runs from β = 13: the
  bins are far from Gaussian and few samples fit. It warns, and gives no
  answer to rely on.
- **Gaussian peaks at small error bars.** On a single Gaussian at relative
  error bars of 1e-4, MaxEnt is 2 to 3 times more accurate. At 1e-3 the two
  are level. The intervals hold in both cases. A Gaussian can also draw the
  warning about narrow lines, which is wrong for it: the fit uses its narrowest
  poles to make the core of the Gaussian.
- **A few sharp lines at β near 2 that are not stated to be discrete.** The
  lines are read as peaks. MaxEnt is about 1.1 times more accurate, and the 90%
  intervals hold the exact weight 0.67 of the time. With the statement the two
  are level and the intervals hold 0.96 of the time. The first table is
  affected too: on the DQMC dimer at β = 2, from 25 to 400 bins, its 90%
  intervals hold 0.67 to 0.93 of the time without the statement and 0.93 to
  1.00 with it. The report asks whether the system is a finite cluster on
  every one of these subsets.
- **Lines too close for the data to separate.** One fitted line stands in for
  the group, and MaxEnt's broad peak can be the closer of the two, by up to 2
  times on the worst case judged.
- **Bins that are far from Gaussian.** In DQMC at low temperature most bins
  sit close together and a rare one lies far out. An error bar taken from few
  such bins is too small. The report checks the bins and warns. Two runs of
  clusters at β = 8 were continued from 25 to 200 of their 400 bins, and the
  report warned on every subset. The 90% intervals of the first table held
  the exact weight 0.85 to 0.98 of the time on the dimer. On the ring they
  held 0.84 and 0.87 at 100 and 200 bins, and 0.64 and 0.59 at 25 and 50. On
  Gaussian bins drawn around the exact G(τ) of the dimer with the same
  covariance they hold 0.93 to 0.98. With all 400 bins of the two runs, three
  of the 18 windows of the first table are missed, by 0.003 of the weight or
  less. The range allowed by the data alone held in every window at every bin
  count.
- **Scope.** Fermionic G(τ) only. No bosonic correlators, no self-energies.
- **The prior.** The intervals are a posterior under the training prior. They
  are tested on the spectra listed above and say nothing about a spectrum
  unlike all of them. The range allowed by the data alone does not have this
  limit: it held the exact weight in every window judged. It is not always
  computed: on 19 of the 384 Holstein runs, all at low temperature with
  relative error bars below 1e-4, the solver gave up on some windows, and the
  report says which.

## Other parts of the package

- **The earlier VAE model** — a variational autoencoder that maps G(τ) to one
  pole set, with latent refinement and Stage-2 fine-tuning on a single dataset.
  See [`docs/VAE.md`](docs/VAE.md) and [`docs/TUTORIAL.md`](docs/TUTORIAL.md).
- **Comparison with MaxEnt and DEAC** — `scripts/benchmark.py` runs
  [`ana_cont`](https://doi.org/10.1016/j.cpc.2022.108519) MaxEnt (vendored)
  and [SmoQyDEAC](https://scipost.org/SciPostPhysCodeb.39) (through Julia) on
  the same data and scores all methods with the same code.
- **Evaluation suite** — `poleflow eval` judges any method on a frozen set of
  synthetic truths and one real Holstein dataset. See
  [`docs/EVAL.md`](docs/EVAL.md).

## Repository layout

```
poleflow/
├── src/poleflow/
│   ├── posterior.py          # the posterior report
│   ├── models/               # flow model, encoder, VAE, constraint layer
│   ├── physics/              # kernel, poles → G(τ), least squares, positivity
│   ├── data/                 # readers, covariance, training priors, exact models
│   ├── evaluation/           # the evaluation suite and its two data files
│   ├── benchmark/            # MaxEnt and DEAC drivers
│   └── cli.py                # the poleflow command
├── scripts/step3/            # training recipe and the judges of the current model
├── scripts/dqmc/             # DQMC runs of exactly solvable clusters (Julia)
├── scripts/figures/          # builds figures/
├── figures/                  # the figures, in reading order
├── docs/                     # TRAINING (what was measured), DESIGN, EVAL, VAE, TUTORIAL
└── tests/
```

## Tests

```bash
pytest -n auto
```

The suite checks the physics (kernel, sum rules, causality, the positivity
certificate), the readers, the fit, and the report. The tests of the report
need a trained checkpoint and are skipped without one.

## References

References, including the closest published prior work, are in
[`docs/DESIGN.md`](docs/DESIGN.md).

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT.
