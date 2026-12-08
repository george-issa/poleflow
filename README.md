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
  covariance-whitened χ² of the data, each sample against its own redraw of
  the data. Where the report flags nothing narrow, the samples are fitted a
  second time from the same proposals with a firmer pull towards them, and
  the curve and the samples are those of the second fit.
- **Windows** — the kernel, the time grid and the error bars fix how finely the
  data resolve the frequency axis: about π/β at ω = 0 and about half of |ω|
  away from it. The edges of the report's windows are that soft, so the weight
  in a window does not depend on which side of an edge a line sits. Better data
  give more and narrower windows.
- **Intervals** — quantiles of the samples. With a second fit each interval
  spans the intervals of both fits, so it is never narrower than without it.
  For windows with sharp edges, which the report prints second, the quantiles
  are corrected by a table fitted on held-out draws of the training prior. The
  table belongs to the checkpoint (see Checkpoint).
- **Range allowed by the data alone** — two linear programs per window over
  all non-negative, normalised spectra whose G(τ) stays within the error bars.

Every sample satisfies these by construction: causality (all poles in the
lower half-plane), weights that sum to the measured norm, a zero sum of the
imaginary parts of the residues (the 1/ω² tail), and a minimum width for every
pole that is not a zero-width line. The minimum width is 0.1π/β. Where the
data ask for narrower features the report lowers it by a factor of 4 and says
so in a warning. Positivity of A(ω) at every ω is not imposed on the samples
(see Known limits).

## Setup

```bash
conda env create -f environment.yml
conda activate poleflow
pip install -e ".[dev]"
```

or, without conda (Python 3.10 or later):

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```bash
poleflow continue --bins mybins.txt --beta 8.0 --checkpoint poleflow.pt \
                --out report.npz --figure report.png
```

`--bins` is a whitespace-delimited text file with one row per bin and one
column per time slice, τ = 0 … β. A file that stops at β − Δτ is read too:
G(β) = 1 − G(0) is appended in every bin, and the printed summary says so. The
sign convention is detected from the sum rule G(0) + G(β) = 1, and the summary
says when the sign was changed. The run stops with the reason if the data fit
no convention: a spin-summed G, a transposed file, a value that is not a
number. The sum may differ from 1 by 0.005, or by four standard errors of the
sum over the bins where that is more. If the grid or the sign is known, state
it: `--endpoint included` or `--endpoint missing`, `--sign-flip` or
`--no-sign-flip`. β is not checked against the data: with a wrong `--beta` the
report comes out with a rescaled frequency axis and no warning.

Write the bins with all their digits. Where G(τ) is small, a file with six
decimals holds the same rounded value in most bins; such time slices are left
out of the fit and the report says how many. If fewer than a quarter are left
the run stops. At least 4 bins are needed, and 16 for the report to check
that their error bars can be trusted.

A run takes 20 s to 5 min on a laptop, longer at large β and with many time
slices. `--samples` sets the number of samples (200), `--seed` their seed, and
`--sigma-floor` a floor on the relative error bars for systematic errors that
are not in the bins.

The output on real DQMC bins of the half-filled Hubbard dimer (U = 4, β = 8,
400 bins). The bins are in the repository and are written as text with

```python
import numpy as np
bins = np.load("src/poleflow/evaluation/fixtures/hubbard_dimer_U4_b8.npz")["bins"]   # 400 bins, 161 time slices
np.savetxt("mybins.txt", bins)
```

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

- **fit** — how many samples fit the bins, and how well. The target is the χ²
  the exact G(τ) would score against these bins, printed in the summary of the
  bins above the report ("the exact G(tau) would score chi2 = ..."). It is
  measured on bins held out of the covariance estimate. A ratio of 1 is a fit
  as good as the noise allows; with few bins per time slice the samples fit
  the mean of all bins closer than that, as here.
- **the first line** — of the accepted samples, how many fitted as the model
  proposed them, how many were given one more pole to reach the data, and how
  many were restarted from a sample that fits.
- **firmer** — printed when the samples were fitted a second time (see Two
  options of the fit).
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

`report.npz` holds A(ω) on a grid (`omega`) and every accepted pole set.
`A_curve` is the spectrum to plot, the curve of the figure, with its band
`A_curve_q05` and `A_curve_q95`. Its area is the spectral weight inside the
grid: −10 to 10 on the command line, set with `--omega-min`, `--omega-max` and
`--n-omega`. Widen the grid if the spectrum reaches further; the window tables
do not depend on it. `A_q05` to `A_q95` are quantiles of the samples taken at
each frequency separately. They form a band; none of them is a spectrum, and
the area under the median `A_q50` is well below 1 where the samples put a
narrow peak at slightly different places. The pole sets are `poles_omega`,
`poles_gamma` (half-widths; zero marks a zero-width line), `residues_re` and
`residues_im`, one row per sample, and `chi2` is the misfit of each.
`report.npz.json` holds the window tables, the warnings and the diagnostics.
An open-ended window has the edge `"-inf"` or `"inf"`.

The first table can be filled for any other spectrum, a theory curve or
another method's answer, given on a frequency grid:
`report.resolution.weights_of_density(omega, A, windows)`, with the windows of
`report.resolved`. An edge of that table is a smooth step: the ± after it is
the standard deviation of the Gaussian that the step integrates.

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

flow = load_flow("poleflow.pt")
bins = read_text_bins("mybins.txt", beta=8.0)
report = continue_measured(flow, bins)
print(report.summary())
report.save("report.npz")             # and report.npz.json
report.plot("report.png")
curve = report.curve()                # mean, q05, q95 on report.omega
```

In Python the frequency grid is −8 to 8 unless `omega=` is given. The sum rule
is not enforced there: check `bins.check_sum_rule()`.

Readers for other formats are in `poleflow.data`: SmoQyDQMC simulation
directories, the Holstein cubes, and long-format `[tau_index, G, err]` text.

### Atoms, molecules and finite clusters

If the system has a discrete spectrum, say so:

```bash
poleflow continue --bins mybins.txt --beta 8.0 --checkpoint poleflow.pt --discrete
```

The data often cannot tell a line from a narrow peak, or many close lines from
a continuous band. The statement settles it. Features at the minimum width are
fitted as zero-width lines, and the intervals allow every other feature to be
one sharp line. Do not use it for an extended system: it puts lines where
there are none and makes the intervals about ten times wider than needed. The
statement does not repair error bars that cannot be trusted: on the DQMC dimer
at β = 8, whose bins are far from Gaussian, fewer sharp windows hold with it
than without (see the table of DQMC runs below).

Without the statement, zero-width lines are fitted only when the data reject
peaks of the model's minimum width. This happens at relative error bars near
1e-5, and the report says so in a warning.

### Two options of the fit

**`--no-second-fit`.** Where the report flags nothing narrow, every sample is
fitted a second time, held more firmly to where the model put it. This is the
default because it lowers the error of the mean spectrum on smooth spectra
(see the tests below), and it takes up to twice as long. With this option the
report is that of the first fit alone. Without it, where a second fit was
made, the report says so in a line that starts with "firmer", and the rows of
both tables in `report.npz.json` also hold the intervals of each fit
(`second_fit` and `first_fit`: the 5%, 25%, 75% and 95% quantiles).

**`--positive`.** Every sample is fitted once more in a form that cannot go
negative, A(ω) = |Σ c_p / (ω − E_p)|², and the curve and the samples are those
of this fit. Use it for a few lines or narrow peaks: on the narrow peaks of
ACT100 it halves the error. Do not use it for broad features. A peak narrower
than the data resolve is then drawn as a few sharp ones, and on Gaussian peaks
of ACT100 the error is 1.2 to 1.4 times larger. The data do not tell the two cases apart, so
the option is off unless asked for. The intervals are those of the first fit,
widened to span the positive samples (stored as `second_fit` in the rows). The
saved pole sets are then an expansion of the positive form, and single
residues in `residues_re` can be negative.

### Checkpoint

The trained model has the name of the package, poleflow. Its checkpoint is
not published yet and will come with the paper, so the commands above cannot
be run from a fresh clone today. Every number in this README is from that
checkpoint, which the record in `docs/TRAINING.md` calls `F3L_60k_s1`.

A checkpoint is the weights (`.pt`) and a band table, the file
`<checkpoint>.bands.json` beside it or the same table inside the `.pt`
(`scripts/step3/pack_checkpoint.py` writes the two as one file). Without the
table the second table of the report states plain sample quantiles and says
so. `poleflow info --checkpoint poleflow.pt` shows whether a table is there.

The training recipe is `scripts/step3/run_lines.sh`. It is not yet a single
command: it needs a label bank built in two passes of
`scripts/step3/build_physics_bank.py` (the smooth and lattice families, then
the line families with `--base`), it trains on an Apple GPU (`--device mps`,
about three hours), and its judges use an earlier checkpoint of the
latent-variable model that is not published either.

## Trained range

Fermionic G(τ), β from 1 to 20, relative error bars from 1e-5 to 3e-2, Δτ from
0.02 to 0.5, up to 401 time slices. Outside this range the report prints a
warning. The relative error bar is the error bar of G(τ) over the largest
value of G, and the report takes its median over the time slices.

## Tests against exact answers

### Windows the data resolve

The first table of the report, on 1096 spectra with exact weights: β from 1 to
20, error bars from 1e-5 to 1e-2, Δτ from 0.02 to 0.5. The error is the mean
error of the weight in a window, for this model / MaxEnt on the same data.

| spectra | number | 50% interval holds | 90% interval holds | error: this model / MaxEnt |
|---|---|---|---|---|
| exact lattice spectra | 240 | 0.74 | 0.99 | 0.0007 / 0.0033 |
| exactly diagonalised lines | 288 | 0.65 | 0.96 | 0.0009 / 0.0031 |
| bands of 4 to 512 random lines | 288 | 0.66 | 0.97 | 0.0006 / 0.0012 |
| Lorentzians, Gaussians, pole sets | 280 | 0.71 | 0.97 | 0.0006 / 0.0023 |
| held-out draws of the training prior | 2304 | 0.67 | 0.96 | |

By setting, the 90% intervals hold between 0.94 and 1.00. The intervals are
conservative: where nothing narrow is flagged they span two fits (see Model),
and the 50% interval holds more often than half the time. The range allowed by
the data alone held the exact weight in every one of the 8346 windows where it
was computed, and is 5 to 7 times wider than the 90% interval.

### ACT100

The fixed test set of [ACTest](https://github.com/huangli712/ACTest): the 40
fermionic spectra that are positive and normalised, at β = 20 with 201 time
points. W₁ is the area between the reconstructed and the exact cumulative
spectral weight (in units of ω; lower is better). For this model it is taken
on the mean of the samples, `A_mean` in the report file. The other methods are
the solvers of [ACFlow](https://github.com/huangli712/ACFlow) with the settings
of the package, and the MaxEnt of ana_cont, on the same data. The narrow peaks
are Gaussians of width 0.02.

| W₁ of the mean spectrum | Gaussian peaks, 1e-3 | narrow peaks, 1e-3 | Gaussian peaks, 1e-4 | narrow peaks, 1e-4 | time per test |
|---|---|---|---|---|---|
| this model | 0.080 | 0.142 | 0.038 | 0.061 | 1 to 3 min |
| this model, `--positive` | 0.099 | 0.075 | 0.052 | 0.037 | 2 to 6 min |
| StochSK (ACFlow) | 0.091 | 0.157 | 0.029 | 0.056 | 25 min |
| StochAC (ACFlow) | 0.115 | 0.221 | 0.052 | 0.110 | 15 to 18 min |
| MaxEnt (ACFlow) | 0.172 | 0.336 | 0.039 | 0.096 | 1 s |
| MaxEnt (ana_cont) | 0.262 | 0.431 | 0.052 | 0.132 | 1 s |

At error bars of 1e-3 this model has the lowest error on both kinds of peaks.
At 1e-4 StochSK is ahead on Gaussian peaks (lower on 13 of 20 tests) and level
on narrow peaks. `--positive` (see Usage) halves the error on narrow peaks and
raises it on Gaussian peaks. StochOM takes 12 hours per test and was run on 5
tests of each kind at 1e-3: 0.093 and 0.054, against 0.064 and 0.084 for this
model on the same tests (0.045 on the narrow peaks with `--positive`).

The weight in the windows the data resolve, without `--positive`:

| tests | error bar | error: this model / StochSK / MaxEnt (ACFlow) | 50% / 90% intervals hold |
|---|---|---|---|
| Gaussian peaks | 1e-3 | 0.0015 / 0.0014 / 0.0038 | 0.67 / 0.97 |
| narrow peaks | 1e-3 | 0.0014 / 0.0017 / 0.0049 | 0.56 / 0.93 |
| Gaussian peaks | 1e-4 | 0.0004 / 0.0005 / 0.0008 | 0.65 / 0.98 |
| narrow peaks | 1e-4 | 0.0003 / 0.0004 / 0.0011 | 0.68 / 0.97 |

The range allowed by the data alone held the exact weight in all 800 windows.
None of the other methods states an interval.

### Basic spectra

Lorentzians, Gaussians and pole sets with complex residues, with positions,
widths and weights drawn at random (10 spectra each). The error here is the
mean error of the weight in a window with sharp edges, for this model / MaxEnt
on the same data. The last column is how often the stated 50% and 90% intervals hold
the exact weight, over four settings.

| spectrum | β = 8, error bar 1e-3 | β = 8, error bar 1e-4 | intervals hold |
|---|---|---|---|
| 1 Lorentzian | 0.0015 / 0.0080 | 0.0011 / 0.0073 | 0.72 / 0.99 |
| 2 Lorentzians | 0.0041 / 0.0138 | 0.0016 / 0.0091 | 0.75 / 1.00 |
| 3 Lorentzians | 0.0063 / 0.0130 | 0.0026 / 0.0088 | 0.76 / 0.96 |
| 1 Gaussian | 0.0110 / 0.0119 | 0.0078 / 0.0025 | 0.81 / 0.99 |
| 2 Gaussians | 0.0086 / 0.0113 | 0.0047 / 0.0031 | 0.77 / 1.00 |
| 3 Gaussians | 0.0116 / 0.0126 | 0.0058 / 0.0062 | 0.72 / 0.95 |
| pole set, 3 to 8 poles | 0.0058 / 0.0107 | 0.0034 / 0.0072 | 0.75 / 0.97 |

### Lattice and line spectra

The error is W₁. MaxEnt is run on the same data, with a flat default model. Lattice spectra are continuous (tight-binding
bands, BCS, Falicov–Kimball and others); line spectra are exactly diagonalised
atoms and clusters.

W₁ counts weight by how far it is misplaced, so it is sensitive to tails, which
the pole model has built in and MaxEnt does not. On the weight in the windows
the data resolve, which does not have this bias, this model has a sixth to a
third of MaxEnt's error on lattice spectra at the five settings below.

| setting | lattice: this model / MaxEnt | lower on | lines: this model / MaxEnt | lower on |
|---|---|---|---|---|
| β = 8, error bar 1e-3 | 0.068 / 0.229 | 20 of 20 | 0.208 / 0.280 | 10 of 12 |
| β = 8, error bar 1e-4 | 0.029 / 0.172 | 19 of 20 | 0.124 / 0.124 | 6 of 12 |
| β = 8, error bar 1e-2 | 0.343 / 0.578 | 19 of 20 | 0.515 / 0.702 | 11 of 12 |
| β = 2, error bar 1e-3 | 0.104 / 0.465 | 19 of 20 | 0.367 / 0.323 | 5 of 12 |
| β = 16, error bar 1e-3 | 0.072 / 0.213 | 20 of 20 | 0.181 / 0.333 | 12 of 12 |

On lattice spectra the model has the lower error on 19 or 20 of 20 at each of
these settings. At error bars of 1e-2 the second fit costs about a tenth: the
mean error is 0.343 against 0.302 with the first fit alone, and the ratio
spectrum by spectrum is 1.09 (see Known limits). Seven more settings at the edges of
the trained range are in `docs/TRAINING.md`. Over all twelve, on line spectra
the model is ahead of MaxEnt at eight settings and level with it at four.

The same spectra against the solvers of ACFlow, with white noise (20 lattice
and 24 line spectra per setting, ACFlow on a mesh of ±30 with the settings of
the package). W₁, then the error of the weight in the windows the data
resolve:

| spectra, error bar | this model | StochSK (ACFlow) | MaxEnt (ACFlow) |
|---|---|---|---|
| lattice, β = 8, 1e-3 | 0.076, 0.0015 | 0.254, 0.0034 | 0.327, 0.0042 |
| lattice, β = 8, 1e-4 | 0.035, 0.0003 | 0.137, 0.0008 | 0.153, 0.0012 |
| lines, β = 8, 1e-3 | 0.234, 0.0014 | 0.344, 0.0029 | 0.363, 0.0041 |
| lines, β = 8, 1e-4 | 0.153, 0.0004 | 0.171, 0.0005 | 0.165, 0.0008 |
| lattice, β = 16, 1e-3 | 0.087, 0.0012 | 0.217, 0.0027 | 0.351, 0.0041 |
| lines, β = 16, 1e-3 | 0.208, 0.0015 | 0.341, 0.0027 | 0.411, 0.0050 |
| lattice, β = 2, 1e-3 | 0.085, 0.0013 | 0.418, 0.0029 | 0.418, 0.0026 |
| lines, β = 2, 1e-3 | 0.410, 0.0019 | 0.395, 0.0021 | 0.445, 0.0026 |

On lattice spectra this model has the lower W₁ on 19 or 20 of 20 against both,
at every setting. On line spectra at 1e-3 it has the lower W₁ on 19 of the 22
tests StochSK finished at β = 8 and on 17 of 22 at β = 16. It is level with
the other two on line spectra in two places. At β = 8 and 1e-4 StochSK
finished 21 of 24 tests, and on those this model has the lower W₁ on 8 (0.184
against 0.171) and the lower window error on 12. At β = 2 it has the lower W₁
on 13 of 24 and the lower window error on 14 (see Known limits). On a narrower
mesh of ±20 at β = 8 and 1e-3 StochSK improves to 0.212 and 0.270, and this
model is still lower on 20 of 20 and 17 of 24. At β = 8 a test takes 17 to
68 s with this model, 13 to 20 min with StochSK and 1 to 3 s with MaxEnt.

The noise in these runs is independent from one time to the next and of one
size at every τ, and no covariance is given. The intervals of the first table
then hold the exact weight at about their stated level and not above it: the
50% and 90% intervals 0.56 to 0.71 and 0.92 to 0.97 of the time on lattice
spectra, 0.48 to 0.57 and 0.88 to 0.91 on line spectra, over the eight rows.

In windows with sharp edges, the second table of the report, the stated 50%
and 90% intervals hold the exact weight this often:

| spectra | 50% interval | 90% interval |
|---|---|---|
| held-out draws of the training prior | 0.59 | 0.93 |
| exact lattice spectra | 0.73 | 0.99 |
| exact line spectra that the report flags | 0.62 | 0.91 |
| exact line spectra that the report does not flag | 0.42 | 0.66 |
| the same, stated to be discrete | 0.74 | 0.95 |
| bands of 16 to 256 random lines, β = 8 | 0.45 | 0.79 |
| the same, stated to be discrete | 0.84 | 0.99 |

Over the twelve settings of the exactly diagonalised line spectra the 90%
interval holds 0.70 to 0.92 of the time at the defaults and 0.92 to 0.98 when
the spectrum is stated to be discrete. These are the numbers the report prints
when it asks whether the system is a finite cluster.

Three real DQMC runs of exactly solvable clusters (SmoQyDQMC, U = 4, 400 bins).
The columns after MaxEnt count the windows whose 90% interval holds the exact
weight.

| run | W₁: this model | MaxEnt | windows the data resolve | sharp windows | sharp windows with `--discrete` |
|---|---|---|---|---|---|
| Hubbard dimer, β = 8 | 0.319 | 0.777 | 8 of 9 | 7 of 7 | 5 of 7 |
| four-site Hubbard ring, β = 8 | 0.330 | 0.657 | 7 of 9 | 4 of 7 | 7 of 7 |
| Hubbard dimer, β = 2 | 0.413 | 0.350 | 5 of 5 | 7 of 7 | 7 of 7 |

The range allowed by the data alone held in all 23 windows. The misses at
β = 8 are by 0.003 of the weight or less, and the report warns on both runs
that their bins are far from Gaussian. With `--discrete` W₁ is 0.291, 0.330 and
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
| χ² / target with the covariance of the bins | 1.12 | 2.39 | 0.94 |
| same with plain error bars | 0.73 | 0.65 | 0.09 |
| window weight inside the range allowed by the data alone | | 0.996 | 1.000 |
| window weight inside the report's 90% interval | | 0.69 | 0.98 |

The three methods agree within what the data allow. SmoQyDEAC is outside the
report's 90% interval in 31% of the windows. The interval is seven times
narrower than the range the data allow, so the data cannot say which is right.

The figures for all of this are in [`figures/`](figures/README.md), and the
full record of what was measured is [`docs/TRAINING.md`](docs/TRAINING.md).

## Known limits

- **Windows with sharp edges, for spectra with many features that the data do
  not resolve.** A cluster, the local spectrum of a small lattice, a disordered
  system. The data look like a smooth band and the report cannot tell. In the
  second table of the report the intervals are then too narrow and there is no
  warning: on bands of 16 to 256 random lines at β = 8 the 50% and 90%
  intervals hold the exact weight 0.45 and 0.79 of the time (0.84 and 0.99 with
  `--discrete`, at four times the width). The first table does not have this
  defect: its intervals hold 0.66 and 0.97 of the time on bands of 4 to 512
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
  error bars of 1e-4, MaxEnt is 2 to 3 times more accurate, and on the Gaussian
  peaks of ACT100 at 1e-4 StochSK is 1.3 times more accurate. At 1e-3 this
  model is level with MaxEnt on a single Gaussian and ahead on ACT100. The intervals hold in both cases. A Gaussian can also draw the
  warning about narrow lines, which is wrong for it: the fit uses its narrowest
  poles to make the core of the Gaussian.
- **A few sharp lines at β near 2 that are not stated to be discrete.** The
  lines are read as peaks. MaxEnt is about 1.1 times more accurate, and the 90%
  intervals hold the exact weight 0.70 of the time. With the statement the two
  are level and the intervals hold 0.96 of the time. The first table is
  affected too: on the DQMC dimer at β = 2, from 25 to 400 bins, its 90%
  intervals hold 0.67 to 0.93 of the time without the statement and 0.93 to
  1.00 with it. The report asks whether the system is a finite cluster on
  every one of these subsets.
- **The second fit does not help everywhere.** Against the first fit alone, the
  error of the mean spectrum is 0.80 on lattice spectra and on the Gaussian
  peaks of ACT100, and 0.91 on the basic spectra. It is larger on lattice
  spectra at β = 8 with error bars of 1e-2 (1.09), on two Lorentzians at two of
  four settings (1.12 and 1.26), and on the eight narrow-peak tests of ACT100
  that the report does not flag (1.08). On bands of unresolved lines it is
  level. No reading of the data was found that says where it loses.
  `--no-second-fit` gives the first fit.
- **The intervals are wider than they need to be on smooth spectra.** They
  span two fits. In the first table the 50% interval holds the exact weight
  0.65 to 0.74 of the time, and the 90% interval 0.96 to 0.99. This is with
  correlated noise and its covariance. With independent noise of one size at
  every τ they hold at about the stated level: 0.48 to 0.71 and 0.88 to 0.97.
- **Lines too close for the data to separate.** One fitted line stands in for
  the group, and MaxEnt's broad peak can be the closer of the two, by up to 2
  times on the worst case judged.
- **Bins that are far from Gaussian.** In DQMC at low temperature most bins
  sit close together and a rare one lies far out. An error bar taken from few
  such bins is too small. The report checks the bins and warns. Two runs of
  clusters at β = 8 were continued from 25 to 200 of their 400 bins, and the
  report warned on every subset. The 90% intervals of the first table held
  the exact weight 0.85 to 0.98 of the time on the dimer. On the ring they
  held 0.84 and 0.87 at 100 and 200 bins, and 0.71 and 0.67 at 25 and 50. With
  sharp edges the 90% intervals held 0.57 to 0.76 of the time. Stated to be
  discrete, the two ranges are 0.62 to 0.89 and 0.60 to 0.95. On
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
  computed: on 19 to 26 of the 384 Holstein runs, depending on the load of the
  machine, the solver gave up on some windows, and the report says which. All
  of them are at β of 14 or more with relative error bars near 1e-4 or below.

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
│   ├── fitting.py            # the fit stage of the report
│   ├── models/               # flow model, positive form, encoder, VAE
│   ├── physics/              # kernel, poles → G(τ), least squares, positivity
│   ├── data/                 # readers, covariance, training priors, exact models
│   ├── evaluation/           # the evaluation suite and its two data files
│   ├── benchmark/            # MaxEnt and DEAC drivers
│   └── cli.py                # the poleflow command
├── scripts/run_gates.sh      # every judge of the report, for one checkpoint
├── scripts/step3/            # training recipe and the judges of the current model
├── scripts/acflow/           # ACFlow's solvers on the same data (Julia)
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
certificate), the readers, the fit, and the report. It takes one to two
minutes on a fresh clone. The tests of the report need trained checkpoints at
fixed paths under `out/` (named in the tests), which are not published, and
are skipped without them.

## References

References, including the closest published prior work, are in
[`docs/DESIGN.md`](docs/DESIGN.md).

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT.
