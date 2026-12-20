# Usage

How to give the data, how to read the report, the options of the fit and the
checkpoint. The short version, with a run that draws no warning, is in the
[README](../README.md). The example here is a harder run with an exact answer.

## Running the report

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
  options of the fit below).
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

## Atoms, molecules and finite clusters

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
than without (see the table of DQMC runs in [RESULTS.md](RESULTS.md)).

Without the statement, zero-width lines are fitted only when the data reject
peaks of the model's minimum width. This happens at relative error bars near
1e-5, and the report says so in a warning.

## Two options of the fit

**`--no-second-fit`.** Where the report flags nothing narrow, every sample is
fitted a second time, held more firmly to where the model put it. This is the
default because it lowers the error of the mean spectrum on smooth spectra
(see [RESULTS.md](RESULTS.md)), and it takes up to twice as long. With this option the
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

## Checkpoint

The trained model has the name of the package, poleflow. Its checkpoint is
not published yet and will come with the paper, so the commands above cannot
be run from a fresh clone today. Every number in the README and in
[RESULTS.md](RESULTS.md) is from that checkpoint, which the record in
[TRAINING.md](TRAINING.md) calls `F3L_60k_s1`.

A checkpoint is the weights (`.pt`) and a band table, the file
`<checkpoint>.bands.json` beside it or the same table inside the `.pt`
(`scripts/train/pack_checkpoint.py` writes the two as one file). Without the
table the second table of the report states plain sample quantiles and says
so. `poleflow info --checkpoint poleflow.pt` shows whether a table is there.

The model can be trained from nothing with one command,
`sh scripts/train/run_training.sh`: it builds the bank of pole labels, trains
the flow (seed 1, 60000 steps), runs the calibration on held-out draws of the
training prior, fits the band table and writes the packed file. On a laptop
with an Apple GPU this takes about seven hours. `DEVICE=cuda` runs it on a
CUDA GPU, which has not been tried yet. The same seed does not give the same
weights bit for bit on another machine or version, so the tables of
[RESULTS.md](RESULTS.md) are to be checked on the result with
`scripts/judges/run_gates.sh`.

## Trained range

Fermionic G(τ), β from 1 to 20, relative error bars from 1e-5 to 3e-2, Δτ from
0.02 to 0.5, up to 401 time slices. Outside this range the report prints a
warning. The relative error bar is the error bar of G(τ) over the largest
value of G, and the report takes its median over the time slices.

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
  table belongs to the checkpoint (see Checkpoint above).
- **Range allowed by the data alone** — two linear programs per window over
  all non-negative, normalised spectra whose G(τ) stays within the error bars.

Every sample satisfies these by construction: causality (all poles in the
lower half-plane), weights that sum to the measured norm, a zero sum of the
imaginary parts of the residues (the 1/ω² tail), and a minimum width for every
pole that is not a zero-width line. The minimum width is 0.1π/β. Where the
data ask for narrower features the report lowers it by a factor of 4 and says
so in a warning. Positivity of A(ω) at every ω is not imposed on the samples
(see [LIMITS.md](LIMITS.md)). The reasons for each choice are in
[DESIGN.md](DESIGN.md).
