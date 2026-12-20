# PoleFlow

[![tests](https://github.com/george-issa/poleflow/actions/workflows/tests.yml/badge.svg)](https://github.com/george-issa/poleflow/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/poleflow)](https://pypi.org/project/poleflow/)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![license](https://img.shields.io/github/license/george-issa/poleflow)](LICENSE)

Analytic continuation of imaginary-time Green's functions G(τ) from quantum
Monte Carlo to real-frequency spectral functions A(ω), with error bars that
were tested against exact answers.

![Six lattice spectra with exact answers, next to StochSK and MaxEnt](figures/lattice_spectra.png)

Six lattice models with exact answers, at β = 8 and relative error bars of
10⁻³. The numbers in each panel are the errors W₁ of the three methods on the
same data, the lowest in bold.

[Usage](docs/USAGE.md) · [Results](docs/RESULTS.md) · [Known limits](docs/LIMITS.md) · [Design](docs/DESIGN.md) · [Figures](figures/README.md)

## Overview

Extracting A(ω) from G(τ) is an ill-posed inverse problem: many different
spectra reproduce the same G(τ) within its error bars. A method that returns
one curve hides this. PoleFlow draws 200 spectra, keeps those that fit the
data, and reports what they agree on:

- **A spectrum with its band.** The mean of the samples and the band that
  holds 90% of them.
- **The spectral weight in each frequency window the data can resolve**, with
  50% and 90% intervals. These intervals are the tested statement.
- **The range of that weight allowed by the data alone**, for any
  non-negative, normalised spectrum that fits. This uses no trained model.

One trained model of one million parameters serves every β from 1 to 20 and
every time grid in its range. There is no default model to choose and no
regularisation parameter to set. A run takes 20 s to 5 min on a laptop,
without a GPU.

The trained checkpoint is not published yet and will come with the paper.
Until then the model can be trained from nothing with one command (see
[Checkpoint](#checkpoint)).

## Results

All numbers are on spectra with exact answers. The full tables, the other
settings and a DQMC dataset of 384 Holstein runs are in
[docs/RESULTS.md](docs/RESULTS.md).

**The intervals hold.** On 1096 spectra with exact weights (β from 1 to 20,
error bars from 10⁻⁵ to 10⁻², Δτ from 0.02 to 0.5) the 90% intervals hold the
exact weight 96% to 99% of the time, and 94% to 100% in every single setting.
The range allowed by the data alone held the exact weight in every one of the
8346 windows where it was computed.

![How often the stated intervals hold the exact weight](figures/intervals.png)

**The error is lower than that of the established methods.** W₁ is the area
between the reconstructed and the exact cumulative weight (lower is better).
At relative error bars of 10⁻³, next to the solvers of
[ACFlow](https://github.com/huangli712/ACFlow) on the same data:

| W₁ of the spectrum | PoleFlow | StochSK | MaxEnt |
|---|---|---|---|
| exact lattice spectra, β = 8 | **0.076** | 0.254 | 0.327 |
| exactly diagonalised line spectra, β = 8 | **0.234** | 0.344 | 0.363 |
| ACT100, Gaussian peaks, β = 20 | **0.080** | 0.091 | 0.172 |
| ACT100, narrow peaks, β = 20 | **0.142** | 0.157 | 0.336 |
| time per test at β = 8 | 17 to 68 s | 13 to 20 min | 1 to 3 s |

On lattice spectra PoleFlow has the lower error on 19 or 20 of 20 spectra
against both methods, at every setting judged. The error of the weight in the
windows the data resolve is 2.5 to 3.5 times lower than that of MaxEnt in all
four rows. It is half that of StochSK on the lattice and line spectra and
level with it on ACT100. Neither of the other two methods states an interval.

![Error and time per test next to StochSK and MaxEnt of ACFlow](figures/accuracy.png)

**Where it is not ahead.** At error bars of 10⁻⁴ StochSK has the lower W₁ on
the Gaussian peaks of ACT100 (0.029 against 0.038) and is level on narrow
peaks and on line spectra. On a single Gaussian at 10⁻⁴ MaxEnt is 2 to 3
times more accurate. These and the other limits are measured in
[docs/LIMITS.md](docs/LIMITS.md).

## Setup

```bash
pip install "poleflow[plot]"
```

`[plot]` adds matplotlib for the figure of the report. From a clone, with the
tests:

```bash
git clone https://github.com/george-issa/poleflow && cd poleflow
conda env create -f environment.yml && conda activate poleflow
pip install -e ".[dev]"
```

Python 3.10 or later. Without conda, `python -m venv venv && source
venv/bin/activate` in place of the second line.

## Usage

The input is a text file of bins: one row per bin, one column per time slice,
τ = 0 … β. Two DQMC runs come with the package. This writes the bins of one of
them, the Holstein model at half filling (Ω = 1, λ = 0.325, β = 8, 400 bins):

```python
import numpy as np
from importlib.resources import files

run = files("poleflow.evaluation") / "fixtures" / "holstein_b8_w1_n1_l0325.npz"
np.savetxt("holstein_bins.txt", np.load(run)["bins"])       # 400 bins, 81 time slices
```

```bash
poleflow continue --bins holstein_bins.txt --beta 8.0 --checkpoint poleflow.pt \
                  --out report.npz --figure report.png
```

It takes 36 s on a laptop and prints

```
posterior from 198 of 200 samples (99% accepted, ...)
  fit      : chi2 / target median 1.14 [0.69, 1.78]
  resolution: the data hold 23 independent numbers about the spectrum. They resolve 0.3 in frequency at omega = 0 (0.76 pi/beta) and 41% of |omega| away from it.
  weight per window, edges as soft as that resolution (the +- after an edge is its width):
    window                              allowed by the data alone  |  posterior 5-95%
    below -15 ± 5.6                     0.000-0.002              |  0.000-0.000
    -15 ± 5.6 to -5.8 ± 2.2             0.035-0.046              |  0.041-0.042
    -5.8 ± 2.2 to -2.1 ± 0.97           0.250-0.269              |  0.258-0.260
    -2.1 ± 0.97 to -0.43 ± 0.42         0.179-0.193              |  0.185-0.186
    -0.43 ± 0.42 to 0.43 ± 0.42         0.023-0.031              |  0.027-0.028
    0.43 ± 0.42 to 2.1 ± 0.97           0.180-0.194              |  0.186-0.188
    2.1 ± 0.97 to 5.8 ± 2.2             0.249-0.267              |  0.256-0.259
    5.8 ± 2.2 to 15 ± 5.6               0.036-0.045              |  0.041-0.042
    above 15 ± 5.6                      0.000-0.001              |  0.000-0.000
  ...
  warnings : none
```

and `report.png`:

![The figure of the report for this run](figures/report_example.png)

The figure draws the mean of the samples and their 90% band. Bars under the
axis show the width the data resolve at that frequency: detail finer than a
bar comes from the prior, not from the data. The band is taken at each
frequency separately, so it is not an error bar to integrate. The statement to
rely on is the weight per window, in the table and in the lower left panel.

The report warns when it cannot be relied on: bins that are far from Gaussian,
lines narrower than the model was trained on, inputs outside the trained
range. No exact answer exists for this run. The same command on a run that has
one, the Hubbard dimer, is in [docs/USAGE.md](docs/USAGE.md) with the exact
weights next to the report.

From Python:

```python
from poleflow.data import read_text_bins
from poleflow.models.flow import load_flow
from poleflow.posterior import continue_measured

flow = load_flow("poleflow.pt")
bins = read_text_bins("holstein_bins.txt", beta=8.0)
report = continue_measured(flow, bins)
print(report.summary())
report.save("report.npz")             # and report.npz.json
report.plot("report.png")
curve = report.curve()                # mean, q05, q95 on report.omega
```

[docs/USAGE.md](docs/USAGE.md) has the input formats and their checks, every
line of the report, the output files, the readers for SmoQyDQMC directories,
and the options: `--discrete` for atoms, molecules and finite clusters,
`--positive`, `--no-second-fit`, `--edges`, `--sigma-floor`.

### Checkpoint

The trained model has the name of the package, PoleFlow. Its checkpoint is
not published yet and will come with the paper, so the commands above cannot
be run from a fresh clone today. Every number here is from that checkpoint.

The model can be trained from nothing with one command:

```bash
sh scripts/train/run_training.sh
```

It builds the bank of pole labels, trains the flow, runs the calibration and
writes the packed file. On a laptop with an Apple GPU this takes about seven
hours. The tables are then to be checked on the result with
`scripts/judges/run_gates.sh` (see [docs/USAGE.md](docs/USAGE.md)).

## Model

```
G(τ) bins ──▶ flow model ──▶ 200 pole sets ──▶ fit each to the data ──▶ report
 any β, Δτ    (trained)       (samples)        (least squares)
```

1. A trained flow model draws 200 spectra given the measured G(τ). Each
   spectrum is a sum of up to 12 poles in the lower half-plane,

   $$A(\omega) = -\frac{1}{\pi} \sum_p \text{Im}\!\left(\frac{r_p}{\omega - z_p}\right),$$

   evaluated at any ω. There is no frequency grid in training or in inference.
2. Each one is fitted to the data by least squares against the covariance of
   the bins, starting from where the model put it.
3. The samples that fit within the noise are kept.
4. The report gives the weight in the windows the data resolve, with its
   intervals, next to the range allowed by the data alone.

The encoder is a transformer with one token per time slice, and the flow is a
transformer over the pole tokens, trained by flow matching on pole mixtures,
smooth bands and exactly solvable models. In the variables τ/β and βω the
fermionic kernel does not contain β, which is why one set of weights serves
every temperature. Causality, the norm and the 1/ω² tail hold for every
sample by construction. The parts are described in
[docs/USAGE.md](docs/USAGE.md#model) and the reasons for them in
[docs/DESIGN.md](docs/DESIGN.md).

## Trained range

Fermionic G(τ), β from 1 to 20, relative error bars from 1e-5 to 3e-2, Δτ from
0.02 to 0.5, up to 401 time slices. Outside this range the report prints a
warning.

## Known limits

- Fermionic G(τ) only. No bosonic correlators, no self-energies.
- The intervals are a posterior under the training prior. They are tested on
  the spectra of [docs/RESULTS.md](docs/RESULTS.md) and say nothing about a
  spectrum unlike all of them. The range allowed by the data alone does not
  have this limit.
- For a system with many lines that the data do not resolve (a cluster, a
  small lattice), read the first table of the report. The intervals of the
  second table, with sharp edges, are then too narrow.
- A single sample can dip below zero and is not a spectrum to plot. The mean
  and the window weights are what was tested.
- On DQMC runs in an ordered phase at low temperature the bins are far from
  Gaussian. The report warns and gives no answer to rely on.

Each of these, and six more, is in [docs/LIMITS.md](docs/LIMITS.md) with its
measurement.

## Repository layout

```
poleflow/
├── src/poleflow/
│   ├── posterior.py          # the posterior report
│   ├── fitting.py            # the fit stage of the report
│   ├── resolution.py         # the windows the data resolve
│   ├── models/               # flow model, encoder, positive form
│   ├── physics/              # kernel, poles → G(τ), least squares, positivity
│   ├── data/                 # readers, covariance, training prior, exact models
│   ├── evaluation/           # test spectra of the judges and two DQMC data files
│   ├── benchmark/            # MaxEnt on the same data (vendored ana_cont)
│   └── cli.py                # the poleflow command
├── scripts/train/            # the training recipe: run_training.sh
├── scripts/judges/           # the judges of the report: run_gates.sh runs them all
├── scripts/actest/           # ACT100
├── scripts/acflow/           # ACFlow's solvers on the same data (Julia)
├── scripts/dqmc/             # DQMC runs of exactly solvable clusters (Julia) and their judges
├── scripts/figures/          # draws figures/
├── scripts/release/          # the README of the package on PyPI
├── figures/                  # reconstructions next to established methods, and the two summaries
├── docs/                     # USAGE, RESULTS, LIMITS, DESIGN, TRAINING (the record), FLOW_VS_VAE
└── tests/
```

## Tests

```bash
pytest -n auto
```

The suite checks the physics (kernel, sum rules, causality, the positivity
certificate), the readers, the training prior, the fit, and the report. It
takes one to two minutes on a fresh clone. The tests of the report need trained checkpoints at
fixed paths under `out/` (named in the tests), which are not published, and
are skipped without them.

## References

References, including the closest published prior work, are in
[`docs/DESIGN.md`](docs/DESIGN.md). The first model of this project was a
variational autoencoder; what changed is in
[`docs/FLOW_VS_VAE.md`](docs/FLOW_VS_VAE.md), and its code is at the tag
`v0.2.0`.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT.
