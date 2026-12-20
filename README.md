# PoleFlow

[![tests](https://github.com/george-issa/poleflow/actions/workflows/tests.yml/badge.svg)](https://github.com/george-issa/poleflow/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/poleflow)](https://pypi.org/project/poleflow/)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![license](https://img.shields.io/github/license/george-issa/poleflow)](LICENSE)

**Spectral functions from quantum Monte Carlo, with error bars that were
tested.**

PoleFlow takes the imaginary-time Green's function G(τ) of a QMC run and
returns the spectral function A(ω). It says how much of the answer the data
fix, and it warns when the answer cannot be relied on.

![Six lattice spectra with exact answers, next to StochSK and MaxEnt](figures/lattice_spectra.png)

Six lattice models with exact answers. Black is the exact spectrum and blue is
PoleFlow with its 90% band. The numbers are the errors of the three methods on
the same data, the lowest in bold.

## Why use it

- **Its error bars were checked.** On 1096 spectra with exact answers, the
  stated 90% intervals hold the exact value 96% to 99% of the time.
- **It is more accurate.** On exact lattice spectra its error is a third of
  that of StochSK and a quarter of that of MaxEnt.
- **It is fast.** 20 s to 5 min on a laptop, without a GPU. At β = 8 a run
  takes 17 to 68 s where StochSK takes 13 to 20 min.
- **There is nothing to tune.** No default model and no regularisation
  parameter. One trained model serves every temperature from β = 1 to 20.
- **It says when not to trust it.** Bins that are far from Gaussian, features
  narrower than the model was trained on, inputs outside its range: the report
  prints a warning for each.

## Quick start

```bash
pip install "poleflow[plot]"
poleflow continue --bins bins.txt --beta 8.0 --checkpoint poleflow.pt --figure report.png
```

`bins.txt` is a text file with one row per bin and one column per time slice,
τ = 0 … β. That file and β are all it needs.

**The checkpoint.** The trained model, `poleflow.pt`, is not published yet and
will come with the paper. Until then it can be trained in a clone with one
command, `sh scripts/train/run_training.sh`, in about seven hours on a laptop.

## What you get

![The figure of the report for a DQMC run of the Holstein model](figures/report_example.png)

This is `report.png` for a real DQMC run that comes with the package: the
Holstein model at half filling (Ω = 1, λ = 0.325, β = 8, 400 bins). It took
36 s and drew no warning.

- **Top left: the spectrum.** PoleFlow draws 200 spectra and keeps those that
  fit the data. The line is their mean and the band holds 90% of them. The
  bars under the axis show the width the data can resolve: detail finer than a
  bar comes from the trained model, not from the data.
- **Bottom left: the weight in each window the data resolve.** Blue is the
  interval of PoleFlow. Grey is the range allowed by the data alone, for any
  spectrum that fits, with no trained model. This is the statement that was
  tested, and the one to quote.
- **Top right: the fit.** How well each sample fits the bins. A value of 1 is
  as good as the noise allows.
- **Bottom right: seven fixed windows with sharp edges.** These intervals rest
  more on the trained model, and the grey bars show by how much.

The same numbers are printed as a table and saved in `report.npz` and a JSON
file. To run this example, write the bins of the run first:

```python
import numpy as np
from importlib.resources import files

run = files("poleflow.evaluation") / "fixtures" / "holstein_b8_w1_n1_l0325.npz"
np.savetxt("bins.txt", np.load(run)["bins"])       # 400 bins, 81 time slices
```

From Python:

```python
from poleflow.data import read_text_bins
from poleflow.models.flow import load_flow
from poleflow.posterior import continue_measured

report = continue_measured(load_flow("poleflow.pt"), read_text_bins("bins.txt", beta=8.0))
print(report.summary())
report.plot("report.png")
curve = report.curve()                # mean, q05, q95 on report.omega
```

[docs/USAGE.md](docs/USAGE.md) has the input formats, every line of the
report, the output files and the options, among them `--discrete` for atoms,
molecules and finite clusters.

## Results

All numbers are on spectra with exact answers. The full tables are in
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
against both methods, at every setting judged. Neither of the other two
methods states an interval.

![Error and time per test next to StochSK and MaxEnt of ACFlow](figures/accuracy.png)

**Where it is not ahead.** At error bars of 10⁻⁴ StochSK has the lower W₁ on
the Gaussian peaks of ACT100 (0.029 against 0.038) and is level on narrow
peaks and on line spectra. On a single Gaussian at 10⁻⁴ MaxEnt is 2 to 3
times more accurate.

## How it works

```
G(τ) bins ──▶ flow model ──▶ 200 pole sets ──▶ fit each to the data ──▶ report
 any β, Δτ    (trained)       (samples)        (least squares)
```

Many different spectra reproduce the same G(τ) within its error bars. A method
that returns one curve hides this. PoleFlow returns many and reports what they
agree on.

1. A trained flow model draws 200 spectra given the measured G(τ). Each is a
   sum of up to 12 poles, so there is no frequency grid.
2. Each one is fitted to the data by least squares, starting from where the
   model put it.
3. The samples that fit within the noise are kept.
4. The report gives what they agree on, next to the range allowed by the data
   alone.

The model is a transformer of one million parameters, trained by flow matching
on pole mixtures, smooth bands and exactly solvable models. The parts are in
[docs/USAGE.md](docs/USAGE.md#model) and the reasons for them in
[docs/DESIGN.md](docs/DESIGN.md).

## Range and limits

Fermionic G(τ), β from 1 to 20, relative error bars from 1e-5 to 3e-2, Δτ from
0.02 to 0.5, up to 401 time slices. Outside this range the report prints a
warning.

- Fermionic G(τ) only. No bosonic correlators, no self-energies.
- The intervals rest on the trained model. They were tested on the spectra of
  [docs/RESULTS.md](docs/RESULTS.md) and say nothing about a spectrum unlike
  all of them. The range allowed by the data alone does not have this limit.
- A single sample can dip below zero and is not a spectrum to plot. The mean
  and the window weights are what was tested.
- On DQMC runs in an ordered phase at low temperature the bins are far from
  Gaussian. The report warns and gives no answer to rely on.

Every known limit is in [docs/LIMITS.md](docs/LIMITS.md) with its measurement.

## More

- [docs/USAGE.md](docs/USAGE.md): the input, the report, the options, the checkpoint
- [docs/RESULTS.md](docs/RESULTS.md): every table of the tests
- [docs/LIMITS.md](docs/LIMITS.md): what it gets wrong or cannot do
- [docs/DESIGN.md](docs/DESIGN.md): the design, the reasons and the references
- [figures/](figures/README.md): reconstructions next to MaxEnt, StochSK and SmoQyDEAC
- [CONTRIBUTING.md](CONTRIBUTING.md): the layout of the repository and the tests

The first model of this project was a variational autoencoder. What changed is
in [docs/FLOW_VS_VAE.md](docs/FLOW_VS_VAE.md), and its code is at the tag
`v0.2.0`.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT.
