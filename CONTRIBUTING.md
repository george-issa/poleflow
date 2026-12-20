# Contributing

## Setup

```bash
conda env create -f environment.yml
conda activate poleflow
pip install -e ".[dev]"
pytest -n auto
```

The tests take one to two minutes on a fresh clone, and 10 to 25 minutes
with the trained checkpoints in place: the tests of the posterior report need
them at fixed paths under `out/` (named in the tests) and are skipped without
them.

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

## Reporting a problem

Open an issue. For a result that looks wrong, include the printed report and
the `.json` written next to the output: they hold everything needed to
reproduce the run except the bins.

## Changing the model or the report

A change to the model, the fit or the report is judged on known answers before
it is merged. The judges are in `scripts/judges/` (`run_gates.sh` runs all of them), and the record of what was
measured is `docs/TRAINING.md`. A result is added to that record with the
script that produced it and a figure.

- Compare against exact answers, not against the previous checkpoint.
- Count how often the stated intervals hold the exact weight, per setting.
- Keep the negative results. They are listed in `docs/TRAINING.md` so that
  they are not tried again.

## Versions

The version is `__version__` in `src/poleflow/__init__.py`. A release is a tag
`vX.Y.Z` on `main` with a section in `CHANGELOG.md`; the tag builds the
package, publishes it on PyPI and opens the GitHub release.
