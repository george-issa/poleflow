# Figures

Four reconstructions, each next to established methods on the same data. In all of them the blue
curve is the mean of the samples of poleflow and the blue band holds 90% of them. No spectrum was
picked by its result: each figure shows fixed families or every case of its run.

| File | Spectra | Next to |
|---|---|---|
| [`lattice_spectra.pdf`](lattice_spectra.pdf) | Six lattice models with exact answers (band edges, van Hove peaks, a gap), β = 8, error bars 10⁻³ | StochSK and MaxEnt of ACFlow |
| [`peaks.pdf`](peaks.pdf) | One to three Lorentzians, one to three Gaussians and pole sets, drawn at random, the first two of each, β = 8, error bars 10⁻³ | MaxEnt (ana_cont) |
| [`line_spectra.pdf`](line_spectra.pdf) | Twelve exactly diagonalised models, whose spectra are lines, stated to be discrete, β = 8, error bars 10⁻³ | MaxEnt (ana_cont) |
| [`holstein_dqmc.pdf`](holstein_dqmc.pdf) | Measured DQMC bins of the Holstein model at half filling, nine runs. No exact answer exists | SmoQyDEAC and MaxEnt (ana_cont) |

The two numbers in a panel of `peaks.pdf` and `line_spectra.pdf` are the errors W₁ of poleflow
(blue) and of MaxEnt (green): the area between the reconstructed and the exact cumulative weight.

All four are drawn by `scripts/figures/reconstructions.py` from the stored results of the judges;
its first lines give the commands. The numbers behind the tables of the main README come from the
judges themselves (`scripts/judges/run_gates.sh`), which write their own figures beside their
results in `out/`.
