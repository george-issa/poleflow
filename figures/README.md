# Figures

Two summaries of the tests against exact answers, four reconstructions next to established methods
on the same data, and the figure of one report. Every figure is here as PDF and as PNG.

## Summaries

![How often the stated intervals hold the exact weight](intervals.png)

[`intervals.pdf`](intervals.pdf): how often the stated 50% and 90% intervals, and the range allowed
by the data alone, hold the exact weight in the windows the data resolve. The dashed lines are the
stated levels.

![Error and time per test next to StochSK and MaxEnt of ACFlow](accuracy.png)

[`accuracy.pdf`](accuracy.pdf): the error W₁ of the spectrum, the error of the weight in the windows
the data resolve, and the time per test, for PoleFlow, StochSK and MaxEnt of ACFlow on the same
data. ACT100 is at β = 20, the exact spectra at β = 8.

Both are drawn by `scripts/figures/summary.py` from the stored results of the judges. The tables
behind them are in [`docs/RESULTS.md`](../docs/RESULTS.md).

## Reconstructions

In all four the blue curve is the mean of the samples of PoleFlow and the blue band holds 90% of
them. No spectrum was picked by its result: each figure shows fixed families or every case of its
run.

| File | Spectra | Next to |
|---|---|---|
| [`lattice_spectra.pdf`](lattice_spectra.pdf) | Six lattice models with exact answers (band edges, van Hove peaks, a gap), β = 8, error bars 10⁻³ | StochSK and MaxEnt of ACFlow |
| [`peaks.pdf`](peaks.pdf) | One to three Lorentzians, one to three Gaussians and pole sets, drawn at random, the first two of each, β = 8, error bars 10⁻³ | MaxEnt (ana_cont) |
| [`line_spectra.pdf`](line_spectra.pdf) | Twelve exactly diagonalised models, whose spectra are lines, stated to be discrete, β = 8, error bars 10⁻³ | MaxEnt (ana_cont) |
| [`holstein_dqmc.pdf`](holstein_dqmc.pdf) | Measured DQMC bins of the Holstein model at half filling, nine runs. No exact answer exists | SmoQyDEAC and MaxEnt (ana_cont) |

The numbers in the corner of a panel are the errors W₁ of the methods, each beside the line of its
method, the lowest in bold. W₁ is the area between the reconstructed and the exact cumulative
weight. It counts weight wherever it lies, also outside the frame: in the first panel of
`peaks.pdf` the two curves agree inside the frame and differ in the tails of the Lorentzian, which
is where the two errors come from. With MaxEnt on a mesh twice as wide (±30, the range the error
is taken on) its errors in that figure fall by 1% to 23% and the order of the two methods stays
the same in every panel.

The blue band is the band of the samples at each frequency. It is not the tested statement of the
report: that is the weight in the windows the data resolve, which the tables of
[`docs/RESULTS.md`](../docs/RESULTS.md) count against exact answers. At a sharp feature (a van Hove peak, a band edge, two peaks closer
than the data resolve) the exact curve leaves the band.

One theme: 6.75 in wide (the text width of a two-column conference page), text set by LaTeX in
Times, fonts embedded as Type 1; PoleFlow is the thick blue line, the exact answer is black, a
stochastic method (StochSK, SmoQyDEAC) the thin orange line, MaxEnt the dashed green one.

All four are drawn by `scripts/figures/reconstructions.py` from the stored results of the judges;
its first lines give the commands. Without LaTeX the script sets the text in STIX. The numbers
behind the tables of [`docs/RESULTS.md`](../docs/RESULTS.md) come from the judges themselves
(`scripts/judges/run_gates.sh`), which write their own figures beside their results in `out/`.

![Six lattice spectra with exact answers](lattice_spectra.png)

![Lorentzians, Gaussians and pole sets](peaks.png)

![Twelve exactly diagonalised models](line_spectra.png)

![Nine DQMC runs of the Holstein model](holstein_dqmc.png)

## The figure of a report

![The figure of the report on a Holstein DQMC run](report_example.png)

`report_example.png` is what `poleflow continue --figure` writes for the Holstein run of the main
README (Ω = 1, λ = 0.325, β = 8, 400 bins): the spectrum with its band and the width the data
resolve, the misfit of the samples, and the weight per window in the two tables of the report.
