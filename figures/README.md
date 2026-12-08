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

The numbers in the corner of a panel are the errors W₁ of the methods, each beside the line of its
method, the lowest in bold. W₁ is the area between the reconstructed and the exact cumulative
weight. It counts weight wherever it lies, also outside the frame: in the first panel of
`peaks.pdf` the two curves agree inside the frame and differ in the tails of the Lorentzian, which
is where the two errors come from. With MaxEnt on a mesh twice as wide (±30, the range the error
is taken on) its errors in that figure fall by 1% to 23% and the order of the two methods stays
the same in every panel.

The blue band is the band of the samples at each frequency. It is not the tested statement of the
report: that is the weight in the windows the data resolve, which the tables of the main README
count against exact answers. At a sharp feature (a van Hove peak, a band edge, two peaks closer
than the data resolve) the exact curve leaves the band.

One theme: 6.75 in wide (the text width of a two-column conference page), text set by LaTeX in
Times, fonts embedded as Type 1; poleflow is the thick blue line, the exact answer is black, a
stochastic method (StochSK, SmoQyDEAC) the thin orange line, MaxEnt the dashed green one.

All four are drawn by `scripts/figures/reconstructions.py` from the stored results of the judges;
its first lines give the commands. Without LaTeX the script sets the text in STIX. The numbers
behind the tables of the main README come from the judges themselves
(`scripts/judges/run_gates.sh`), which write their own figures beside their results in `out/`.
