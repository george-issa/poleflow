# Figures: model `F3L_60k_s1`

Built 2026-12-04 by `python scripts/figures/build.py F3L_60k_s1 figures firm`. Read in folder order: what the model reconstructs when the answer is known, what it does on real DQMC bins, whether its error bars hold, and the checks behind those.

Error throughout is the area between the reconstructed and the exact cumulative spectral weight (W1, in units of omega; lower is better). "Relative error bar" is the error bar of G(tau) over its largest value.

## 1_known_answers

Spectra with an exact answer, given noise and continued with `continue_posterior` at its defaults (the report of `poleflow continue`, here for a G(tau) with given error bars) and with MaxEnt on the same data. Blue: the curve the report's figure draws, the mean of the samples and their 90% band. Its area is the whole spectral weight. Grey: MaxEnt. Black: exact. Panel titles give the error of each; a red title marks a spectrum where MaxEnt is the lower.

On line spectra the band is clipped where it towers over the rest; the error is taken on the cumulative weight, which does not have this problem. "Narrow lines flagged" in a title means the report warned that the data favour lines narrower than the model was trained on, and states wider window intervals for them.

| setting | lattice spectra: this model / MaxEnt | lower on | line spectra: this model / MaxEnt | lower on |
|---|---|---|---|---|
| beta = 8, relative error bar 0.001 | 0.068 / 0.229 | 20 of 20 | 0.208 / 0.280 | 10 of 12 |
| beta = 8, relative error bar 0.0001 | 0.029 / 0.172 | 19 of 20 | 0.124 / 0.124 | 6 of 12 |
| beta = 8, relative error bar 0.01 | 0.343 / 0.578 | 19 of 20 | 0.515 / 0.702 | 11 of 12 |
| beta = 2, relative error bar 0.001 | 0.104 / 0.465 | 19 of 20 | 0.367 / 0.323 | 5 of 12 |
| beta = 16, relative error bar 0.001 | 0.072 / 0.213 | 20 of 20 | 0.181 / 0.333 | 12 of 12 |

The line spectra again with the spectrum stated to be discrete (`--discrete`), which these are: features at the model's minimum width are then fitted as zero-width lines, drawn as blue bars on the scale of the exact lines.

| setting | line spectra, stated discrete: this model / MaxEnt | lower on | fitted with zero-width lines |
|---|---|---|---|
| beta = 8, relative error bar 0.001 | 0.156 / 0.280 | 11 of 12 | 11 of 12 |
| beta = 8, relative error bar 0.0001 | 0.062 / 0.124 | 10 of 12 | 11 of 12 |
| beta = 8, relative error bar 0.01 | 0.487 / 0.702 | 11 of 12 | 9 of 12 |
| beta = 2, relative error bar 0.001 | 0.295 / 0.323 | 6 of 12 | 7 of 12 |
| beta = 16, relative error bar 0.001 | 0.147 / 0.333 | 12 of 12 | 10 of 12 |

**lattice_beta8_errorbar0.001.png**

![lattice_beta8_errorbar0.001.png](1_known_answers/lattice_beta8_errorbar0.001.png)

**lines_beta8_errorbar0.001.png**

![lines_beta8_errorbar0.001.png](1_known_answers/lines_beta8_errorbar0.001.png)

**lines_stated_discrete_beta8_errorbar0.001.png**

![lines_stated_discrete_beta8_errorbar0.001.png](1_known_answers/lines_stated_discrete_beta8_errorbar0.001.png)

**lattice_beta8_errorbar0.0001.png**

![lattice_beta8_errorbar0.0001.png](1_known_answers/lattice_beta8_errorbar0.0001.png)

**lines_beta8_errorbar0.0001.png**

![lines_beta8_errorbar0.0001.png](1_known_answers/lines_beta8_errorbar0.0001.png)

**lines_stated_discrete_beta8_errorbar0.0001.png**

![lines_stated_discrete_beta8_errorbar0.0001.png](1_known_answers/lines_stated_discrete_beta8_errorbar0.0001.png)

**lattice_beta8_errorbar0.01.png**

![lattice_beta8_errorbar0.01.png](1_known_answers/lattice_beta8_errorbar0.01.png)

**lines_beta8_errorbar0.01.png**

![lines_beta8_errorbar0.01.png](1_known_answers/lines_beta8_errorbar0.01.png)

**lines_stated_discrete_beta8_errorbar0.01.png**

![lines_stated_discrete_beta8_errorbar0.01.png](1_known_answers/lines_stated_discrete_beta8_errorbar0.01.png)

**lattice_beta2_errorbar0.001.png**

![lattice_beta2_errorbar0.001.png](1_known_answers/lattice_beta2_errorbar0.001.png)

**lines_beta2_errorbar0.001.png**

![lines_beta2_errorbar0.001.png](1_known_answers/lines_beta2_errorbar0.001.png)

**lines_stated_discrete_beta2_errorbar0.001.png**

![lines_stated_discrete_beta2_errorbar0.001.png](1_known_answers/lines_stated_discrete_beta2_errorbar0.001.png)

**lattice_beta16_errorbar0.001.png**

![lattice_beta16_errorbar0.001.png](1_known_answers/lattice_beta16_errorbar0.001.png)

**lines_beta16_errorbar0.001.png**

![lines_beta16_errorbar0.001.png](1_known_answers/lines_beta16_errorbar0.001.png)

**lines_stated_discrete_beta16_errorbar0.001.png**

![lines_stated_discrete_beta16_errorbar0.001.png](1_known_answers/lines_stated_discrete_beta16_errorbar0.001.png)

**basic_spectra.png**

The basic spectra: one to three Lorentzians, one to three Gaussians, and pole sets with complex residues, drawn at random (10 each per setting), through the report and through MaxEnt.

One row per setting. Left: the cumulative-weight error over MaxEnt's, one point per spectrum, with the mean and its 95% interval; this measure is dominated by tails. Middle: the mean error of the weight in a frequency window, this model and MaxEnt. Right: share of windows whose exact weight lies inside the stated 50% and 90% intervals; dashes are nominal.

![basic_spectra.png](1_known_answers/basic_spectra.png)

**basic_spectra_examples.png**

Two examples of each basic spectrum at beta = 8, relative error bar 1e-3.

Blue: mean of the samples and 90% band. Grey: MaxEnt. Dashed: exact. A red title marks a spectrum where MaxEnt has the lower cumulative-weight error.

![basic_spectra_examples.png](1_known_answers/basic_spectra_examples.png)

**act100.png**

ACT100, the fixed test set of ACTest: its 40 fermionic spectra that are positive and normalised, at beta = 20 with 201 time points, through the report and through MaxEnt.

One point per test; below the line this model is closer. Left: the cumulative-weight error. Right: the mean error of the weight in the windows of the report's first table. Top: error bars of 1e-3. Bottom: 1e-4.

![act100.png](1_known_answers/act100.png)

**acflow_beta8_errorbar1e-3.png**

The 20 lattice and 24 line spectra with exact answers at beta = 8, with independent noise of 1e-3 at every time, through the report and through the solvers MaxEnt and StochSK of ACFlow.

The cumulative-weight error of each test, one group of bars per spectrum, on a logarithmic axis: lower is closer. Left: lattice spectra. Right: line spectra. The geometric mean of each method is in the legend. A missing bar is a test the solver did not finish.

![acflow_beta8_errorbar1e-3.png](1_known_answers/acflow_beta8_errorbar1e-3.png)

**acflow_beta8_errorbar1e-4.png**

The 20 lattice and 24 line spectra with exact answers at beta = 8, with independent noise of 1e-4 at every time, through the report and through the solvers MaxEnt and StochSK of ACFlow.

The cumulative-weight error of each test, one group of bars per spectrum, on a logarithmic axis: lower is closer. Left: lattice spectra. Right: line spectra. The geometric mean of each method is in the legend. A missing bar is a test the solver did not finish.

![acflow_beta8_errorbar1e-4.png](1_known_answers/acflow_beta8_errorbar1e-4.png)

**acflow_beta16_errorbar1e-3.png**

The 20 lattice and 24 line spectra with exact answers at beta = 16, with independent noise of 1e-3 at every time, through the report and through the solvers MaxEnt and StochSK of ACFlow.

The cumulative-weight error of each test, one group of bars per spectrum, on a logarithmic axis: lower is closer. Left: lattice spectra. Right: line spectra. The geometric mean of each method is in the legend. A missing bar is a test the solver did not finish.

![acflow_beta16_errorbar1e-3.png](1_known_answers/acflow_beta16_errorbar1e-3.png)

**acflow_beta2_errorbar1e-3.png**

The 20 lattice and 24 line spectra with exact answers at beta = 2, with independent noise of 1e-3 at every time, through the report and through the solvers MaxEnt and StochSK of ACFlow.

The cumulative-weight error of each test, one group of bars per spectrum, on a logarithmic axis: lower is closer. Left: lattice spectra. Right: line spectra. The geometric mean of each method is in the legend. A missing bar is a test the solver did not finish.

![acflow_beta2_errorbar1e-3.png](1_known_answers/acflow_beta2_errorbar1e-3.png)

## 2_real_data

Real DQMC data.

**hubbard_dimer_dqmc.png**

Real DQMC bins of the half-filled Hubbard dimer (U = 4, beta = 8, 400 bins), whose spectrum is known exactly: four lines.

Left: measured minus exact G(tau) in units of the error bar. Middle: the reconstructions on the exact lines. Right: cumulative weight, where the area between a curve and the black steps is the error. The curve labelled VAE latent MAP is the earlier latent-variable model, kept for comparison.

![hubbard_dimer_dqmc.png](2_real_data/hubbard_dimer_dqmc.png)

**hubbard_dimer_dqmc_stated_discrete.png**

The same dimer bins with the spectrum stated to be discrete (`poleflow continue --discrete`): the four lines are fitted as zero-width lines.

As above; the posterior's lines are the blue bars, on the scale of the exact lines.

![hubbard_dimer_dqmc_stated_discrete.png](2_real_data/hubbard_dimer_dqmc_stated_discrete.png)

**hubbard_ring4_dqmc.png**

Real DQMC bins of the half-filled four-site Hubbard ring (U = 4, beta = 8, 400 bins), whose spectrum is known exactly: a dense set of lines, the kind of spectrum this model finds hardest.

As for the dimer.

![hubbard_ring4_dqmc.png](2_real_data/hubbard_ring4_dqmc.png)

**hubbard_ring4_dqmc_discrete_statement.png**

The four-site ring again, window by window: the exact weight against the intervals the report states without and with the statement that the spectrum is discrete.

Black ticks: exact weight. Blue: stated 90% interval as the report gives it. Green: with `--discrete`. Grey: the range the data alone allow.

![hubbard_ring4_dqmc_discrete_statement.png](2_real_data/hubbard_ring4_dqmc_discrete_statement.png)

**hubbard_dimer_beta2_dqmc.png**

Real DQMC bins of the same dimer at a high temperature (U = 4, beta = 2, 400 bins).

As for the dimer at beta = 8.

![hubbard_dimer_beta2_dqmc.png](2_real_data/hubbard_dimer_beta2_dqmc.png)

**hubbard_dimer_beta2_dqmc_stated_discrete.png**

The dimer at beta = 2 with the spectrum stated to be discrete.

As for the dimer at beta = 8.

![hubbard_dimer_beta2_dqmc_stated_discrete.png](2_real_data/hubbard_dimer_beta2_dqmc_stated_discrete.png)

**holstein_dqmc.png**

Real DQMC bins of a Holstein model (beta = 8, 400 bins). No exact answer exists; the dashed curve is another continuation of the same data, not the truth.

Left: the mean of the samples and their band. Middle: how well each accepted sample fits the bins (1 = as well as the noise allows). Right: weight per frequency window: the posterior's 50% and 90% intervals inside the range the data alone allow (grey).

![holstein_dqmc.png](2_real_data/holstein_dqmc.png)

**holstein_dataset.png**

The Holstein DQMC dataset at half filling: 384 runs (6 couplings, 4 phonon frequencies, beta = 5 to 20, 400 bins each), each with a SmoQyDEAC spectrum. No exact answer exists: this is agreement between three continuations of the same bins, not error.

Top left: how well each spectrum fits the bins. Top middle and right: share of windows where the weight of SmoQyDEAC and of MaxEnt lies inside the range the data alone allow, and inside the report's 90% interval, by beta. Bottom left: distance between the three spectra by coupling. Bottom right: the mean width of the two statements. From beta = 13 the system orders, the bins are far from Gaussian and the report warns.

![holstein_dataset.png](2_real_data/holstein_dataset.png)

**holstein_dataset_spectra.png**

Spectra of the Holstein dataset: the mean of the report's samples and their band, SmoQyDEAC and MaxEnt on the same bins.

One panel per run. The title gives how well each fits the bins.

![holstein_dataset_spectra.png](2_real_data/holstein_dataset_spectra.png)

**dqmc_few_bins.png**

The three DQMC runs with known answers, continued from subsets of 25 to 200 of their 400 bins. In the windows the data resolve the 90% intervals hold the exact weight 0.85 to 0.98 of the time on the dimer at beta = 8, and on the ring 0.84 and 0.87 at 100 and 200 bins and 0.71 and 0.67 at 25 and 50; with sharp edges they are short at beta = 8 (0.57 to 0.76). At beta = 8 rare bins carry the mean, an error bar taken from few of them is too small, and the report warns on every subset.

One row per run. First panel: share of sharp windows whose exact weight lies inside the stated 90% (filled) and 50% (open) intervals, at the defaults (blue) and with the spectrum stated to be discrete (green); dashes are nominal. Second: the error. Third: the mean width of the 90% interval. Fourth: the first panel for the windows whose edges are as soft as the resolution.

![dqmc_few_bins.png](2_real_data/dqmc_few_bins.png)

**dqmc_check_of_the_bins.png**

The check of the bins the report makes, on the three DQMC runs with known answers and on the Holstein cell: the share of time slices whose bins are heavy-tailed. The two runs at beta = 8 are far above the line from which the report warns; the other two are below it.

Left: the check on subsets of consecutive bins, one point per subset, the line through the medians. Right: how often the stated 90% intervals with sharp edges held the exact weight from the same subsets.

![dqmc_check_of_the_bins.png](2_real_data/dqmc_check_of_the_bins.png)

**dqmc_gaussian_bins_control.png**

The control for the dimer at beta = 8: bins drawn from a Gaussian with the covariance of the DQMC bins around the exact G, continued the same way. With Gaussian bins the intervals hold, so what is left on the DQMC bins comes from the bins and not from the report.

Share of the windows the data resolve whose exact weight lies inside the stated 90% and 50% intervals, from six sets of 100 and of 200 bins, and the largest miss of a 90% interval.

![dqmc_gaussian_bins_control.png](2_real_data/dqmc_gaussian_bins_control.png)

**report_figure_hubbard_dimer.png**

The figure `poleflow continue` writes, for the DQMC dimer at beta = 8 (the example of the README).

Top left: the mean of the samples, each smoothed over a quarter of what the data resolve, with the 90% band; the bars under the axis are the width the data resolve at that frequency. Top right: how well each sample fits the bins. Bottom: the two tables of the report, the weight per window with its 50% and 90% intervals inside the range the data alone allow (grey); left with edges as soft as the resolution, right with sharp edges.

![report_figure_hubbard_dimer.png](2_real_data/report_figure_hubbard_dimer.png)

## 3_error_bars

Whether the stated intervals contain the truth as often as they say.

**windows_the_data_resolve.png**

The first table of the report, on 1096 spectra with exact weights: windows whose edges are as soft as the resolution of the data, next to the windows with sharp edges.

Left and middle: share of windows whose exact weight lies inside the posterior 50% and 90% intervals; dashes are nominal. On bands of lines the sharp windows are short and the soft ones are not. Right: the mean width of the range the data alone allow and of the posterior 90% interval, with the number of windows whose exact weight is inside the first.

![windows_the_data_resolve.png](3_error_bars/windows_the_data_resolve.png)

**prior_draws.png** (made before the report fitted the samples a second time)

How often the stated 50% and 90% intervals on window weights contain the truth, on held-out draws of the training prior.

Middle and right: green is what the report states, by error bar and by beta; the dashed lines are the nominal 0.5 and 0.9. Orange is the raw sample quantiles before the correction.

![prior_draws.png](3_error_bars/prior_draws.png)

**narrow_lines.png** (made before the report fitted the samples a second time)

Exact line spectra: what the narrow-line handling of the report does to the error and to the intervals.

Left: error per setting, as trained, with the narrow-line fit, and MaxEnt. Right: share of windows whose exact weight lies inside the stated interval (filled) for flagged line spectra, unflagged line spectra and lattice spectra; dashes are nominal.

![narrow_lines.png](3_error_bars/narrow_lines.png)

**zero_width_lines.png**

Exact line spectra at all twelve settings: the report before zero-width lines, at its defaults (lines fitted when peaks of the model's minimum width do not reach the data, which happens at relative error bars near 1e-5), and with the spectrum stated to be discrete (lines fitted whenever narrow lines are flagged). Grey: lines fitted whenever they fit, the rule that was not shipped.

Top left: error over MaxEnt's on the same data (below 1 = better). Top right: one point per flagged line spectrum, with the statement against before. Bottom left: share of windows whose exact weight lies inside the stated intervals; dashes are nominal. Bottom right: all settings pooled.

![zero_width_lines.png](3_error_bars/zero_width_lines.png)

**discrete_statement.png** (made before the report fitted the samples a second time)

Exact line spectra again: what stating that the spectrum is discrete (`poleflow continue --discrete`) does to the intervals. Many close lines look like a continuous band in the data, so the report cannot flag them itself; the statement is how the user tells it.

Left: share of windows whose exact weight lies inside the stated intervals, without the statement (blue) and with it (green); dashes are nominal. Right: the width of the stated 90% interval as a share of the range the data alone allow. The last group is the cost of making the statement about a continuous spectrum. Made before zero-width lines were fitted: the line spectra the report does not flag, which this figure is about, are reported the same way now; the flagged ones are in zero_width_lines.png.

![discrete_statement.png](3_error_bars/discrete_statement.png)

**bands_of_many_lines.png**

Where the intervals fail: bands of N lines at random positions under a semicircle, N from 4 to 512. For the data such a band is a continuous one with more structure than the model was trained on. The report flags only the smallest N, and from 16 to 256 lines at beta = 8 its intervals are too narrow with no warning.

One row per setting. First two panels: share of windows whose exact weight lies inside the stated 50% and 90% intervals, at the defaults (blue) and with the spectrum stated to be discrete (green); dashes are nominal. Third: share of spectra the report flags. Fourth: the error.

![bands_of_many_lines.png](3_error_bars/bands_of_many_lines.png)

**bands_of_many_lines_smoothed_windows.png** (made before the report fitted the samples a second time)

The same bands at beta = 8, error bar 1e-3, with the samples scored on windows whose edges are smoothed over a width of up to pi/beta: is the failure the sharp edge of the windows? Only in part.

Share of windows whose exact weight lies inside the 50% and 90% intervals of the samples, one curve per edge width. The last point is the exact lattice spectra, where the intervals hold at every width.

![bands_of_many_lines_smoothed_windows.png](3_error_bars/bands_of_many_lines_smoothed_windows.png)

## 4_checks

Checks behind the numbers. The seeds of the earlier recipe and the line-spectrum headroom were made on the `F3_60k` trainings (the same recipe without exact line spectra as targets) and are not redrawn per model.

**edges_of_trained_range.png** (made before the report fitted the samples a second time)

Known answers at the edges of the range the model was trained on: beta = 1 and 20, relative error bars of 1e-5, dtau = 0.02 and 0.5 (20 exact lattice and 24 exact line spectra per setting).

Left: this model's error over MaxEnt's on the same data (below 1 = this model is better). Middle and right: share of windows whose exact weight lies inside the stated intervals; dashes are nominal. Made before zero-width lines were fitted: the line spectra at relative error bars of 1e-5 are better now (3_error_bars/zero_width_lines.png); everything else is unchanged.

![edges_of_trained_range.png](4_checks/edges_of_trained_range.png)

**intervals_cut_to_the_possible_range.png** (made before the report fitted the samples a second time)

The stated intervals cut to the possible range (not below zero, not outside the range the data alone allow), recounted on the stored results of the judges.

Grey: as the judges stored them. Blue: with the cut. Left and middle: share of windows whose exact weight lies inside the 50% and 90% intervals. Right: the mean width of the 90% interval. The figures above were made before the cut.

![intervals_cut_to_the_possible_range.png](4_checks/intervals_cut_to_the_possible_range.png)

**lattice_exact_weights_recount.png** (made before the report fitted the samples a second time)

The exact weights of the lattice spectra, recounted. The judges had cut the frequency axis at 30 and left out the weight beyond it, so the figures above that were made before understate how often the intervals of lattice spectra hold.

Grey: with the exact weights as the judges had them. Blue: with the weight beyond the grid counted. Share of sharp windows whose exact weight lies inside the stated 50% and 90% intervals, by setting.

![lattice_exact_weights_recount.png](4_checks/lattice_exact_weights_recount.png)

**negative_weight_restraint.png**

Negative spectral weight in the fitted samples, and a restraint on it in the fit, at beta = 8 and error bars of 1e-3. The restraint is not adopted.

Grey: the fit as it is. Blue and orange: with the restraint at a tolerance of 0.1% and 0.3% of the norm. Top: negative weight of the samples and the share of samples that fit. Bottom: share of windows whose exact weight lies inside the intervals, and the error of the window weights.

![negative_weight_restraint.png](4_checks/negative_weight_restraint.png)

**negative_weight_restraint_small_error_bars.png**

The same at error bars of 1e-4, and on bands of 64 lines.

As above. On sharp lines the restraint costs coverage and fewer samples fit.

![negative_weight_restraint_small_error_bars.png](4_checks/negative_weight_restraint_small_error_bars.png)

**lines_whenever_they_fit_on_prior_draws.png** (made before the report fitted the samples a second time)

Why zero-width lines are not fitted whenever they fit: held-out draws of the training prior that the report flags, by what they really are. Where the narrow features are lines the error falls; where they are peaks of the minimum width or band edges it rises, and the data cannot tell the two apart.

Left: share of windows whose exact weight lies inside the stated intervals, before and with lines fitted whenever they fit. Right: error of the mean window weights, with lines over before.

![lines_whenever_they_fit_on_prior_draws.png](4_checks/lines_whenever_they_fit_on_prior_draws.png)

**training_seeds.png**

Three independent trainings of this model's recipe, through the report, on the same known answers.

Left: error per setting for each seed. Middle: the same spectrum under two trainings, one point each. Right: the stated intervals. Agreement shows the results belong to the recipe, not to one run.

![training_seeds.png](4_checks/training_seeds.png)

**training_seeds_earlier_recipe.png**

Three independent trainings of the earlier recipe (`F3_60k`).

Agreement between seeds shows how much of any difference is the luck of one training run.

![training_seeds_earlier_recipe.png](4_checks/training_seeds_earlier_recipe.png)

**families_left_out.png**

A model trained without eight of the exactly solvable families, judged on them.

Left: its error over the full model's, one point per spectrum; red families were never seen. Right: both against MaxEnt.

![families_left_out.png](4_checks/families_left_out.png)

**line_spectra_headroom.png**

Exact line spectra: the best the pole model can represent (fitted to noise-free data) against what the model and MaxEnt recover from noisy data.

The gap between the dark points and the squares is what better training on line spectra could gain at most.

![line_spectra_headroom.png](4_checks/line_spectra_headroom.png)

**line_spectra_as_training_targets.png**

The model trained with exact line spectra as targets (`F3L_60k_s1`) against the one trained on broadened lines only (`F3_60k_s1`), on the same known answers.

Left and middle: the error barely moves. Right: the stated intervals on line spectra, which improve because the retrained model's report flags narrow lines on twice as many of them.

![line_spectra_as_training_targets.png](4_checks/line_spectra_as_training_targets.png)

## Not redrawn for this model or run

- 3_error_bars/prior_draws.png was made before the report fitted the samples a second time
- 3_error_bars/narrow_lines.png was made before the report fitted the samples a second time
- 3_error_bars/discrete_statement.png was made before the report fitted the samples a second time
- 3_error_bars/bands_of_many_lines_smoothed_windows.png was made before the report fitted the samples a second time
- 4_checks/edges_of_trained_range.png was made before the report fitted the samples a second time
- 4_checks/intervals_cut_to_the_possible_range.png was made before the report fitted the samples a second time
- 4_checks/lattice_exact_weights_recount.png was made before the report fitted the samples a second time
- 4_checks/lines_whenever_they_fit_on_prior_draws.png was made before the report fitted the samples a second time
