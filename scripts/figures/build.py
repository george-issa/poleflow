"""Collect the figures of one model into figures/, in reading order, with an index.

    python scripts/figures/build.py MODEL [DEST=figures] [RUN]

MODEL is a checkpoint name under out/step3/ (for example F3_60k_s1).  RUN names
a later run of the judges for the same checkpoint, whose folders end in
MODEL_RUN: a figure is taken from there when it exists, and is marked in the
index when it does not.  The
known-answer galleries are drawn from the curves stored by
`scripts/figures/known_answers.py run out/figures/MODEL ...`; every other
figure is copied from where its judge wrote it.  A figure whose source is
missing, or was made with another model, is listed as such in the index
instead of being copied silently.

DEST/README.md is rewritten on every build: one section per folder, every
figure shown with what it is and how to read it.
"""
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "scripts/figures")

import known_answers as K

SETTINGS = ((8, 0.001), (8, 0.0001), (8, 0.01), (2, 0.001), (16, 0.001))

# (folder, file name, candidate sources in order, what it shows, how to read it)
COPIES = (
    ("1_known_answers", "basic_spectra.png", ("out/step3/basic_spectra_{m}/basic_spectra.png",),
     "The basic spectra: one to three Lorentzians, one to three Gaussians, and pole sets with complex "
     "residues, drawn at random (10 each per setting), through the report and through MaxEnt.",
     "One row per setting. Left: the cumulative-weight error over MaxEnt's, one point per spectrum, with the "
     "mean and its 95% interval; this measure is dominated by tails. Middle: the mean error of the weight in "
     "a frequency window, this model and MaxEnt. Right: share of windows whose exact weight lies inside the "
     "stated 50% and 90% intervals; dashes are nominal."),
    ("1_known_answers", "basic_spectra_examples.png",
     ("out/step3/basic_spectra_{m}/basic_gallery_b8_n0.001.png",),
     "Two examples of each basic spectrum at beta = 8, relative error bar 1e-3.",
     "Blue: mean of the samples and 90% band. Grey: MaxEnt. Dashed: exact. A red title marks a spectrum where "
     "MaxEnt has the lower cumulative-weight error."),
    ("1_known_answers", "act100.png", ("out/actest/{m}_n1e-3/actest.png",),
     "ACT100, the fixed test set of ACTest: its 40 fermionic spectra that are positive and normalised, at "
     "beta = 20 with 201 time points, through the report and through MaxEnt.",
     "One point per test; below the line this model is closer. Left: the cumulative-weight error. Right: the "
     "mean error of the weight in the windows of the report's first table. Top: error bars of 1e-3. Bottom: "
     "1e-4."),
    ("1_known_answers", "acflow_beta8_errorbar1e-3.png", ("F3L_60k_s1=out/acflow/exact_b8_n1e-3_score.png",),
     "The 20 lattice and 24 line spectra with exact answers at beta = 8, with independent noise of 1e-3 at "
     "every time, through the report and through the solvers MaxEnt and StochSK of ACFlow.",
     "The cumulative-weight error of each test, one group of bars per spectrum, on a logarithmic axis: lower "
     "is closer. Left: lattice spectra. Right: line spectra. The geometric mean of each method is in the "
     "legend. A missing bar is a test the solver did not finish."),
    ("1_known_answers", "acflow_beta8_errorbar1e-4.png", ("F3L_60k_s1=out/acflow/exact_b8_n1e-4_score.png",),
     "The 20 lattice and 24 line spectra with exact answers at beta = 8, with independent noise of 1e-4 at "
     "every time, through the report and through the solvers MaxEnt and StochSK of ACFlow.",
     "The cumulative-weight error of each test, one group of bars per spectrum, on a logarithmic axis: lower "
     "is closer. Left: lattice spectra. Right: line spectra. The geometric mean of each method is in the "
     "legend. A missing bar is a test the solver did not finish."),
    ("1_known_answers", "acflow_beta16_errorbar1e-3.png", ("F3L_60k_s1=out/acflow/exact_b16_n1e-3_score.png",),
     "The 20 lattice and 24 line spectra with exact answers at beta = 16, with independent noise of 1e-3 at "
     "every time, through the report and through the solvers MaxEnt and StochSK of ACFlow.",
     "The cumulative-weight error of each test, one group of bars per spectrum, on a logarithmic axis: lower "
     "is closer. Left: lattice spectra. Right: line spectra. The geometric mean of each method is in the "
     "legend. A missing bar is a test the solver did not finish."),
    ("1_known_answers", "acflow_beta2_errorbar1e-3.png", ("F3L_60k_s1=out/acflow/exact_b2_n1e-3_score.png",),
     "The 20 lattice and 24 line spectra with exact answers at beta = 2, with independent noise of 1e-3 at "
     "every time, through the report and through the solvers MaxEnt and StochSK of ACFlow.",
     "The cumulative-weight error of each test, one group of bars per spectrum, on a logarithmic axis: lower "
     "is closer. Left: lattice spectra. Right: line spectra. The geometric mean of each method is in the "
     "legend. A missing bar is a test the solver did not finish."),
    ("2_real_data", "hubbard_dimer_dqmc.png",
     ("out/dqmc/{m}/dimer_judge.png", "F3_60k_s1=out/dqmc/F3_60k_s1_floor_auto/dimer_judge.png"),
     "Real DQMC bins of the half-filled Hubbard dimer (U = 4, beta = 8, 400 bins), whose spectrum is known "
     "exactly: four lines.",
     "Left: measured minus exact G(tau) in units of the error bar. Middle: the reconstructions on the exact "
     "lines. Right: cumulative weight, where the area between a curve and the black steps is the error. "
     "The curve labelled VAE latent MAP is the earlier latent-variable model, kept for comparison."),
    ("2_real_data", "hubbard_dimer_dqmc_stated_discrete.png",
     ("out/dqmc/{m}_discrete/dimer_judge.png",),
     "The same dimer bins with the spectrum stated to be discrete (`poleflow continue --discrete`): the four "
     "lines are fitted as zero-width lines.",
     "As above; the posterior's lines are the blue bars, on the scale of the exact lines."),
    ("2_real_data", "hubbard_ring4_dqmc.png",
     ("out/dqmc/{m}/ring4_judge.png",),
     "Real DQMC bins of the half-filled four-site Hubbard ring (U = 4, beta = 8, 400 bins), whose spectrum is "
     "known exactly: a dense set of lines, the kind of spectrum this model finds hardest.",
     "As for the dimer."),
    ("2_real_data", "hubbard_ring4_dqmc_discrete_statement.png",
     ("out/dqmc/{m}_discrete/ring4_judge_windows.png",),
     "The four-site ring again, window by window: the exact weight against the intervals the report states "
     "without and with the statement that the spectrum is discrete.",
     "Black ticks: exact weight. Blue: stated 90% interval as the report gives it. Green: with `--discrete`. "
     "Grey: the range the data alone allow."),
    ("2_real_data", "hubbard_dimer_beta2_dqmc.png",
     ("out/dqmc/{m}_b2/dimer_judge.png",),
     "Real DQMC bins of the same dimer at a high temperature (U = 4, beta = 2, 400 bins).",
     "As for the dimer at beta = 8."),
    ("2_real_data", "hubbard_dimer_beta2_dqmc_stated_discrete.png",
     ("out/dqmc/{m}_b2_discrete/dimer_judge.png",),
     "The dimer at beta = 2 with the spectrum stated to be discrete.",
     "As for the dimer at beta = 8."),
    ("2_real_data", "holstein_dqmc.png",
     ("out/step3/holstein_{m}/holstein_report.png",),
     "Real DQMC bins of a Holstein model (beta = 8, 400 bins). No exact answer exists; the dashed curve is "
     "another continuation of the same data, not the truth.",
     "Left: the mean of the samples and their band. Middle: how well each accepted sample fits the bins (1 = as well as "
     "the noise allows). Right: weight per frequency window: the posterior's 50% and 90% intervals inside the "
     "range the data alone allow (grey)."),
    ("2_real_data", "holstein_dataset.png", ("out/dqmc/holstein_dataset_{m}/holstein_dataset.png",),
     "The Holstein DQMC dataset at half filling: 384 runs (6 couplings, 4 phonon frequencies, beta = 5 to "
     "20, 400 bins each), each with a SmoQyDEAC spectrum. No exact answer exists: this is agreement between "
     "three continuations of the same bins, not error.",
     "Top left: how well each spectrum fits the bins. Top middle and right: share of windows where the "
     "weight of SmoQyDEAC and of MaxEnt lies inside the range the data alone allow, and inside the report's "
     "90% interval, by beta. Bottom left: distance between the three spectra by coupling. Bottom right: the "
     "mean width of the two statements. From beta = 13 the system orders, the bins are far from Gaussian "
     "and the report warns."),
    ("2_real_data", "holstein_dataset_spectra.png",
     ("out/dqmc/holstein_dataset_{m}/holstein_dataset_spectra.png",),
     "Spectra of the Holstein dataset: the mean of the report's samples and their band, SmoQyDEAC and MaxEnt on the "
     "same bins.",
     "One panel per run. The title gives how well each fits the bins."),
    ("3_error_bars", "windows_the_data_resolve.png", ("out/step3/resolved_{m}/judge/resolved.png",),
     "The first table of the report, on 1096 spectra with exact weights: windows whose edges are as soft as "
     "the resolution of the data, next to the windows with sharp edges.",
     "Left and middle: share of windows whose exact weight lies inside the posterior 50% and 90% intervals; "
     "dashes are nominal. On bands of lines the sharp windows are short and the soft ones are not. Right: "
     "the mean width of the range the data alone allow and of the posterior 90% interval, with the number "
     "of windows whose exact weight is inside the first."),
    ("3_error_bars", "prior_draws.png",
     ("out/step3/cal_{m}_big/band_calibration.png",),
     "How often the stated 50% and 90% intervals on window weights contain the truth, on held-out draws of the "
     "training prior.",
     "Middle and right: green is what the report states, by error bar and by beta; the dashed lines are the "
     "nominal 0.5 and 0.9. Orange is the raw sample quantiles before the correction."),
    ("3_error_bars", "narrow_lines.png",
     ("out/step3/floor_option_{m}_table/floor_option.png", "out/step3/floor_option_{m}/floor_option.png",
      "F3_60k_s1=out/step3/floor_option/floor_option.png"),
     "Exact line spectra: what the narrow-line handling of the report does to the error and to the intervals.",
     "Left: error per setting, as trained, with the narrow-line fit, and MaxEnt. Right: share of windows whose "
     "exact weight lies inside the stated interval (filled) for flagged line spectra, unflagged line spectra "
     "and lattice spectra; dashes are nominal."),
    ("3_error_bars", "zero_width_lines.png", ("out/step3/line_fit_{m}/line_fit.png",),
     "Exact line spectra at all twelve settings: the report before zero-width lines, at its defaults (lines "
     "fitted when peaks of the model's minimum width do not reach the data, which happens at relative error "
     "bars near 1e-5), and with the spectrum stated to be discrete (lines fitted whenever narrow lines are "
     "flagged). Grey: lines fitted whenever they fit, the rule that was not shipped.",
     "Top left: error over MaxEnt's on the same data (below 1 = better). Top right: one point per flagged "
     "line spectrum, with the statement against before. Bottom left: share of windows whose exact weight "
     "lies inside the stated intervals; dashes are nominal. Bottom right: all settings pooled."),
    ("3_error_bars", "discrete_statement.png", ("out/step3/discrete_option_{m}/discrete_option.png",),
     "Exact line spectra again: what stating that the spectrum is discrete (`poleflow continue --discrete`) "
     "does to the intervals. Many close lines look like a continuous band in the data, so the report cannot "
     "flag them itself; the statement is how the user tells it.",
     "Left: share of windows whose exact weight lies inside the stated intervals, without the statement (blue) "
     "and with it (green); dashes are nominal. Right: the width of the stated 90% interval as a share of the "
     "range the data alone allow. The last group is the cost of making the statement about a continuous "
     "spectrum. Made before zero-width lines were fitted: the line spectra the report does not flag, which "
     "this figure is about, are reported the same way now; the flagged ones are in zero_width_lines.png."),
    ("2_real_data", "dqmc_few_bins.png", ("out/dqmc/bin_count_{m}/bin_count.png",),
     "The three DQMC runs with known answers, continued from subsets of 25 to 200 of their 400 bins. In "
     "the windows the data resolve the 90% intervals hold the exact weight 0.85 to 0.98 of the time on the "
     "dimer at beta = 8, and on the ring 0.84 and 0.87 at 100 and 200 bins and 0.71 and 0.67 at 25 and 50; "
     "with sharp edges they are short at beta = 8 (0.57 to 0.76). At beta = 8 rare bins carry the "
     "mean, an error bar taken from few of them is too small, and the report warns on every subset.",
     "One row per run. First panel: share of sharp windows whose exact weight lies inside the stated 90% "
     "(filled) and 50% (open) intervals, at the defaults (blue) and with the spectrum stated to be discrete "
     "(green); dashes are nominal. Second: the error. Third: the mean width of the 90% interval. Fourth: "
     "the first panel for the windows whose edges are as soft as the resolution."),
    ("2_real_data", "dqmc_check_of_the_bins.png", ("out/dqmc/bin_statistics_{m}/bin_statistics.png",),
     "The check of the bins the report makes, on the three DQMC runs with known answers and on the Holstein "
     "cell: the share of time slices whose bins are heavy-tailed. The two runs at beta = 8 are far above the "
     "line from which the report warns; the other two are below it.",
     "Left: the check on subsets of consecutive bins, one point per subset, the line through the medians. "
     "Right: how often the stated 90% intervals with sharp edges held the exact weight from the same "
     "subsets."),
    ("2_real_data", "dqmc_gaussian_bins_control.png",
     ("out/dqmc/gaussian_bins_{m}/final/gaussian_bins_dimer_b8.png",),
     "The control for the dimer at beta = 8: bins drawn from a Gaussian with the covariance of the DQMC "
     "bins around the exact G, continued the same way. With Gaussian bins the intervals hold, so what is "
     "left on the DQMC bins comes from the bins and not from the report.",
     "Share of the windows the data resolve whose exact weight lies inside the stated 90% and 50% "
     "intervals, from six sets of 100 and of 200 bins, and the largest miss of a 90% interval."),
    ("2_real_data", "report_figure_hubbard_dimer.png", ("F3L_60k_s1=out/readme_example/report.png",),
     "The figure `poleflow continue` writes, for the DQMC dimer at beta = 8 (the example of the README).",
     "Top left: the mean of the samples, each smoothed over a quarter of what the data resolve, with the "
     "90% band; the bars under the axis are the width the data resolve at that frequency. Top right: how "
     "well each sample fits the bins. Bottom: the two tables of the report, the weight per window with its "
     "50% and 90% intervals inside the range the data alone allow (grey); left with edges as soft as the "
     "resolution, right with sharp edges."),
    ("3_error_bars", "bands_of_many_lines.png", ("out/step3/line_density_{m}/line_density.png",),
     "Where the intervals fail: bands of N lines at random positions under a semicircle, N from 4 to 512. "
     "For the data such a band is a continuous one with more structure than the model was trained on. The "
     "report flags only the smallest N, and from 16 to 256 lines at beta = 8 its intervals are too narrow "
     "with no warning.",
     "One row per setting. First two panels: share of windows whose exact weight lies inside the stated 50% "
     "and 90% intervals, at the defaults (blue) and with the spectrum stated to be discrete (green); dashes "
     "are nominal. Third: share of spectra the report flags. Fourth: the error."),
    ("3_error_bars", "bands_of_many_lines_smoothed_windows.png",
     ("out/step3/line_density_soft_{m}/soft_windows.png",),
     "The same bands at beta = 8, error bar 1e-3, with the samples scored on windows whose edges are smoothed "
     "over a width of up to pi/beta: is the failure the sharp edge of the windows? Only in part.",
     "Share of windows whose exact weight lies inside the 50% and 90% intervals of the samples, one curve per "
     "edge width. The last point is the exact lattice spectra, where the intervals hold at every width."),
    ("4_checks", "edges_of_trained_range.png", ("out/step3/edges_{m}/edges.png",),
     "Known answers at the edges of the range the model was trained on: beta = 1 and 20, relative error bars "
     "of 1e-5, dtau = 0.02 and 0.5 (20 exact lattice and 24 exact line spectra per setting).",
     "Left: this model's error over MaxEnt's on the same data (below 1 = this model is better). Middle and "
     "right: share of windows whose exact weight lies inside the stated intervals; dashes are nominal. Made "
     "before zero-width lines were fitted: the line spectra at relative error bars of 1e-5 are better now "
     "(3_error_bars/zero_width_lines.png); everything else is unchanged."),
    ("4_checks", "intervals_cut_to_the_possible_range.png", ("out/step3/interval_cut_{m}/interval_cut.png",),
     "The stated intervals cut to the possible range (not below zero, not outside the range the data alone "
     "allow), recounted on the stored results of the judges.",
     "Grey: as the judges stored them. Blue: with the cut. Left and middle: share of windows whose exact "
     "weight lies inside the 50% and 90% intervals. Right: the mean width of the 90% interval. The figures "
     "above were made before the cut."),
    ("4_checks", "lattice_exact_weights_recount.png", ("out/step3/truth_recount_{m}/truth_recount.png",),
     "The exact weights of the lattice spectra, recounted. The judges had cut the frequency axis at 30 and "
     "left out the weight beyond it, so the figures above that were made before understate how often the "
     "intervals of lattice spectra hold.",
     "Grey: with the exact weights as the judges had them. Blue: with the weight beyond the grid counted. "
     "Share of sharp windows whose exact weight lies inside the stated 50% and 90% intervals, by setting."),
    ("4_checks", "negative_weight_restraint.png",
     ("F3L_60k_s1=out/step3/positivity_arm/positivity_arm.png",),
     "Negative spectral weight in the fitted samples, and a restraint on it in the fit, at beta = 8 and "
     "error bars of 1e-3. The restraint is not adopted.",
     "Grey: the fit as it is. Blue and orange: with the restraint at a tolerance of 0.1% and 0.3% of the "
     "norm. Top: negative weight of the samples and the share of samples that fit. Bottom: share of windows "
     "whose exact weight lies inside the intervals, and the error of the window weights."),
    ("4_checks", "negative_weight_restraint_small_error_bars.png",
     ("F3L_60k_s1=out/step3/positivity_arm/batch2/positivity_arm.png",),
     "The same at error bars of 1e-4, and on bands of 64 lines.",
     "As above. On sharp lines the restraint costs coverage and fewer samples fit."),
    ("4_checks", "lines_whenever_they_fit_on_prior_draws.png", ("out/step3/line_fit_always_{m}/prior_draws.png",),
     "Why zero-width lines are not fitted whenever they fit: held-out draws of the training prior that the "
     "report flags, by what they really are. Where the narrow features are lines the error falls; where "
     "they are peaks of the minimum width or band edges it rises, and the data cannot tell the two apart.",
     "Left: share of windows whose exact weight lies inside the stated intervals, before and with lines "
     "fitted whenever they fit. Right: error of the mean window weights, with lines over before."),
    ("4_checks", "training_seeds.png", ("F3L_60k_s1=out/step3/seeds_lines_report3.png",
                                        "F3L_60k_s1=out/step3/seeds_lines_report.png"),
     "Three independent trainings of this model's recipe, through the report, on the same known answers.",
     "Left: error per setting for each seed. Middle: the same spectrum under two trainings, one point each. "
     "Right: the stated intervals. Agreement shows the results belong to the recipe, not to one run."),
    ("4_checks", "training_seeds_earlier_recipe.png", ("out/step3/seeds.png",),
     "Three independent trainings of the earlier recipe (`F3_60k`).",
     "Agreement between seeds shows how much of any difference is the luck of one training run."),
    ("4_checks", "families_left_out.png", ("F3L_60k_s1=out/step3/leave_out_F3L.png", "out/step3/leave_out.png"),
     "A model trained without eight of the exactly solvable families, judged on them.",
     "Left: its error over the full model's, one point per spectrum; red families were never seen. Right: both "
     "against MaxEnt."),
    ("4_checks", "line_spectra_headroom.png", ("out/step3/line_labels/line_labels.png",),
     "Exact line spectra: the best the pole model can represent (fitted to noise-free data) against what the "
     "model and MaxEnt recover from noisy data.",
     "The gap between the dark points and the squares is what better training on line spectra could gain at "
     "most."),
    ("4_checks", "line_spectra_as_training_targets.png", ("out/step3/lines_retrain.png",),
     "The model trained with exact line spectra as targets (`F3L_60k_s1`) against the one trained on broadened "
     "lines only (`F3_60k_s1`), on the same known answers.",
     "Left and middle: the error barely moves. Right: the stated intervals on line spectra, which improve "
     "because the retrained model's report flags narrow lines on twice as many of them."),
)
# what a figure that was not made again in a later run of the judges is marked with
BEFORE = {"firm": "made before the report fitted the samples a second time"}
SHARED = {"training_seeds_earlier_recipe.png", "line_spectra_headroom.png",
          "line_spectra_as_training_targets.png"}   # made on the F3_60k family


def main():
    model = sys.argv[1]
    dest = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
    run = sys.argv[3] if len(sys.argv) > 3 else ""
    names = [f"{model}_{run}", model] if run else [model]
    today = time.strftime("%Y-%m-%d")
    lines = [f"# Figures: model `{model}`", "",
             f"Built {today} by `python scripts/figures/build.py {' '.join([model] + ([str(dest), run] if run else []))}`. "
             "Read in folder order: what the "
             "model reconstructs when the answer is known, what it does on real DQMC bins, whether its error "
             "bars hold, and the checks behind those.", "",
             "Error throughout is the area between the reconstructed and the exact cumulative spectral weight "
             "(W1, in units of omega; lower is better). \"Relative error bar\" is the error bar of G(tau) over "
             "its largest value.", ""]
    missing = []

    # 1. known answers, through the report a user gets
    src = next((s for s in (Path(f"out/figures/{n}") for n in names) if s.exists()), Path(f"out/figures/{model}"))
    d1 = dest / "1_known_answers"
    if d1.exists():
        shutil.rmtree(d1)
    summ = K.fig(src, d1) if src.exists() else {}
    lines += ["## 1_known_answers", "",
              "Spectra with an exact answer, given noise and continued with `continue_posterior` at its "
              "defaults (the report of `poleflow continue`, here for a G(tau) with given error bars) and with MaxEnt on the same data. Blue: the curve the report's "
              "figure draws, the mean of the samples and their 90% band. Its area is the whole spectral weight. "
              "Grey: MaxEnt. Black: exact. Panel titles give the error of each; a red title marks a "
              "spectrum where MaxEnt is the lower.", "",
              "On line spectra the band is clipped where it towers over the rest; the error is taken on the "
              "cumulative weight, which does not have this problem. \"Narrow lines flagged\" in a title means the "
              "report warned that the data favour lines narrower than the model was trained on, and states "
              "wider window intervals for them.", "",
              "| setting | lattice spectra: this model / MaxEnt | lower on | line spectra: this model / MaxEnt "
              "| lower on |", "|---|---|---|---|---|"]
    shown = []
    for beta, noise in SETTINGS:
        a = summ.get(f"lattice_beta{beta:g}_errorbar{noise:g}.png")
        b = summ.get(f"lines_beta{beta:g}_errorbar{noise:g}.png")
        if not a:
            missing.append(f"1_known_answers: beta = {beta:g}, relative error bar {noise:g} (not computed yet)")
            continue
        lines.append(f"| beta = {beta:g}, relative error bar {noise:g} | {a['model']:.3f} / {a['maxent']:.3f} | "
                     f"{a['model_lower']} of {a['n']} | {b['model']:.3f} / {b['maxent']:.3f} | "
                     f"{b['model_lower']} of {b['n']} |")
        shown.append((beta, noise))
    lines.append("")
    stated = [(b, n, summ[f"lines_stated_discrete_beta{b:g}_errorbar{n:g}.png"]) for b, n in shown
              if f"lines_stated_discrete_beta{b:g}_errorbar{n:g}.png" in summ]
    if stated:
        lines += ["The line spectra again with the spectrum stated to be discrete (`--discrete`), which these "
                  "are: features at the model's minimum width are then fitted as zero-width lines, drawn as "
                  "blue bars on the scale of the exact lines.", "",
                  "| setting | line spectra, stated discrete: this model / MaxEnt | lower on | fitted with "
                  "zero-width lines |", "|---|---|---|---|"]
        lines += [f"| beta = {b:g}, relative error bar {n:g} | {v['model']:.3f} / {v['maxent']:.3f} | "
                  f"{v['model_lower']} of {v['n']} | {v['with_lines']} of {v['n']} |" for b, n, v in stated]
        lines.append("")
    for beta, noise in shown:
        for word in ("lattice", "lines", "lines_stated_discrete"):
            name = f"{word}_beta{beta:g}_errorbar{noise:g}.png"
            if name in summ:
                lines += [f"**{name}**", "", f"![{name}](1_known_answers/{name})", ""]

    # 2-4. copied from the judges
    heads = {"2_real_data": "Real DQMC data.",
             "3_error_bars": "Whether the stated intervals contain the truth as often as they say.",
             "4_checks": "Checks behind the numbers. The seeds of the earlier recipe and "
                         "the line-spectrum headroom were made on the `F3_60k` trainings (the same recipe "
                         "without exact line spectra as targets) and are not redrawn per model."}
    done = {"1_known_answers"}                      # its section is open: these follow the galleries
    # one section per folder, whatever the order of the list
    for folder, name, cands, what, how in sorted(COPIES, key=lambda c: c[0]):
        if folder not in done:
            lines += [f"## {folder}", "", heads[folder], ""]
            done.add(folder)
            (dest / folder).mkdir(parents=True, exist_ok=True)
        # a candidate is a path with {m} for the model, or "OWNER=path" for a run whose folder
        # does not carry its model's name; the first that exists is used, this model's first
        found = []
        for c in cands:
            owner, _, path = c.rpartition("=")
            for i, n in enumerate(names if "{m}" in path else [model]):
                if Path(path.format(m=n)).exists():
                    found.append((owner or model, Path(path.format(m=n)), bool(run) and "{m}" in path and i > 0))
                    break
        found.sort(key=lambda t: t[0] != model)
        if not found:
            missing.append(f"{folder}/{name} (not made for this model yet)")
            (dest / folder / name).unlink(missing_ok=True)
            continue
        owner, got, earlier = found[0]
        other = owner != model and name not in SHARED
        earlier = earlier and not other
        mark = BEFORE.get(run, f"made before the run `{run}`")
        shutil.copyfile(got, dest / folder / name)
        lines += [f"**{name}**" + (f" (made with the earlier model `{owner}`, not yet redrawn)" if other else
                                   f" ({mark})" if earlier else ""),
                  "", what, "", how, "", f"![{name}]({folder}/{name})", ""]
        if other:
            missing.append(f"{folder}/{name} is from the run of another model ({owner})")
        if earlier:
            missing.append(f"{folder}/{name} was {mark}")
    lines += ["## Not redrawn for this model or run", ""]
    lines += [f"- {m}" for m in missing] or ["Nothing: every figure above was made with this model."]
    lines.append("")
    (dest / "README.md").write_text("\n".join(lines))
    print(f"-> {dest}/README.md; {len(missing)} missing or from another model")
    for m in missing:
        print("   ", m)


if __name__ == "__main__":
    main()
