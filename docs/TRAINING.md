# Record of what was measured

This is the lab record of the project, in the order things were done.
Everything marked *measured* comes from an experiment in this repository.
`DESIGN.md` covers what the model is.

**How to read it after version 0.2.**  The record starts with the first model,
a variational autoencoder, which is no longer in the package (see
`FLOW_VS_VAE.md`); the flow model begins at "Conditional flow-matching
posterior, first screen".  The scripts and modules of experiments that did not
enter the pipeline were removed after the tag `v0.2.0`, and the paths the
record gives for them (`scripts/step1/`, `scripts/step2/`, `scripts/step3/`,
`scripts/flow/`, `scripts/eval/`) are the paths at that tag.  The scripts that
are still here moved: the training recipe to `scripts/train/`, the judges to
`scripts/judges/`, and `scripts/eval/exact_models_judge.py` is now
`scripts/judges/exact_truths.py`.  The published model is the one the record
calls `F3L_60k_s1`.

## How the first model was trained

## 1. What the pretraining campaign established

The stage the ill-posedness is actually beaten at is pretraining (DESIGN.md
§7): on real data no loss can distinguish two spectra that fit G(τ) equally
well, so the ability to tell them apart has to be learned where the answer is
known.  The 2026 pole-first campaign tested how, in controlled A/Bs at fixed
budget (6k steps, fast preset, identical seeds and frozen judges):

- **Mixed data wins** (*measured*).  50/50 pole-labeled batches (motif prior
  with exact canonical pole labels, OT loss in pole space) and legacy A-space
  family batches (W₁/L² losses) beats either alone.  Pole-only training gives
  a ~1.9× pole-placement advantage on pole-labeled truths but loses badly on
  family coverage (W₁ 0.495 vs 0.276); family-only training cannot place
  poles.  The mixed model held most of both: legacy W₁ 0.392, pole-stream W₁
  0.279 vs the control's 0.491, and the lowest ripple of any arm on both
  streams.
- **OT ε-annealing bought nothing** (*measured*).  Fixed ε = 0.1 matched the
  annealed schedule.  Keep the simpler recipe.
- **The stack-coherence term hurt** (*measured*).  Pulling co-assigned poles
  toward their transport centroid raised ripple on every stream at weight
  1.0.  The code remains (`pole_coherence`), default 0.0; do not turn it on
  without a micro-tier sweep showing otherwise.
- **The family-coverage gap is interference, not just data budget**
  (*measured*, and this falsified the first hypothesis).  Scaling the mixed
  recipe 6k → 24k narrowed the legacy-stream gap (W₁ 0.392 → 0.329) while
  the pole-space advantage grew (pole-stream W₁ 0.279 → 0.255 vs the 24k
  control's 0.444) — but the matched-budget control stayed ahead on family
  coverage (0.231), and the mixed model underperforms even the 6k pure
  control (0.276) despite seeing ~12k family batches.  The two objectives
  interfere; more steps alone will not close it.
- **The curriculum breaks the trade-off** (*measured*, micro tier, 3
  seeds).  Sweeping p_pole at fixed β = 8: every constant ratio pays a
  family-coverage cost over pure-family training (legacy W₁ 0.572–0.581 vs
  0.545), monotone in the ratio — micro-scale confirmation of the
  interference.  A linear 0.9 → 0.1 curriculum (pole-heavy early,
  family-heavy late) *eliminates* it: legacy W₁ 0.527 ± 0.008, at or below
  the pure-family arm with a far tighter seed spread, while retaining a
  1.5× pole-placement advantage (pole-stream W₁ 0.401 ± 0.001 vs
  0.590 ± 0.055) and better legacy L².  The reading: early pole supervision
  shapes the decoder's representation; late family-heavy training refines
  A-space accuracy without erasing it.  Flags: `--p-pole 0.9
  --p-pole-final 0.1`.
- **Full-width confirmation: a strictly better trade-off point, with the
  usual constants caveat** (*measured*, fast 6k).  Versus constant 50/50
  at identical budget the curriculum improved family coverage (legacy W₁
  0.392 → 0.326), kept a 1.47× pole advantage (0.334 vs the control's
  0.491), and had the lowest ripple of all three arms on both streams.
  The micro-tier promise of *matching* pure-family coverage did not fully
  transfer — a 0.05 residual gap to the family-only control remains —
  exactly the promote-recipes-not-constants caveat in action.
- **At 24k the residual halves and the gate passes** (*measured*).
  Curriculum legacy W₁ 0.254 vs the matched control's 0.231 (gap
  0.050 → 0.024 as budget went 6k → 24k, i.e. shrinking with budget,
  unlike constant mixing) with χ²_geo within 15% of the control and a
  1.41× pole-placement advantage retained (0.315 vs 0.444).  The
  curriculum is the production recipe; the remaining ~10% relative
  coverage cost buys the pole-space accuracy that family-only training
  never acquires at any measured budget.

## 2. Where the time goes, and the tier ladder

Per-step cost is overhead-bound, not compute-bound (*measured*: data
generation is 8–36 ms/batch; a full step is ~106–165 ms with the GPU ~17%
busy on sequences of n_τ ≤ 176).  Wall time is therefore ≈ steps × a fixed
per-step cost, nearly independent of how wide the training distribution is.
Cheap experiments come from *fewer steps*, and a narrow distribution
converges in fewer steps.  Hence the ladder — each rung is one command-line
change, and results are only ever promoted upward:

| tier | flags | cost | answers |
|---|---|---|---|
| micro | `--beta-min 8 --beta-max 8 --dtau 0.125 --families …`, ~1k steps | 1–2 min | does this loss/knob help at all? (run 3 seeds) |
| identity | micro + one family, 12k steps | ~10 min | ceiling: can the model invert its own forward map? |

Identity-tier results on the Lorentzian world (*measured*, 12k steps,
β = 8): both supervision modes pass the A-space gate — probe W₁ 0.04–0.11
(A-space losses) and 0.02–0.06 (pole OT losses, `--data poles --motifs
lorentz`) against a thermal resolution of π/β ≈ 0.39, shape error ~1% —
with the pole-loss variant reaching up to 3.6× better peak placement.
Two shared residuals, both informative: (i) neither drives χ² to 1 at the
lowest noise (χ² ~10²–10³ at σ ≈ 10⁻⁴; the amortized pass leaves a
~10⁻³-level G-residual that barely affects A — the per-dataset refine
stage exists to close exactly this); (ii) the pole-supervised model still
*stacks* (9–15 effective poles on 1–2-pole truths) — OT's free
co-location means minimal labels do not induce minimal outputs;
minimality remains the consolidation stage's job.

Residual (i) is confirmed to be refine's job (*measured*): staged
whitened refit on the three probes — no consolidation — takes χ² from
30–540 to ≈ 0.87 within the first 500–1000 steps, and the refined
spectra are near-exact: W₁ 0.0008–0.016, with the pole-loss model's
single-Lorentzian case recovering the true pole to four digits.  The
amortized pass supplies the basin; refine supplies the digits.  (χ²
settling ~1σ below 1 on 65 points is the expected mild noise
absorption of an unconsolidated 16-pole fit.)

**Ladder extension** (*measured*, `--motifs ladder`, the next pole-closed
family up: 2–4-rung combs, decaying weights, up to 12 poles with
mirroring).  A(ω) accuracy transfers at every budget (consolidated W₁
0.015–0.031, χ² ≈ 0.85); exact structural recovery is harder and its
residuals decompose three ways, each measured: (i) *budget* — 12k → 24k
fixed the 3-rung count (5 → 3 poles) and brought dominant rungs to 2–3
digits; monotone, as the basin picture predicts; (ii) *information* —
at noise 3×10⁻⁵ the 3-rung case becomes essentially exact (W₁ 0.008,
weakest rung recovered), so its 10⁻⁴-noise residual was the
identifiability edge, not the model; (iii) *basin* — the 4-rung's ~0.08
position offsets and the mirrored case's 6-poles-asymmetric answer are
unchanged by better data: only a stronger amortized basin (or, for
genuinely PH-symmetric data, the mirror-constrained consolidation mode)
removes them.  Negative result, recorded: swapping the smooth-biased ρ
draw for a resolved-comb prior (ρ ~ U(2, 4.5)) at matched budget made
*everything worse* (amortized W₁ ~2× worse, counts 5/5/6) — the
resolved world is the harder curriculum, and the smooth-biased prior's
tail transfers better than a resolved bulk trained to the same cost.
The smooth-biased ρ stays.

**Step 1 of the scaling ladder: PASSED — the recipe is the width metric
alone** (*measured*, β = 8, full motif breadth, pole-loss only, factorial
A/B/C).  Arm A (metric + concentration 1.0), B (neither), C (metric
only), 60k each, judged on frozen streams, the legacy canary and the
five fixed probes through the full inference pipeline.  C dominates:
best stream (W₁ 0.197, l2 0.103, ripple 0.075), best canary (0.438),
and all five probes passed with correct structure — including the
mirrored case (so concentration was NOT load-bearing there) and the
irregular triplet with the *correct* peaks(3) hypothesis.  A passes all
probes only after inference hardening and B fails mirrored + misses the
4-rung faint rung.  Attribution: the width-relative metric carries every
win; concentration at 1.0 adds nothing at breadth and over-concentrates
multi-peak proposals (the measured triplet regression).  Production
objective going forward: `--pole-metric width`, no concentration.
Inference hardening adopted along the way: RankScanTrace exposes per-n
fits; templates start from the scan's n-matched fits.  Legacy canary
baseline banked for step 2 (MPM labels) to close: W₁ 0.438.

**The b channel probed end to end** (*measured*, step 1 extension).
`peaks_asym` (b free per peak; Σb = 0 and |b| ≤ a structural; k = 4n−2)
plus two certified b ≠ 0 probes.  Fit topology, learned the hard way:
symmetric fits *absorb* real asymmetry into shifted positions — a
separated basin that staged b-release and even an exact linear b-solve
at converged geometry both fail to escape; only joint optimisation from
asymmetric t-sign multi-starts reaches it.  Verdicts: the fano band is
recovered cleanly by peaks_asym(4) (χ² 0.90, W₁ 0.021, beating free(5)
with 6 fewer parameters; the symmetric menu sat at 2.1); the b = 0 menu
on the asymmetric triplet over-counts exactly as constraint (iv)
predicts (peaks(4) — an extra symmetric pole buying the asymmetry).
With the working asym entries the triplet becomes a measured
near-degeneracy: peaks_asym(3) (true structure, k = 10, χ² 1.054) vs
peaks(4) (k = 11, χ² 0.963) differ by ~6 total χ² — the
asymmetry-vs-extra-peak discrimination is genuinely at the evidence
edge at σ = 10⁻⁴, and the LR walk initially kept peaks(4) by 5.9 vs
the 3.84 toll.  **Resolved by the borderline fine-polish rule extended
to select_model** (*measured*): re-polishing both competitors at floor
quality (warm-started, 12k steps, lr/2) dropped peaks_asym(3) from
1.054 to 0.880 — *below* its pricier rival — and the true structure
wins with W₁ 0.0115.  The degeneracy was optimiser orbit, not physics:
6 units of total χ² was exactly the convergence slack the rank scan's
version of this rule was built for.  free(n) is now charged its
effective k = 4n−2 (sum rule and Σb = 0 each remove one dof).

**The latent landscape, measured** (*measured*, fano + asym-triplet
probes, arm C).  Amortized inference is one feedforward pass — nothing
descends at inference — and the experiment shows what that costs: the
posterior-*mean* readout sits 30–40× above the decoder manifold's best
fit for the same data (χ² 530 vs 15 on fano; 211 vs 6.6 on the
triplet).  Gradient descent of χ²(decode(z)) in latent space finds far
better manifold points: fano W₁ 0.097 → 0.029 (approaching
template-winner quality) while staying on the physics manifold — no
absorber poles, no width-inflation trades, because the decoder never
learned to emit them.  Posterior *sampling* is the weaker effect
(best-of-64 only modestly beats the mean): the encoder is mis-centred
more than multimodal-and-sharp.  Two boundaries also measured: z-descent
cannot reach the noise floor (χ² 6–15 vs target ~0.9 — decoder
resolution; pole-space refits still own the digits), and better χ² does
not guarantee better W₁ within the data-equivalent class (triplet
0.054 → 0.059).  Consequence for the pipeline: z-descent is the natural
pre-scan stage — manifold-constrained basin selection feeding the scan
and template nomination — with per-dataset finetune (stage 2, encoder-
only, anchored) as the escalation for out-of-distribution data.

**z-descent wired in, and it rewrites checkpoint A** (*measured*).
With `refine_latent` (structured whitener) feeding the scan on the
Holstein cell: the proposal improves on-manifold χ² 916 → 37, and the
rank scan HEALS — a clean monotone cliff to χ² 0.56 at n = 6 (vs the
old collapse at 4,880, non-monotone).  The winner flips from
mirrored_ladder(3) (χ² 3.5) to free(6) (0.56), and the real-data gap
shrinks **20× → 3.2×**: most of the "spectral mismatch" was proposal
failure, not vocabulary.  The physics reading sharpens rather than
reverses — free(6) matches the mirrored ladder's pole COUNT (3 mirrored
pairs = 6) but rejects the ladder's shared-width/geometric-decay
constraints at 6× in χ²; the data is asking for the menu entry we don't
have yet: **mirrored_peaks(n)** — n free mirror pairs, the gap-Δ +
sidebands vocabulary item.  On the b-probes with z-descent starts: fano
upgrades (peaks_asym(3), polished 1.134 → 0.967, W₁ 0.0123, k = 10 —
more parsimonious AND more accurate than the previous asym(4) verdict);
the asym triplet's scan count locks at the true n = 3, and the menu
surfaces a genuine equal-k tie — free(3) at 0.920 vs peaks_asym(3) at
0.934 (Δχ²·L ≈ 1, data-equivalent) where the free arrangement carries
5× worse W₁; whether structured entries deserve the tie-break at equal
complexity and equal fit is an open selection-policy question,
deliberately not auto-decided.

**The anchored rank scan** (*measured*, built from the merge-confound
finding + the χ²+L2 question): per-n refits carry the manifold anchor
term in their descent objective while the LR count test reads pure χ²
(the prior shapes optimisation, never votes on evidence); candidates
descend by drop-lightest from a pre-refit of the FULL configuration
(the cold merge is gone from the anchored path).  Same seeds, same LR
rule as the old scan: identical certified counts (5/3/6 — all true or
band-consistent), better χ² everywhere, and **2–3× better minimal-form
W₁** (fano 0.054 → 0.024, triplet 0.062 → 0.023); the Holstein reaches
χ² 0.106 — inside the calibration band — in one integrated pass,
matching the refit-then-gate answer with cleaner machinery.  The
remaining gap to the 16-pole prior-started results (fano 0.011) is
representational (5 vs 16 poles), not procedural.  Canonical per-dataset
order is now: z-descent → **anchored rank scan** (pre-refit, drop init,
w ≈ 0.5–1) → menu.

## Step 2 roadmap (locked scope: one variable — the training data)

**Goal**: grow the decoder manifold to express smooth, non-pole-closed
spectra — the measured deficiency behind every remaining gap.

**What changes**: the pole prior gains MPM-labeled smooth families
(Gaussian mixtures, semicircle, box, gapped pairs, pseudogap — the
legacy catalog).  **Labels are noise-INDEPENDENT** (user correction
2026-08-26, consistent with step 1's exact labels and with real data
where σ is only estimated): one fixed label per truth — the
machine-precision MPM extraction, canonically truncated by weight to
P_max (capacity-matched; truncation residual ~10⁻⁴–10⁻⁶, far below any
realistic noise; deterministic extraction protocol = the canonical
label).  The noise does its teaching on the INPUT side only, exactly as
in step 1 — the mass-weighted OT loss absorbs unresolvable detail and
the network learns σ-calibrated hedging.  Pole-loss only; no ω-grid
enters training.  **What stays frozen**: objective (width metric, no
concentration), β = 8, all judges.  **Latent width is the one
in-step factorial** (user remark: AU has been pinned at cap in every
run): arms at latent 24 (control) and 32/48, judged identically — the
data change is the step; capacity is swept within it, as the objective
was within step 1.

**Build order**: (1) label bank + unit tests (bank reproduces A_true to
noise-resolution tolerance; rank grows with SNR); (2) generator
integration (smooth families as new motif classes); (3) training A/B vs
s1_metric at 60k; (4) smooth-shape probes (gaussian pair, semicircle,
gapped) + their menu templates via the same noise-matched pole maps;
(5) real-data checkpoint B.

**Pass gates (all banked numbers)**: manifold floor on Holstein
24.0 → down materially (THE gate — but see the 2026-11-24 re-measurement
in the step-2 roadmap: the 24.0 was a first-order descent stopped at its
step cap, not a floor); legacy canary 0.438 → down (its
families become in-distribution — now a direct target); seven step-1
probes stay green; new smooth probes recover their noise-matched labels;
Holstein w-sensitivity flag flattens; dual-output full renderings lose
their spikes at equal calibration (the current gold Holstein curve is
the "before" picture).

**Coverage protocol** (how "wide, rich, meaningful enough" is made a
measured property): (1) mechanism vocabulary + composition (K ≤ 3,
mirroring, physics-scaled ranges) — coverage in mechanism space, not
function space; (2) a literature audit table: published DQMC spectral
phenomenology per target model → motif composition, gaps becoming new
families with menu entries and probes; (3) leave-one-family-out
training arms — the generalization matrix replacing coverage claims;
(4) real data as permanent auditor via the manifold floor and the
w-sensitivity flag, closing the loop gap → mechanism → family →
retrain; (5) no prior-hacking: ranges from physics scales, every
distribution change A/B'd (the ρ lesson); (6) stratified judging:
per-family streams, per-family probes, rotating canary, AU vs latent
width.  Label-truncation residual: estimated 10⁻⁴–10⁻⁶ from geometric
rational-approximation decay + measured MPM ladders; pinned per family
by the bank's first unit test.

**Grid convention hardened NOW, not deferred** (user directive): the
80/81 lesson is enforced by construction — `prepare_inference(mg)` is
the blessed real-data entry point (encoder = full native grid, fits =
statistical slices, whitener attached), z_descend carries the warning,
and a regression test pins the convention on sum-rule-redundant data.

**Deferred, in order, each its own arm**: latent-organization heads
(on/off A/B on the step-2 checkpoint); β-extension 8 → [6,10] → [2,20]
with grid-robustness augmentation; Perlmutter port +
production run; UQ calibration; MaxEnt/SmoQyDEAC benchmarks; release
gates.

**Foundation-model track** (adopted 2026-11-23, user direction: keep it
active alongside the stepwise protocol; every item is an arm judged by
`poleflow eval`).  The information limit is irreducible, but the measured
gaps are model-limited (Holstein manifold floor 3.8 vs target 0.175;
amortized χ² 10²–10³; best-of-64 posterior samples fail to cover
balanced pairs), and those are what the ideas below target.

| idea | where it lives now | status | next arm |
|---|---|---|---|
| learned prior × exact likelihood | decoder manifold + N(0,I) latent = prior over pole sets; z-descent = MAP under the exact χ² (the kernel enters only through the forward map, so the decoder is kernel-agnostic; the encoder is the kernel-specific proposal) | in place, MAP only | generative prior over pole sets (flow matching / diffusion) with exact-likelihood guidance → posterior samples, calibrated bands, one prior for every kernel |
| conditional generative decoder | — | not started | keep the encoder, replace the deterministic decoder with conditional flow matching over pole sets; head-to-head vs the VAE |
| data diversity over parameters | step-2 data arm (smooth label-bank truths) | running | physics-sourced corpus: small-cluster ED (exact pole labels), DMFT, exactly solvable models |
| scaling curves | latent width 24/32/48 factorial in the step-2 screen | running | network-size ladder, on the generative model where capacity matters more |
| test-time compute + verifier | z-descent, anchored rank scan, LR count test, positivity certificate (~60 s per dataset) | in place | best-of-N / guided sampling once a generative prior exists |
| fine-tune on real data vs the likelihood | `poleflow finetune` (encoder only) | exists, unused in judging | judge it on the Holstein cell |
| breadth across kernels | fermionic G(τ) only | not started | bosonic / conductivity kernels through the same decoder (forward-map swap) |

**Step-2 data arm, 6k screen** (*measured*, 2026-11-23;
`scripts/step2/data_arm_screen.sh`, judged by `poleflow eval --tier screen`,
`out/eval/step2_screen6k/`).  Bank: v1-protocol labels at β = 8, 1024
truths per family (seed 2), filtered to data gap < 3e-5 (5088 of 5120 kept;
`scripts/step2/filter_bank.py`); every kept label reachable by the M1
decoder, loss load Σb²/a ≤ 0.25.  Arms: M1 recipe + smooth bank truths at
p_smooth 0.3, latent 24 / 32 / 48; control the M1 recipe at 6k, two seeds
(equiv_ctrl6k, conc/ctrl_s2_6k).  (i) Streams: canary 0.511 → 0.424 /
0.433 / 0.440 (the families become in-distribution), pole stream
0.259 → 0.271 / 0.275 / 0.300.  (ii) Amortized pass: better on all 10
smooth cells (gapped 0.31 → 0.14, semicircle 0.43 → 0.33, box 0.48 → 0.37,
pseudogap 0.28 → 0.22), worse on 13–16 of 18 pole-closed cells.  (iii)
z-descent 3000: D24 better on 7 of 10 smooth cells, none worse; even on
pole-closed (8 better / 6 worse, mostly inside the control's seed spread);
the smooth gap to MaxEnt narrows (gapped 5.4× → 2.6×, gauss 4.6× → 1.8×,
pseudogap 3.8× → 2.3×) and poleflow now beats MaxEnt on semicircle and box at
1e-3 (2.2–2.3×).  Latent factorial: 24 wins (best streams, smooth tally,
Holstein MAP 0.176); AU stays at cap in every arm.  **Promoted: D24.**
(iv) **THE gate is training-length dependent**: at 6k every model, control
included, reaches the Holstein manifold floor at target (0.171–0.176 vs
0.175; the descent stops at target) and MAP χ² 0.18–0.36, while M1-60k sits
at floor 3.83 / MAP 15.1.  Longer training narrows the decoder manifold
away from the real cell — the real-data auditor of the coverage protocol
firing.  [*Re-measured 2026-11-24*: wrong reading.  Every one of these floors is an
Adam descent that either stopped at the target or hit its 10,000-step
cap; converged, every checkpoint reaches the target.  Training length
changes how quickly first-order descent gets there, not the manifold.]  The 60k A/B therefore keeps snapshots every 5k steps for both
arms (`--keep-snapshots`, `scripts/step2/data_arm_60k.sh`).

**Step-2 data arm at 60k: the floor gate as banked falls 15× — an optimiser
effect, see the re-measurement below** (*measured*, 2026-11-24;
`scripts/step2/data_arm_60k.sh`, `scripts/step2/floor_curve.py`,
`out/step2/data_arm/floor_curve.{json,png}`).  D24 (M1 recipe + trusted
smooth bank, p_smooth 0.3, latent 24) vs the M1 recipe retrained with the
same code, both with snapshots every 5k steps.  Final (EMA) models on the
Holstein cell: manifold floor **0.21 (1.2× target) vs 3.22 (18×)**, MAP χ²
2.37 vs 29.8; the original M1-60k reference sits at 3.83 / 15.1.  Along
training (raw-weight snapshots) the control swings — floor 0.19–1.0, MAP
2–34 — while D24 stays at the target for most of the run (floor 0.17–0.54,
MAP 0.18–2.6); both rise in the last two snapshots (55k, 60k: the end of
the cosine schedule), which the EMA final averages out for D24 but not for
the control.  This refines the 6k reading: the control's real-data fit is
unstable along training, and the smooth data stabilises it, rather than
training length narrowing the manifold monotonically.
**Full scorecard** (`poleflow eval --tier full`, `out/eval/step2_60k/`):
streams D24 / ctrl60 / M1 — pole 0.189 / 0.218 / 0.230 (D24 now best on
the pole stream too; at 6k it trailed), canary 0.315 / 0.466 / 0.504.
Versus ctrl60, D24 is better on all 10 smooth cells under every method;
on the 18 pole-closed cells zd3000 14 better / 4 worse, certified minimal
form 9/4, full rendering 9/6.  Versus MaxEnt: better on all 18 pole-closed
cells; smooth (full rendering, 1e-4) gapped 9.2× → 1.6× behind, gauss
3.6× → 2.0×, pseudogap 2.4× → 1.1×, and ahead 4× on semicircle and box.
Holstein: certified minimal χ²/target 0.78 (ctrl60 1.33, M1 0.88), full
rendering 0.32.  Gates: floor ✓ as banked (3.83 → 0.21; converged, both
reach the target — the gate that separates the arms is the MAP fit under
the model's own prior, below), canary ✓, smooth probes ✓,
pole-closed parity ✓ on the suite proxy (the template-menu "seven probes"
judges are not in the suite yet); the full-rendering spike gate is only
partly met — peak height 0.42 → 0.31 and roughness Σ|A''| 1.44 → 1.20 vs
M1, but equal to ctrl60 (1.20) and still a comb over the 2 < |ω| < 5
bands (`holstein_full_renderings.png`), consistent with the v1 labels'
own wiggles around smooth shapes; w-sensitivity not measured.  **D24-60k
is the step-2 checkpoint.**

**Conditional flow-matching posterior, first screen** (*measured*,
2026-11-23; `models/flow.py`, `scripts/flow/{train_flow,judge_flow}.py`,
`out/flow/judge_F6k/`).  Pole tokens (12 slots × (asinh ε/π, log(γ−γ_min),
log a, atanh d/D) + a presence channel; empty slots at the mean with
presence −1 — a first version marking them by log a = −14 put them ~8σ out
and let them dominate the loss, 27 vs ~1), Hungarian-paired flow matching,
a 4-layer transformer over the tokens cross-attending to the VAE's own
encoder outputs; 1.0M parameters, 6k steps, the exact training
distribution of the VAE control (M1 recipe, `equiv_ctrl6k`, 0.82M).
Judged on 256 held-out prior draws × 100 samples:
(i) **calibration**: SBC max KS 0.197 vs the VAE's 0.290 (5% critical
0.085) — neither calibrated; the flow's rank histograms hump (too wide),
the VAE's are U-shaped (overconfident).  90% interval coverage 0.97 vs
0.62; pointwise 90% band coverage 0.955 vs 0.522.
(ii) **data consistency fails, and the breakdown says why**: sample χ²
median 3.0e3 vs the truth's 1.0; by noise level, flow 8.1 / 724 / 7.1e4
and VAE 2.95 / 54 / 2.5e3 at 1e-2 / 1e-3 / 1e-4, while flow coverage stays
0.95 at every level (VAE 0.79 / 0.60 / 0.40).  The flow's posterior does
NOT contract with SNR — its coverage at low noise is the trivial kind (wide
enough to contain everything).  Both amortized models leave the data's
precision unused; the VAE pipeline recovers it by per-instance descent.
(iii) two-sided pairs 80/20 → 50/50: the flow's side-weight median tracks
the truth (0.78 / 0.62 / 0.55 / 0.51) with q05–q95 containing it; the 6k
M1 control also gets the side weights (the s1_metric mirror attractor is
not reproduced by this control), so the test does not discriminate here.
(iv) suite truths and Holstein: bands contain the truth (0.94–1.0, 0.73
semicircle/box) but sample χ² is 10²–10⁵ and Holstein χ²/target ~8e4.
Reading: the amortized flow is a broad, roughly covering posterior that
ignores data precision.  Note the published conditional-diffusion
continuation (arXiv:2608.13123) never checks χ² of its samples.  Next:
(a) 60k training (does amortized precision grow with budget?);
(b) sample-then-refine with the exact likelihood (each sample pulled to the
data with a proximity term), re-judged for calibration.

**Sample-then-refine fixes the flow's precision gap** (*measured*,
2026-11-23; `models/flow.refine_samples`, `scripts/flow/judge_str.py`,
`out/flow/str_F6k/`).  Each flow sample's token coordinates minimise
½χ²(exact likelihood) + ½λ‖u − u_k‖² (tether to its own start; presence
kept), all samples as one batch.  Tether scan (32 prior draws × 32 samples
per noise level, 300 steps): at noise 1e-2, λ = 1 is calibrated — χ² 0.94
(truth 1.01), 50/90% coverage 0.53/0.90, band 0.90, W₁ 0.56 → 0.25;
λ ≤ 300 barely matters at lower noise and per-sample noise redraws change
little — the optimiser budget binds (χ² 2.7 at 1e-3, 175 at 1e-4).
Budget scan (16 draws × 32): at 1e-3, 3000 steps with cosine lr
0.05 → 0.005 and error bars annealed 30× → 1 over the first 70% give χ²
0.92, coverage 0.49/0.89, band 0.89, W₁ 0.064 (raw 0.57) — calibrated; at
1e-4, a 100× anneal gives χ² 1.85 / 1.49 at 3000 / 5000 steps, coverage
0.64/0.92 and 0.60/0.90, band 0.91/0.90, W₁ 0.053/0.049 — near-calibrated,
50% intervals slightly wide.  Chosen schedule: 3000 steps, anneal from an
absolute 1e-2 (`anneal_from`), λ = 1, no redraw.
**Final judge of that schedule** (`out/flow/str_F6k/final.json`): on 96
held-out draws of the FULL training distribution (noise 3e-5–3e-2, all grid
spacings and correlation lengths) [*corrected 2026-11-24*: the generator
draws one noise model and one grid per batch, so these 96 draws are three
settings — noise 1.8e-2, 1.0e-4 and 2.1e-2; and the 50% / 90% coverages
quoted in this and the next two paragraphs are to be read against 0.47 /
0.85, not 0.50 / 0.90 — see the re-measurement below], 32 samples each — refined: SBC max KS
0.156 (5% critical 0.139), coverage 0.44/0.78, band 0.83, χ² 0.94, W₁ 0.46;
raw flow: KS 0.250, 0.67/0.95, band 0.92, χ² 2.67, W₁ 0.67; VAE: KS 0.250,
0.39/0.69, band 0.57, χ² 1.66, W₁ 0.64.  Best of the three on calibration
and accuracy, but over the full noise/grid range the 90% intervals cover
78% — mildly overconfident there, where the fixed-grid per-noise scans were
calibrated; the per-noise/per-grid breakdown is the open diagnostic.  On
the 14 frozen truths (outside the training prior for the 5 smooth ones):
posterior-mean W₁ 0.020–0.091 at 1e-4 and 0.041–0.096 at 1e-3 (VAE one-pass
0.05–0.82), sample χ² 0.85–1.07 (pseudogap 1.6 at 1e-4), band coverage
0.90–1.00 at 1e-4 except pseudogap 0.74, 0.68–0.96 at 1e-3.  **Holstein**:
200 refined samples fit the real cell at χ²/target median 1.05 (q05 0.41,
q95 6.0; raw flow ~8e4).  The bands are tight on the gap edge and the
±1 peaks and wide over the 2 < |ω| < 5 bands, where the median sits between
the shipped SmoQyDEAC humps and the VAE pipeline's sharp replicas — the
data-versus-prior split made visible.
**At 60k the refined flow is MORE overconfident, and the cause is
measured** (`out/flow/str_F60k/`, `scripts/flow/diag_str.py`).  F_60k's raw
posterior is sharper than F_6k's (full-distribution χ² 2.67 → 1.21, W₁
0.67 → 0.49), but refined coverage drops 0.78 → 0.68.  Breakdown (16 draws
× 16 samples per cell, grids of 33 and 161 slices): converged refinement
without noise redraw collapses the spread along data-determined directions
— 90% coverage 0.54–0.58 at noise 3e-2 with χ² 0.88 (fitting the noise),
0.75–0.78 at 1e-3 — and a per-sample noise redraw (randomize-then-optimize)
restores it: 0.83–0.85 at 3e-2 (χ² 1.01), 0.86–0.88 at 1e-3.  It mattered
nothing at 300 steps because the samples never converged there.  Two open
items: at 3e-2 refining hurts the posterior mean (W₁ 0.97 → 1.39 on the
coarse grid; the raw flow is already consistent there), and at 3e-5 the
3000-step schedule does not converge (χ² 6–15, coverage 0.77–0.82).
Default changed to redraw on.
**With the redraw, the refined 60k flow is calibrated on the full training
distribution** (`out/flow/str_F60k_redraw/final.json`; 96 held-out draws ×
32 samples, noise 3e-5–3e-2, all grids): SBC max KS **0.125 < 0.139** (the
5% critical value, all 9 statistics), coverage 0.56 / 0.89, pointwise band
0.906, sample χ² 0.98, posterior-mean W₁ 0.43 — against raw flow KS 0.229
(0.56/0.94, W₁ 0.48) and the 60k VAE control KS 0.281 (0.36/0.64, band
0.55, W₁ 0.60).  Suite truths: band coverage median 0.96 at 1e-3 and 0.95
at 1e-4 (minimum 0.60/0.72), χ² 0.98/1.17.  Holstein: χ²/target median
1.64 (q05 0.94, q95 3.9) — redrawn samples each fit a different noise
realisation, so their χ² against the one measured mean sits above the
target by construction.  The first poleflow output with tested, calibrated
error bars.  [*Superseded 2026-11-24*: on 1000 truths at 40 noise levels,
with a converged solver, the refined posterior is conservative rather than
calibrated — 50% intervals cover 60%, 90% cover 94% — and the Holstein
excess was the optimiser, not the redraw: see the re-measurement below.]
Caveats: one training seed, 96 draws; calibration is
in-distribution (real data cannot be checked this way); the 3e-5 and 3e-2
items above remain.  Summary figures (`scripts/flow/str_summary_fig.py`,
from the two final.json files, no reruns): `summary_full.png` (KS,
coverage, χ², W₁ and Holstein spread, redraw vs no-redraw vs raw vs VAE)
and `summary_suite.png` (per-truth W₁ vs the VAE's amortized output, band
coverage at both noise levels), both in `out/flow/str_F60k_redraw/`.

**Solver and calibration re-measurement** (*measured*, 2026-11-24;
`physics/lsq.py`, `models/flow.refine_samples`, `refine.{refine_latent,
z_descend}`, `scripts/flow/{stratified_sbc,lm_refine_test,holstein_redraw}.py`,
`scripts/step2/floor_lm.py`, `scripts/eval/temperature_transfer.py`;
artifacts `out/flow/review_20261124/`, `out/step2/floor_lm/`,
`out/eval/{lm_60k,temperature_transfer,acceptance_20261124}/`).  A review of
the two days above found two faults in how the flow was judged and one in
how every per-dataset fit since step 1 was optimised.  This entry
supersedes the readings it names; the bracketed notes elsewhere in this
file point here.
(i) **The coverage reference was biased.**  `judge_str.metrics` covers the
truth with `np.quantile` intervals of S samples; a perfectly calibrated
posterior scores (S−1)/(S+1) × nominal on that estimator — 0.47 / 0.85 at
S = 32, 0.44 / 0.81 at S = 16 (simulated).  Coverage is now read from
randomised PIT values (rank + U)/(S + 1), exactly uniform at any S.
(ii) **The "full distribution" test was three noise settings**, because
`PolePriorGenerator.batch` draws one noise model and one grid per batch.
`stratified_sbc.py` gives every noise level its own batch.
(iii) **First-order descent was not converging, anywhere.**  Both fits are
nonlinear least squares whose curvature spans ~σ⁻² between directions, so
Adam needs step counts that grow with it.  A batched Levenberg–Marquardt
with the exact pole Jacobian (closed form, checked against autograd to
1e-15) replaces it: `refine_samples(solver="lm")` is now the default,
`RefineConfig(solver="lm")` / `z_descend(solver="lm")` are available (Adam
stays the latent default until the scorecards are re-banked; the acceptance
check still passes 204 / 0 fail / 8 drift).  *Refinement*, identical
samples, redrawn targets and objective (16 truths × 16 samples per level):
at noise 3e-5 Adam (3000 steps) ends at median χ² 5.25 with 72% of samples
above 2, LM at 1.24 with 26%, posterior-mean W₁ 0.034 → 0.025; at 1e-4
1.18 → 1.05, W₁ 0.076 → 0.054; equal at 1e-3; 11–14 s against 115–220 s.
*Latent MAP*, `poleflow eval --tier lm` against the banked `zd3000` rows (224
paired runs per model, same cases and draws): W₁ geometric-mean ratio 0.92
(D24), 0.86 (ctrl60), 0.90 (M1), better in 67–75% of runs, median χ²
1.34 vs 1.42 (D24), median runtime 1.9 s vs 7.1 s; at noise 1e-4 D24
improves on 11 of 14 cases (Lorentzian pair 0.065 → 0.042, Gaussian pair
0.056 → 0.036, semicircle 0.029 → 0.019, pseudogap 0.070 → 0.040), at
1e-3 the two agree to three digits.
(iv) **The Holstein "manifold floor" was never a floor**
(`out/step2/floor_lm/`).  Every banked floor is a 10,000-step Adam descent
that reports `converged = False`:

| checkpoint | banked floor (Adam 10k) | Adam 40k | LM, prior off | \|z\| there | LM MAP from the encoder mean | MAP objective, 5 starts |
|---|---|---|---|---|---|---|
| s1_metric | 23.96 (137×) | 19.4, falling | target, 662 it | 212 | 56× (stationary) | 1410–4574 |
| M1 | 3.83 (22×) | 0.57, falling | target, 81 it | 102 | 21× (budget) | 2783–3861 |
| ctrl60 | 3.22 (18×) | 0.176 at step 22,576 | target, 52 it | 92 | 47× (stationary) | 2336–3315 |
| D24 | 0.21 (1.2×) | 0.175 at step 13,506 | target, 44 it | 59 | 1.00× (at target) | 511–3163 |

Every manifold — step 1's included — contains a noise-level fit of the
cell, at a latent norm 12–43× that of a typical prior draw (4.9).  The
step-1 "boundary proof" and the "gate falls 6.3× / 15×" headlines measured
how fast first-order descent travels there.  What does separate the arms is
the fit under the model's own prior: from the encoder mean D24's MAP
reaches the noise target while ctrl60 and M1 stop 47× and 21× above it —
but the MAP landscape has several stationary points (D24 lands at 1.0–11.7×
target over five starts, ctrl60 at 7.8–47×, M1 at 21–32×), so a single MAP
number is a start-dependent quantity; quote the range.  `poleflow eval` now
records both protocols and how each fit ended (docs/EVAL.md).
(v) **Calibration on 1000 truths** (40 noise levels 3e-5–3e-2 × 25 truths
× 32 samples, grids and correlations cycled; `stratified_lm.{json,png}`).
Refine + redraw with LM: 50% / 90% intervals cover **0.596 / 0.943**
(±0.007 / 0.003), max KS 0.100 against a critical 0.052 — *conservative,
not calibrated*: error bars about 15–25% too wide, by noise 0.67 / 0.97 at
4e-5 falling to 0.55–0.58 / 0.91–0.95 above 6e-4.  Sample χ² median 0.99
(raw flow 178), 5.2% of samples above 2.  The data-fit rank (the truth's
χ² ranked among the samples'; uniform if calibrated, mean 0.5) is 0.53
overall — 0.28 at 4e-5 (some samples still fit worse than the truth),
0.55–0.63 above 2.5e-4 (samples fit slightly better than the truth) —
against 0.02 for the raw flow at every level: the raw flow never fits as
well as the truth, including at 2e-2 where its median χ² looks acceptable.
Posterior-mean W₁ relative to the raw flow: 0.20 at 4e-5, 0.44 at 6e-4,
0.93 at 3.6e-3, 1.02 at 8.7e-3, **1.20 at 2.1e-2** — refinement hurts at
the top of the noise range.  Two additions measured on the same draws:
keeping a raw sample that already fits the data within noise (*gated*; 12%
of samples at 8.7e-3, 29% at 2.1e-2) brings those ratios to 0.98 and 1.05
at unchanged coverage (0.605 / 0.947); rejecting refined samples whose χ²
is implausible for a posterior draw (*accept*; 72% kept at 4e-5, 89% at
1e-4, ≥ 93% above) lowers W₁ at the low-noise end by 15–25% (0.039 → 0.029
at 4e-5) and gives 0.585 / 0.939.  The excess width is uniform over the
seven window-weight statistics (50% coverage 0.63–0.72 at noise ≤ 1.2e-4;
the peak position is near nominal at 0.54) and is the raw flow's
(0.73 / 0.97): the flow does not contract with the data's precision,
the likelihood repairs the directions it determines, and the rest keep the
flow's spread.
(vi) **The pole count is the refinement's blind spot.**  It is fixed by the
flow sample; P(sample count = true count) is 0.12–0.29 at every noise
level and does not sharpen as the noise falls.  After LM the samples left
above χ² = 2 are mostly those with fewer poles than the truth (47% of them
against 14% of the rest at 3e-5; 22% against 2% at 1e-4).
(vii) **Holstein, converged** (`holstein_redraw_lm.{json,png}`, 200
samples): with LM the refined samples fit the cell at χ²/target 1.21
[0.69, 1.98] under the whitener redraw and 0.94 [0.56, 1.63] when each
sample's target is a bootstrap of the bins, with 5% and 2.5% above 2×
target — against 1.64 [0.94, 3.87] and 1.46 [0.85, 3.89] with 26–30% above
2× under Adam.  The excess the previous entry attributed to the redraw
"by construction" was the optimiser.  Without a redraw LM fits the mean at
0.23× target: noise fitting, so the redraw is not optional.  1.5% of
samples cannot reach the data; they carry a median of 2 poles against 12
(the slot cap) for the rest.  The whitener overstates the bins' own scatter
by more than 10× in 57 of 80 whitened directions (it costs at most 1–2
resolvable kernel modes); a bootstrap redraw is the consistent choice on
real cells (bands 4% narrower).
(viii) **Tried and not adopted.**  Data fission (the flow conditioned on a
deliberately noisier copy, the likelihood on the independent remainder):
no better anywhere, worse W₁ at low noise.  One global quantile
recalibration map fitted on even noise levels and tested on odd ones:
coverage 0.52 / 0.91 on the held-out half but max KS still 0.097 against
0.073 — the excess is not a single rescaling.
(ix) **Temperature** (`out/eval/temperature_transfer/`): five suite truths
rebuilt at β = 4, 8, 16 (Δτ = 0.125, noise 1e-3, 4 draws).  The β = 8
checkpoints do not degrade away from 8: geometric-mean W₁ 0.050 / 0.060 /
0.065 (D24 + LM MAP) and 0.062 / 0.059 / 0.046 (refined flow mean) against
MaxEnt 0.144 / 0.137 / 0.146.  The one case MaxEnt wins at every β is the
Gaussian pair (0.048–0.068 against 0.074–0.170 and 0.079–0.087).
**Judging rules from here on**: coverage from randomised PIT; one batch
per noise level; the data-fit rank in every calibration judge; a floor or
MAP is quoted only with its `converged` / `stationary` flag; the refined
flow is compared with the VAE pipeline at equal test-time compute, not
with the amortized pass.  **Open**: the flow's excess width (it needs to
use the data's precision — noise-scaled input features are the first
candidate); pole births and deaths during refinement; the Gaussian / gapped
/ pseudogap gap to MaxEnt (D24 + LM MAP is 1.4–3× behind at both noise
levels, with the smooth truths in-distribution for D24); an out-of-prior flag for real cells; one
training seed everywhere; no real QMC cell with a known spectrum.

**Step 3 opened: physics-sourced truths, a temperature grid, the posterior
report** (2026-11-24; user decisions of that day: fermionic G(τ) only for
the first reliable release; every model with an exactly known spectrum goes
into the training set; the tool reports one posterior band under a stated
prior, with its evidence).
(i) **Exactly solvable models** (`data/exact_models.py`, 29 tests, each
formula checked against an independent route — brute-force Brillouin-zone
sums, the elliptic-integral closed form, the textbook atomic limit, the
independent-boson Poisson ladder).  *Continuum*: lattice Green's functions
G(z) of the 1D chain, square (with t′), triangular and honeycomb lattices,
the Bethe and d = ∞ hypercubic lattices, the dimerised (SSH) chain,
mean-field BCS on any symmetric band, the resonant level in a band, and the
Falicov–Kimball model on the Bethe lattice (exact DMFT, gap at U = 2t).  A
truth is the model with a lifetime η ≥ the resolution floor, A(ω) =
−Im G(ω + μ + iη)/π, whose Stieltjes transform is G(z + μ + iη) exactly —
no singular integral is taken, and the label-bank protocol applies
unchanged.  *Discrete*: the Hubbard atom, Hubbard clusters of 2–4 sites, an
Anderson impurity with 1–3 bath levels and the Holstein–Hubbard atom, by
exact diagonalisation (finite-T Lehmann sums); with a lifetime these ARE
pole sets, so they enter the pole prior with exact labels and no fit, and
unbroadened they give delta-spectrum test data with G(τ) in closed form.
(ii) **Labels**: the step-2 extraction on 30 lattice truths (10 families ×
β = 1, 8, 20) gives 5–12 poles with data gap 1e-10–1.2e-5, all positive,
2–7 s each.
(iii) **Known-answer baseline, before any of this is trained on**
(`scripts/eval/exact_models_judge.py`, `out/eval/exact_models/`; β = 8,
noise 1e-3, 32 truths, the current F_60k / D24 checkpoints and MaxEnt on
the same draw, W₁ between cumulative weights on a 6e4-point grid).
Lattice truths (20): lowest W₁ — refined flow 11, VAE latent MAP 6,
MaxEnt 3; geometric means 0.123 / 0.181 / 0.229; the flow's samples fit
(χ² 0.96) where the VAE's MAP often does not (median 1.52, up to 10).
Exactly diagonalised truths (12): flow 5, VAE 1, MaxEnt 6; geometric means
0.246 / 0.386 / 0.280.  These errors are 2–5× the suite's at the same noise
(0.05–0.17): band edges, van Hove peaks, coherence peaks and multiplets are
outside every prior trained so far, and on finite-cluster spectra the
pipeline is no better than MaxEnt.  This is the number the step-3 training
has to move.
(iv) **Prior generator**: `beta_choices` (a β grid — bank labels are
β-dependent), `p_exact` (exactly diagonalised truths drawn on the fly,
3 ms each), precomputed exact spectra of the bank truths on the quadrature
nodes (`<bank>.nodes.pt`; lattice sums at β = 20 cost seconds on the real
axis).  Defaults leave the step-2 stream bit-identical.
(v) **Bank** (`scripts/step3/build_physics_bank.py`, `out/step3/bank/`):
5 smooth + 10 lattice families × β ∈ {1, 1.5, 2, 3, 4, 6, 8, 12, 16, 20} ×
64 truths = 9600 labels in 81 min (12 workers); **9417 trusted** (data gap
< 3e-5 and dip within tolerance): 573–640 of 640 per family (lowest:
gapped pair 573, Gaussian mixture 612, SSH chain 618), 913–955 of 960 per
β (lowest at β = 1 and 20); median data gap 2e-8–3e-7, median 7–11 poles.
(vi) **The posterior report** (`posterior.continue_posterior`): refine +
redraw (a bootstrap of the bins on real cells), raw samples that already
fit kept as drawn, implausible misfits rejected; the band; the prior stated
in words; per-window spectral weight next to the **prior-free bracket** —
the range any non-negative normalised spectrum can put in the window with
every whitened residual within 3.5σ (two linear programs, nothing learned);
warnings for a low accept rate, the pole-slot cap and out-of-range inputs.
Measured: on the in-prior Lorentzian pair at 1e-3 the posterior spans a
median 15% of the bracket and is correct; on the Holstein cell 15–20%, 88%
of samples accepted, χ²/target 0.96 [0.55, 1.34].  Hard-edged window
weights are never well determined by the kernel, so the share is reported
as a number and is not a warning.
(vii) **Ranges of the first release** (fermionic G(τ)): β 1–20 on the grid
above; Δτ from {0.02, 0.05, 0.1, 0.125, 0.2, 0.25, 0.5} with 9–401 slices
(finer grids are thinned at inference: beyond ~400 slices neighbouring
points add no resolvable information); relative error bars 1e-5–3e-2.
(viii) **Pole births** (`models/flow.add_pole`, `scripts/flow/birth_test.py`,
`out/flow/review_20261124/birth_test.{json,png}`): a sample still above the
accept threshold after least squares gets one more pole — light, at the
position and width of a pole borrowed from a sample that fits the same
data — and a second fit from where the first ended, up to two rounds, kept
only when it fits better.  Same flow samples and redrawn targets, 16 truths
× 16 samples per level: the share of samples that fit rises 0.68 → 0.88 at
noise 3e-5, 0.85 → 0.95 at 1e-4, 0.96 → 1.00 at 3e-4, 0.95 → 1.00 at 1e-3;
W₁ of the accepted ensemble 0.0185 → 0.0203, 0.048 → 0.040, 0.105 → 0.098,
0.070 → 0.070; coverage unchanged.  It repairs the "cannot fit" samples; it
does not narrow the bands.  On by default in `continue_posterior`
(`max_births=2`).
(ix) **First real DQMC data with a known answer**
(`scripts/dqmc/{hubbard_dimer.jl,judge_dimer.py}`, `out/dqmc/`; SmoQyDQMC
2.0.11 in its own Julia project).  Half-filled Hubbard dimer, U = 4t,
β = 8, Δτ = 0.05, symmetric Trotter, 400 bins of 50 measurements; exact
spectrum by diagonalisation (four lines: ±1.83 with weight 0.42 each,
±3.83 with 0.08 each).  The measured G(τ) agrees with the exact one at
the level of the error bars (relative error bar 1.1e-3, rms z 0.91, max
2.5; χ² of the exact G against the data 1.34× target) — no Trotter bias
visible at this precision.  Continuation of the measured data, W₁ to the
exact cumulative weight: refined flow posterior **0.328**, VAE latent MAP
0.405, MaxEnt 0.777.  All 200 flow samples fit (χ²/target 0.61, none
needed a birth); the two main lines are placed correctly, the ±3.83
satellites are not resolved by any method (the flow's band has a shoulder
there); the samples use all 12 pole slots, which the report flags.  One
model, one parameter point: a first data point, not a validation.
(x) **Simulator feedback in the flow — judged in (xv): no gain, not adopted**
(`FlowPosterior(feedback=True)`, `train_flow.py --feedback`; cf. Holzschuh
& Thuerey, arXiv:2410.22573).  The measured defect it targets: the raw
flow's samples never fit the data as well as the truth does (data-fit rank
0.02 at every noise level), so after refinement the directions the data do
not pin keep the raw flow's excess spread (coverage 0.60 / 0.94).  With
feedback every velocity evaluation is two passes: the first gives an
estimate of the clean sample; the exact likelihood is evaluated there — one
damped Gauss–Newton step in token coordinates and log χ², float64 on the
CPU — and the second pass receives both.  Zero-initialised, trained with
the plain regression on both passes.  Checked: the step vanishes at the
truth (|step| < 5e-2 prior s.d. on noise-free data) and not away from it.
A/B at 6k steps on the step-3 recipe (F3_6k vs F3fb_6k), read by the
calibration judge below and the known-answer judge.
(xi) **Calibration judge for the reported posterior**
(`scripts/step3/calibration.py`): 12 noise levels 1e-5–3e-2 with β cycling
over {1, 2, 4, 8, 12, 20} and the grid spacing over seven values, 24
held-out truths per level from the step-3 prior (all three sources), each
through `continue_posterior` as a user's data would be; PIT coverage of
the spectral weight in the report's seven windows, the data-fit rank, and
the window-weight error, per noise level and per truth source.
(xii) **First step-3 screen: the flow learns the new truths, the refinement
erases the gain** (*measured*, 2026-11-24; `out/step3/F3_6k.pt`, 6000 steps,
18 min on MPS, p_smooth 0.35 / p_exact 0.15 / pole motifs 0.5, β grid,
noise 1e-5–3e-2; known-answer judge at β = 8, noise 1e-3, same 32 truths
and draws; W₁ geometric means of the flow posterior mean).

| flow | lattice, raw | lattice, refined | exact-diag., raw | exact-diag., refined |
|---|---|---|---|---|
| F_60k (step-2 recipe, 60k steps) | 0.249 | 0.123 | 0.500 | 0.246 |
| F_6k (step-2 recipe, 6k steps) | 0.567 | 0.132 | 0.742 | 0.257 |
| F3_6k (step-3 recipe, 6k steps) | 0.403 | 0.140 | 0.658 | 0.241 |

(VAE latent MAP 0.181 / 0.386, MaxEnt 0.229 / 0.280.)  At equal training
length the step-3 recipe makes the RAW flow clearly better on these spectra
(0.567 → 0.403, 0.742 → 0.658), and length matters as much (0.567 → 0.249
from 6k to 60k) — but after refinement all three flows land on the same
error.  The refined answer is set by the least-squares step from a weakly
tethered start, not by what the flow knows: better priors do not reach the
output through this pipeline.  This is the same defect as the excess band
width in (v) of the re-measurement, seen from the accuracy side, and it
makes the feedback arm (x) the decisive one: a flow whose own samples fit
the data needs no refinement, so what it learned survives.  Until that arm
is judged, longer step-3 training would improve only the raw column.
(xiii) **Tether strength of the refinement: 10, not 1** (*measured*,
2026-11-24; `scripts/step3/tether_scan.py` → `out/step3/tether_scan.{json,png}`;
the judges take the tether as an argument and tag their outputs `_lam<t>`).
The refinement minimises ½χ² + ½λ‖u − u_k‖² from each flow sample u_k; λ = 1
was chosen when the fits did not converge.  Known answers (β = 8, noise 1e-3,
W₁ geometric mean, lattice / exactly diagonalised):

| flow | λ = 1 | λ = 10 | λ = 100 |
|---|---|---|---|
| F_6k (step-2 recipe) | 0.132 / 0.257 | 0.096 / 0.267 | 0.087 / 0.287 |
| F3_6k (step-3 recipe) | 0.140 / 0.241 | 0.095 / 0.241 | 0.080 / 0.262 |
| F_60k (step-2 recipe) | 0.123 / 0.246 | 0.088 / 0.257 | — |

Held-out step-3 prior (288 truths, F3_6k, reported posterior):

| λ | coverage 50% / 90% | data-fit rank | window-weight error | accepted |
|---|---|---|---|---|
| 1 | 0.630 / 0.957 | 0.50 | 0.0562 | 0.96 |
| 10 | 0.612 / 0.957 | 0.47 | 0.0443 | 0.96 |
| 100 | 0.629 / 0.954 | 0.29 | 0.0459 | 0.94 |

Real data: DQMC dimer W₁ 0.328 / 0.318 / 0.374 (F_60k) and 0.355 / 0.336 /
0.362 (F3_6k) at λ = 1 / 10 / 100; Holstein cell χ²/target 0.97 → 0.99,
178 of 200 accepted, band width unchanged (0.165 → 0.160).
Reading: λ = 10 lowers the lattice error by a third and the in-prior
window-weight error by a fifth with the misfit still calibrated; λ = 100
stops the samples short of the data (rank 0.29) — rejected.  At λ = 10 the
flow has the lowest W₁ on 16 of 20 lattice and 9 of 12 exactly diagonalised
truths (F3_6k) and is behind MaxEnt on one family, the Holstein atom (0.232
against 0.222).  `continue_posterior(lam=10)` is the default.
Two things λ does NOT do.  (a) It does not make the answer depend on the
flow: three flows whose raw errors differ by 2.3× land within 9% of each
other at λ = 10 (0.088–0.096).  The gain is the fit being held in place,
not the prior showing through; (xii) stands.  (b) It does not move the
coverage: 0.61–0.63 / 0.96 at every λ.  The excess width is therefore not
made by the refinement.  The raw flow is already too wide (0.69 / 0.97) and
the refinement inherits it in every direction the data leave open.

(xiv) **Sampling temperature — tested, not adopted** (*measured*,
2026-11-24; `FlowPosterior.base_scale`, `scripts/step3/
compare_calibrations.py` → `out/step3/temperature_scan.{json,png}`).  Base
noise scaled by T at sampling, F3_6k, λ = 10, same 288 truths: reported
posterior 0.612 / 0.957 (T = 1), 0.584 / 0.947 (0.9), 0.567 / 0.931 (0.8);
window-weight error 0.0443 → 0.0445 → 0.0467; KS 0.130 → 0.115 → 0.110
(critical 0.094).  It narrows the bands on average but not evenly: at
T = 0.8 the β = 1, noise 8e-4 level reads 0.42 / 0.86 while β = 8, noise
9e-5 still reads 0.67 / 0.95.  One scalar cannot meet a per-band gate, and
an error bar that is too narrow somewhere is worse for a tool than one that
is too wide everywhere.  The attribute stays (default 1) as a per-checkpoint
constant should a better-trained flow make it uniform.
Standing statement for the report until that changes: the bands are
conservative — the nominal 50% band holds the truth about 61% of the time,
the 90% band about 96%.

(xv) **Simulator feedback — judged, not adopted** (*measured*, 2026-11-24;
F3fb_6k against F3_6k, same recipe and length; `out/step3/feedback_ab.{json,png}`).

| | raw: coverage, fit rank, weight error | λ = 1: coverage, fit rank, weight error | λ = 10: coverage, fit rank, weight error | known answers, λ = 1 / 10 |
|---|---|---|---|---|
| plain | 0.693 / 0.967, 0.01, 0.186 | 0.630 / 0.957, 0.50, 0.0562 | 0.612 / 0.957, 0.47, 0.0443 | 0.140 / 0.241, 0.095 / 0.241 |
| feedback | 0.697 / 0.972, 0.02, 0.150 | 0.621 / 0.955, 0.50, 0.0512 | 0.601 / 0.951, 0.47, 0.0451 | 0.140 / 0.244, 0.095 / 0.241 |

The feedback makes the raw samples 19% more accurate and leaves everything
that is reported unchanged: the raw samples still do not fit the data (rank
0.02), the raw coverage is the same, and after the fit the two models are
indistinguishable.  It costs 1.5× the training time (27 against 18 minutes
for 6k steps) and a float64 CPU solve per velocity evaluation at sampling.
A 6k-step screen cannot rule out that a long run would learn to use it, but
nothing here pays for one.  The code path stays (`--feedback`), off.
Why it probably cannot work in this form: the network's output is accurate
to about one part in ten of a prior standard deviation, while the data pin
some directions to one part in 10³–10⁵; a Gauss–Newton hint of that
precision is noise to the second pass.

(xvi) **Where the training matters: weak data** (*measured*, 2026-11-24;
known answers at β = 8, λ = 10, W₁ geometric mean, lattice / exactly
diagonalised; `out/eval/exact_models*/exact_models_b8_n0.01_lam10.json`).

| | noise 1e-3 | noise 1e-2 |
|---|---|---|
| F_6k (step-2 recipe, 6k) | 0.096 / 0.267 | 0.354 / 0.580 |
| F3_6k (step-3 recipe, 6k) | 0.095 / 0.241 | 0.336 / 0.558 |
| F_60k (step-2 recipe, 60k) | 0.088 / 0.257 | 0.319 / 0.557 |
| VAE latent MAP | 0.181 / 0.386 | 0.527 / 0.711 |
| MaxEnt | 0.229 / 0.280 | 0.578 / 0.702 |

At both noise levels the three flows are within 10% of one another and
40–60% below MaxEnt on the lattice spectra (17–18 of 20 lowest at 1e-2).
The step-3 recipe is 4–5% better than the step-2 recipe at equal length
and ten times the length is worth 10%: the full-length step-3 runs should
gain on both counts, modestly.  The large factor is the pipeline, not the
checkpoint.

(xvii) **Part of the excess width is a mixture over pole counts**
(*measured*, 2026-11-24; `scripts/step3/count_diagnostic.py` →
`out/step3/count_diag_F3_6k/`; `models/count.py`, `scripts/step3/
train_count.py`; F3_6k, λ = 10).  On 192 held-out pole-set truths (6 noise /
β cells, 96 samples each) the reported samples carry +1.35 poles on average
and their count is off by −6 … +8; 9% have the true count *whatever the
true count is* — the flow's count is the prior's.  Coverage inside groups
of samples, same truths: all 0.615 / 0.954, true count 0.528 / 0.919; within
one pole 0.565 / 0.925; two or more too many 0.614 / 0.959.  Samples with
too many poles are over-dispersed (rms z of the group mean 0.6–0.8), those
with too few are overconfident (1.2–2.0).  On the full step-3 prior (288
truths, all kinds) conditioning on the true count takes 0.60–0.65 / 0.94–0.97
to 0.57–0.60 / 0.91–0.96: a third to a half of the excess, not all of it.
The count is only weakly identifiable.  A classifier p(n | G, σ, β) on the
same encoder reaches cross-entropy 2.12 nats against a prior entropy of 2.36
after 6k steps (2.03 at 10k of a 30k run), gives the true count probability
0.15, and does not sharpen as the noise falls: several poles can make one
smooth feature.  Resampling the reported samples to its count posterior
(`continue_posterior(count_model=...)`, off by default; paired arm of the
calibration judge, 96 samples per truth) moves coverage 0.647 / 0.962 →
0.626 / 0.950 and the window-weight error 0.0467 → 0.0447 at an effective
sample size of about 70%.  Right direction, a sixth of the gap.
A classifier trained five times longer (30k steps: cross-entropy 1.89, true
count at probability 0.22) re-scored on the same samples
(`calibration.py recount`) gives 0.611 / 0.937 at an effective sample size
of 58%: more of the gap, still under half.  It does not pay once the bands
are calibrated (xviii): each arm given its own band table, the
count-matched 50% and 90% bands are 3–11% *wider* at equal held-out
coverage, and the window-weight error is unchanged (0.0451 against 0.0467).
Count matching stays in the code, off, and no classifier ships.

(xviii) **Band table: the reported bands are calibrated, the samples are
not** (*measured*, 2026-11-24; `posterior.band_levels`, `fit_band_table`,
`scripts/step3/fit_band_calibration.py`, sidecar `<checkpoint>.bands.json`
read by `load_flow`).  For every held-out truth and window the central level
of its sample ensemble at which the truth is just covered is |2·PIT − 1|;
the level to quote for a target coverage is the matching quantile over
held-out truths.  F3_6k, 288 truths (96 samples each), fitted on the even
truths of every cell and tested on the odd ones:

| | 50% band | 68% | 90% band | 95% | strata rms z |
|---|---|---|---|---|---|
| plain sample quantiles | 0.642 | 0.807 | 0.954 | 0.981 | 3.46 |
| pooled table (central 38% / 53% / 79% / 88% of the samples) | 0.508 ± 0.022 | 0.670 | 0.896 ± 0.014 | 0.930 | 0.80 |

By noise band 0.46–0.55 / 0.89–0.90, by β 0.42–0.55 / 0.85–0.94, all within
1.6 standard errors of nominal at 24–48 truths per stratum; β = 1 reads low
(0.42 ± 0.06 / 0.85 ± 0.04) and is the stratum to watch — there the plain
quantiles are already closest to calibrated.  Independent check on the exact
lattice spectra, pointwise in ω (a statistic the table was not fitted on):
the 90% band holds the exact A(ω) at 0.975 → 0.923 of frequencies at noise
1e-3 and 0.990 → 0.944 at 1e-2 (lowest single spectrum 0.80 / 0.84).
This is a calibration of the *bands*, by construction valid for data that
resemble the training prior and stratified only as far as it has been
tested; the samples in `PosteriorReport.poles` stay over-dispersed and say
so.  The table for a shipped checkpoint must come from the crossed design
(`calibration.py … reps`), with strata, and its held-out test goes in the
release notes.

(xix) **First full-length step-3 model, seed 1** (*measured*, 2026-11-24;
`out/step3/F3_60k_s1.pt`, `scripts/step3/run_full.sh`, 60k steps, 3.5 h on
MPS with the judges running beside it; λ = 10 throughout; the equal-length
control is F_60k, the step-2 recipe at β = 8 only).

*Calibration on the step-3 prior.*  Same 288 truths as the screen: raw
window-weight error 0.186 → 0.089, reported posterior 0.612 / 0.957 →
0.566 / 0.923, error 0.0443 → 0.0415.  Crossed design (`calibration.py … 6`
repetitions: every noise level at six β, 1728 truths): plain sample
quantiles 0.579 ± 0.006 / 0.935 ± 0.003, flat in β (0.570–0.591 /
0.927–0.946 for β = 1 … 20) and 0.61 / 0.93, 0.57 / 0.94, 0.59 / 0.95,
0.53 / 0.93 from the lowest to the highest noise band; data-fit rank 0.49
(0.43 in the lowest noise band, 0.44–0.53 by β); accepted 0.94–1.00.  The
raw flow is as over-dispersed as ever (0.723 / 0.973): length halves its
error and does not contract it.

*Band table* (`F3_60k_s1.pt.bands.json`, one row per band of relative error
bar, fitted on 2304 truths = 8 repetitions; central level of the samples
quoted for 50 / 68 / 90 / 95%):

| relative error bar | 50% | 68% | 90% | 95% |
|---|---|---|---|---|
| < 1e-4 | 0.412 | 0.587 | 0.874 | 0.946 |
| 1e-4 – 1e-3 | 0.429 | 0.598 | 0.841 | 0.908 |
| 1e-3 – 1e-2 | 0.425 | 0.592 | 0.841 | 0.913 |
| ≥ 1e-2 | 0.474 | 0.639 | 0.877 | 0.931 |

Tests that are not nominal by construction: (a) fitted on six repetitions
and scored on two fresh ones (576 truths): 0.510 ± 0.011 / 0.880 ± 0.008;
(b) leave-one-repetition-out over all eight: by β — which the table does
not stratify — 0.488–0.508 / 0.895–0.908, by repetition 0.479–0.519 /
0.883–0.916 (rms z 0.9 / 1.1).  A table with β strata as well is no better
and was not adopted.  (An early split read 0.43 ± 0.02 for the 50% band at
error bars ≥ 1e-2; the fresh repetitions read 0.54 ± 0.04 — noise.)
*The table is applied to window weights only.*  Pointwise, on the exact
lattice spectra, plain quantiles hold A(ω) at 0.952 / 0.970 / 0.985 of
frequencies (β = 8; noise 1e-4 / 1e-3 / 1e-2), 0.967 (β = 2) and 0.899
(β = 16) at the 90% level; the table's levels would give 0.937 / 0.935 /
0.957 / 0.938 and **0.832** at β = 16, where the lattice spectra carry
structure finer than twelve poles follow.  So `PosteriorReport.band` is
plain sample quantiles and `windows` is calibrated — this corrects (xviii),
which applied the table to both.

*Known answers* (`out/eval/exact_models_F3_60k_s1/`, W₁ geometric mean,
lattice / exactly diagonalised; flow lowest of 20 / of 12 in brackets):

| β, noise | F3_60k_s1 | F_60k | VAE | MaxEnt |
|---|---|---|---|---|
| 8, 1e-4 | 0.041 / 0.160 [13, 4] | 0.044 / 0.175 [12, 2] | 0.055 / 0.234 | 0.172 / **0.124** |
| 8, 1e-3 | 0.088 / 0.236 [16, 9] | 0.088 / 0.257 [15, 7] | 0.181 / 0.386 | 0.229 / 0.280 |
| 8, 1e-2 | 0.298 / 0.526 [18, 9] | 0.319 / 0.557 [17, 8] | 0.527 / 0.711 | 0.578 / 0.702 |
| 2, 1e-3 | 0.142 / 0.406 [11, 3] | 0.228 / 0.456 [7, 1] | 0.232 / 0.497 | 0.465 / **0.323** |
| 16, 1e-3 | 0.109 / 0.204 [17, 11] | 0.097 / 0.230 [18, 11] | 0.235 / 0.368 | 0.213 / 0.333 |

On every lattice family at every setting the flow is at or below MaxEnt
(worst ratio 0.98, honeycomb at β = 16).  The step-3 recipe is worth 0–7% at
β = 8, 38% at β = 2 (outside F_60k's training) and costs 12% on the lattice
spectra at β = 16.  **Line spectra are where it loses**: at β = 8, noise
1e-4 and at β = 2 MaxEnt is lower on the exactly diagonalised families
(Hubbard atom 0.092 against 0.042, Anderson cluster 0.169 against 0.088).
The exact lines given the narrowest width the pole form allows
(γ = 0.1π/β, positions and weights exact) cost W₁ 0.157 at β = 8 and 0.471
at β = 2, and the flow scores 0.160 and 0.406.  [*Corrected 2026-11-25,
(xx)*: that agreement is one of averages only.  Case by case the flow runs
from half to 2.5× the floor-only cost, so the comparison does not show that
the floor is the cause.  Tested directly in (xx): it is the binding limit
at β = 8, noise 1e-4, and it is not what loses at β = 2.]
The report now says when this is happening
(`posterior.weight_at_width_floor`, warning at ≥ 10%): the share of
spectral weight on poles pinned at the floor is 0.00 on every lattice
spectrum (100 runs over the five settings; warning on 0 of 20 through
`continue_posterior`) and 0.2–0.9 on isolated lines (warning on 7 of 12
line spectra: Hubbard atom 0.86, Anderson cluster 0.44–0.70, dimer 0.63;
silent on the trimer and other closely spaced lines, where the deficit to
MaxEnt is also small).  It fires on the real DQMC dimer (0.18) and not on
the Holstein cell.

*Suite* (`scripts/flow/suite_recon.py`, 14 truths, banked draw, W₁ of the
posterior mean, geometric mean): 0.0295 at noise 1e-4 and 0.0627 at 1e-3,
against 0.0291 / 0.0583 for F_60k at the same tether and 0.0296 / 0.0833
for the banked run (F_60k, λ = 1); VAE 0.043 / 0.102, MaxEnt 0.125 / 0.194.
Lowest on 8 and 10 of 14.  Better than F_60k on the smooth cases
(semicircle 0.078 → 0.064, box 0.086 → 0.059 at 1e-3), worse on the
pseudogap (0.055 → 0.118); MaxEnt keeps the Gaussian pair (0.012 against
0.034 at 1e-4) and the pseudogap — Lorentzian tails again.

*Real data.*  DQMC Hubbard dimer (`scripts/dqmc/judge_dimer.py`,
`out/dqmc/F3_60k_s1/`): W₁ to the exact spectrum 0.330 (VAE 0.405, MaxEnt
0.777), every sample accepted, no warnings.  The exact weight lies inside
the 90% window interval in 5 of 7 windows, with or without the table and on
three seeds: the upper satellite (ω = +3.83, weight 0.073) is put at ≤ 0.05
and its weight on the main line; the data-only bracket for that window is
0–0.235.  Holstein cell (`scripts/step3/holstein_report.py`,
`out/step3/holstein_F3_60k_s1/`): 177 of 200 accepted, χ²/target 0.99, W₁
to the SmoQyDEAC reference 0.149 (F_60k 0.145; MaxEnt 0.107, VAE 0.193 —
the reference is itself a continuation), but the samples use all 12 pole
slots (warning) and the band is 1.7× wider than F_60k's.

*Count matching* on the crossed design: 0.579 / 0.935 → 0.564 / 0.920; off,
as decided in (xvii).

(xx) **The width floor, tested directly: binding at β = 8 and small error
bars, not the cause at β = 2** (*measured*, 2026-11-25;
`scripts/step3/width_floor_test.py`, `width_floor_figure.py`,
`out/step3/width_floor/`).  The floor is γ ≥ 0.1π/β, a tenth of the first
Matsubara frequency, and the quadrature step is the floor / 3.5, so the
cost of every forward evaluation scales as 1/floor.  The test needs no
retraining: the same 64 proposals of F3_60k_s1 are refined against the same
data and the same noise redraws with the floor as trained and with the
floor divided by 4 (coordinates re-expressed, quadrature refined 4×), the
latter also at tether 1.  W₁ of the posterior mean, geometric mean, 12 line
spectra / 20 lattice spectra per setting; ratios with a paired 95% t
interval on the log-ratios:

| setting | as trained | floor / 4 | floor / 4, tether 1 | MaxEnt |
|---|---|---|---|---|
| lines, β = 8, noise 1e-4 | 0.160 | 0.141 | 0.131 | 0.124 |
| lines, β = 2, noise 1e-3 | 0.406 | 0.396 | 0.412 | 0.323 |
| lattice, β = 8, noise 1e-3 | 0.088 | 0.089 | — | 0.229 |
| lattice, β = 8, noise 1e-4 | 0.041 | 0.042 | — | 0.172 |

*β = 8, noise 1e-4.*  Lowered / as trained 0.88 [0.79, 0.99] (tether 1:
0.82 [0.70, 0.95]).  Against MaxEnt the flow goes from 1.29 [1.02, 1.62]
to 1.14 [0.96, 1.34] (tether 1: 1.05 [0.88, 1.26]): no longer separable
from MaxEnt on 12 truths, and not shown to be below it.  Eight of the 12
truths use the room (weight on poles below the trained floor); on those
0.141 → 0.117 → 0.103 against MaxEnt 0.098, and the four with dense lines
(trimer, 4-ring, Holstein atom) do not move.  The cleanest case, the
Hubbard atom: with the trained floor the samples cannot reach the data
(median χ² per point 7.0, 27% accepted, 88% of the weight on poles at the
floor, peak height that of a floor-width Lorentzian while MaxEnt's is 2.3×
taller); with the floor / 4, χ² 1.6, 45% accepted, W₁ 0.078 → 0.051
(MaxEnt 0.042).  The second atom still does not fit at floor / 4 (χ² 5.2):
a factor 4 is not always enough at this error bar.
*β = 2, noise 1e-3.*  Lowered / as trained 0.98 [0.94, 1.01], tether 1
1.02 [0.95, 1.09]; against MaxEnt 1.26 → 1.23.  Every sample already fits
(χ² 0.85, accepted 98%) and the posterior mean is two to three times
broader than floor-width lines at the exact positions
(`width_floor.png`, Hubbard trimer: W₁ 0.416, of which 0.062 from weight
more than 1 away from every line; floor-width lines 0.497, of which 0.256).
The loss there is the spread of line positions over the samples, not
their width.  Cause not established.
*Lattice spectra.*  Lowered / as trained 1.009 [1.004, 1.014] and 1.012
[1.006, 1.017]; no pole goes below the trained floor on any of the 40
runs.  The fit takes 3.3× as long (4.5 s → 15 s for 64 samples at β = 8).
Reading: a retrain with a lower floor is not justified by this — the gain
at β = 8 is available in the fit alone, and β = 2 would not be fixed by it.
Not done here: the lowered floor as an option of `refine_samples` /
`continue_posterior` (the test patches the coordinates and the quadrature
from outside), switched on when `weight_at_width_floor` fires, and coverage
of the window intervals on that path — both in (xxii); a true line
component (γ = 0 has a closed form) for the cases a factor 4 does not reach
— still open.

(xxi) **Three training seeds of the full-length model agree** (*measured*,
2026-11-25; `scripts/step3/run_full.sh "1 2 3" 60000`,
`scripts/step3/seed_summary.py`, `out/step3/seeds.{json,png}`).  Seeds 2
and 3 are the recipe of (xix) with only the training seed changed, each
judged by the same chain: calibration on 288 held-out truths of the prior
and the known-answer set at five settings.  W₁ of the posterior mean,
geometric mean, seeds 1 / 2 / 3:

| setting | lattice (n = 20) | MaxEnt | lines (n = 12) | MaxEnt |
|---|---|---|---|---|
| β = 8, noise 1e-4 | 0.041 / 0.042 / 0.041 | 0.172 | 0.160 / 0.151 / 0.160 | 0.124 |
| β = 8, noise 1e-3 | 0.088 / 0.088 / 0.088 | 0.229 | 0.236 / 0.233 / 0.234 | 0.280 |
| β = 8, noise 1e-2 | 0.298 / 0.292 / 0.294 | 0.578 | 0.526 / 0.527 / 0.523 | 0.702 |
| β = 2, noise 1e-3 | 0.142 / 0.143 / 0.142 | 0.465 | 0.406 / 0.409 / 0.411 | 0.323 |
| β = 16, noise 1e-3 | 0.109 / 0.111 / 0.110 | 0.213 | 0.204 / 0.212 / 0.206 | 0.333 |

Spread (max − min over the mean) 0–2% on lattice spectra, 1–6% on line
spectra.  The verdict against MaxEnt is the same for all three seeds at all
ten settings: ahead on eight, behind on line spectra at β = 8, noise 1e-4
and at β = 2.  Both the wins and the two losses belong to the method, not
to a training run.
*Held-out prior.*  Plain sample coverage 0.566 / 0.923, 0.564 / 0.928,
0.579 / 0.928 (nominal 0.50 / 0.90); data-fit rank 0.49, 0.48, 0.49; error
of the refined mean 0.0415, 0.0398, 0.0392 (unrefined 0.089, 0.087, 0.090).
*One band table for all seeds.*  The table fitted on seed 1's calibration
sets, applied unchanged to the 288 held-out truths of the other seeds
(`fit_band_calibration.py out/step3/cal_F3_60k_s<k> out/step3/F3_60k_s1.pt
--evaluate`, `band_table_test.json`): seed 2 0.477 ± 0.016 / 0.901 ± 0.010,
seed 3 0.495 ± 0.016 / 0.906 ± 0.009 at nominal 0.50 / 0.90 (plain
quantiles on the same truths 0.565 / 0.930 and 0.581 / 0.934).  Over the
ten strata (four noise bands, six β) the deviations scatter as sampling
noise would: rms z 0.83 and 0.88, largest |z| 1.70 and 1.88, against 2.4
and 2.5 (largest 7.2 and 4.6) for plain quantiles.  The largest stratum
gap is 0.06; with 24–120 truths per stratum the ±0.03 of gate (3) is not
resolved stratum by stratum on one seed's 288 truths — pooled it holds.
Reading: the over-coverage of the plain samples and its correction are
properties of the recipe, so one table serves any seed; seed 1 stays the
checkpoint carried forward, being the one with the full set of judges.

(xxii) **Narrow lines in the report: the lowered floor as the fit's default,
intervals that span both line shapes, and where the intervals still fail**
(*measured*, 2026-11-25; `poleflow.models.flow.LoweredFloor`,
`continue_posterior(floor_factor="auto")`, `posterior.central_interval`,
`scripts/step3/floor_option_judge.py`, `out/step3/floor_option/`).
*What changed in the package.*  (a) `LoweredFloor` re-expresses the flow's
proposals in coordinates whose width floor is divided by a factor;
`refine_samples` sizes its quadrature from the floor of the coordinates it
is given.  (b) `floor_factor="auto"`, now the default of
`continue_posterior`: fit as trained; if a tenth or more of the accepted
samples' weight sits on poles within 1.25 trained floors (the warning of
69bf13f), fit the same proposals again, against the same noise redraws,
with the floor divided by 4, and report that fit.  (c) Whenever that share
is reached, the window intervals span both readings of those poles — as
fitted, and as sharp lines at their positions — and the band table is not
applied.  (d) `central_interval`: with n accepted samples the intervals are
taken at the central level × (n + 1)/(n − 1), the rank convention the band
table was fitted in; before, a stated 90% was the central 90% of n samples,
which holds a further draw 0.87 of the time at n = 64 and 0.84 at n = 30.
With `floor_factor=1` and no narrow lines the report is bit-identical to
before except for (d).
*Judge.*  The five settings of the known-answer judge; per setting the 20
exact lattice spectra and 24 exactly diagonalised line spectra (the judge's
12 and 12 further draws); the report with 64 samples, with the option and
with the floor as trained on the same data and seed; MaxEnt on the same
data.  W₁ of the posterior mean on the line spectra, geometric mean, ratios
with a paired 95% t interval:

| setting | flagged | as trained | option | MaxEnt | option / as trained | option / MaxEnt |
|---|---|---|---|---|---|---|
| β = 8, noise 1e-4 | 14 of 24 | 0.164 | 0.145 | 0.143 | 0.881 [0.813, 0.956] | 1.011 [0.880, 1.162] |
| β = 8, noise 1e-3 | 11 | 0.254 | 0.241 | 0.291 | 0.947 [0.900, 0.996] | 0.827 [0.735, 0.930] |
| β = 8, noise 1e-2 | 7 | 0.545 | 0.539 | 0.684 | 0.989 [0.977, 1.002] | 0.789 [0.696, 0.894] |
| β = 2, noise 1e-3 | 12 | 0.431 | 0.417 | 0.367 | 0.968 [0.941, 0.996] | 1.137 [1.017, 1.272] |
| β = 16, noise 1e-3 | 5 | 0.224 | 0.218 | 0.338 | 0.975 [0.953, 0.998] | 0.645 [0.560, 0.742] |

On the 49 flagged spectra alone the ratio is 0.885 [0.847, 0.925] (0.805 at
β = 8, noise 1e-4, where the share of samples that fit rises from 0.76 to
0.88); 35 improve by more than 2%, 2 get worse by more than 2% (both at
β = 2).  At β = 8, noise 1e-4 the gap to MaxEnt on line spectra closes
(1.15 [1.01, 1.30] → 1.01 [0.88, 1.16]); at β = 2 it does not (1.18 → 1.14
[1.02, 1.27]).  None of the 100 lattice spectra is flagged (the share at the
floor is 0.000 on every one), so their fits are untouched.  A flagged fit
takes four to five times as long (47 s against 12 s for 64 samples at β = 8
with the machine shared).
*Window intervals against the exact window weights*, all settings pooled,
every window counted (50% / 90% nominal):

| | spectra | samples as fitted | as the report states them |
|---|---|---|---|
| lattice | 100 | 0.581 / 0.929 | 0.501 ± 0.027 / 0.893 ± 0.014 |
| line spectra, flagged | 49 | 0.350 / 0.708 | 0.519 ± 0.040 / 0.860 ± 0.021 |
| line spectra, not flagged | 71 | 0.360 / 0.728 | 0.290 ± 0.030 / 0.638 ± 0.035 |

The lattice row is the band table carried from prior draws to exact lattice
models: nominal pooled, 0.81 ± 0.03 at β = 8, noise 1e-4 and 0.84 ± 0.03 at
β = 2 (misses of order 1e-3 in weight), 0.99 at noise 1e-2.
What fails on line spectra is the shape of a line at a window edge, not its
position or weight.  Grouping the windows of the line spectra by the
distance of the nearest exact line to a window edge, the central 50% / 90%
of the samples as fitted hold the exact weight 0.49 / 0.91 of the time at
0.5 or more, 0.30 / 0.77 at 0.25–0.5, 0.24 / 0.58 at 0.1–0.25 and
0.28 / 0.45 below 0.1: a Lorentzian of the floor's width leaks
atan(γ/d)/π of its weight across an edge at distance d (2.5% at β = 8,
10% at β = 2 for d = 0.5), a sharp line leaks nothing, and the data do not
say which it is.  Spanning both readings is what (c) does; on the flagged
spectra it takes the near-edge windows from 0.26 / 0.57 to 0.68 / 0.96
(0.1–0.25) and from 0.31 / 0.72 to 0.54 / 0.85 (0.25–0.5), at intervals
about 1.5 times as wide.
*Not fixed.*  The 71 line spectra that are not flagged — dense sets of lines,
which the flow draws with broad poles: the share at the floor is exactly
zero on 67 of them and below 0.08 on the rest, so no threshold would flag
them — keep intervals that
are too narrow, 0.29 / 0.64 pooled and 0.12 / 0.27 at β = 2, and there the
band table makes them narrower still.  Nothing in G(τ) distinguishes such a
spectrum from a continuous one; a user who knows the system is finite has to
say so, and the report has no switch for that yet.  The bracket allowed by
the data alone held the exact weight in all 1540 windows (840 line, 700
lattice): it is the statement to use for a spectrum that may be discrete.
*Held-out prior draws* (repetition 8 of `calibration.py`, 288 truths never
used for the band table; `out/step3/cal_F3_60k_s1_rep8_floor{1,auto}`,
`_report`).  29 are flagged (10%: 15 of 141 pole mixtures, 7 of 45
broadened line models, 7 of 102 bank spectra).  With and without the second
fit, on the same truths and seeds: table coverage 0.501 / 0.887 against
0.502 / 0.885, data-fit rank 0.514 / 0.513; on the flagged 29 the
window-weight error ratio is 1.01 ± 0.03.  The intervals exactly as the
report now states them: 0.520 ± 0.016 / 0.897 ± 0.011 overall; 0.497 / 0.887
on the 259 not flagged (band table); 0.724 / 0.985 on the 29 flagged (plain
quantiles, both readings — conservative, as intended for in-prior truths
whose poles really are Lorentzians); per noise band 0.50–0.53 / 0.88–0.92.
*Real DQMC dimer* (`out/dqmc/F3_60k_s1_floor_auto/`): flagged at 18%; W₁
0.330 → 0.327 (MaxEnt 0.777, VAE 0.405); the exact weight is inside the
stated 90% interval in 5 of 7 windows as before, the two misses smaller
(0.008 and 0.016 in weight, from 0.020 and 0.027).  The Holstein cell is not
flagged and its report is unchanged.
*A lower floor still* (`width_floor_test.py ... 16 lines`,
`out/step3/width_floor_16/`; the protocol of (xx), 12 line spectra per
setting).  Dividing the floor by 16 instead of 4 gains little: W₁ ratio
0.962 [0.925, 1.000] at β = 8, noise 1e-4 (0.141 → 0.136; MaxEnt 0.124) and
0.978 [0.947, 1.009] at β = 2 (0.396 → 0.388; MaxEnt 0.323), at three times
the fitting time of the factor 4 (54 s against 18 s and 4 s as trained, 64
samples at β = 8).  The factor stays at 4.  Width is therefore no longer
what limits the line spectra: making the poles sharper in the fit, down to
effectively a line, moves the error by 2–4%.
Reading: the option costs nothing where the spectrum is continuous and is
the default; flagged line spectra now come with intervals close to their
stated level; unflagged line spectra and line spectra at β = 2 remain
outside what this prior represents.  What is left is in the proposals —
where the flow puts lines and how many it draws — and the flow was trained
on no spectrum of sharp lines (its line models are broadened to at least
the floor).  A line token (γ = 0, closed-form kernel) with exact line
spectra in the prior is the candidate remedy; it is a retrain, and whether
it closes the gap at β = 2 is not established by anything measured here.

(xxiii) **Poles pinned at the trained floor start the second fit pinned at
the lowered one; and what pole labels of exact line data would be**
(*measured*, 2026-11-25; `LoweredFloor.recode(follow_within=...)`,
`posterior.FLOOR_FOLLOW`, `out/step3/floor_option/` against
`out/step3/floor_option_keep/`; `scripts/step3/line_label_probe.py`,
`out/step3/line_labels/`).
*Why.*  At β = 2 the positions and weights of the line groups are right
(on four spectra looked at sample by sample: weight of each half of the
spectrum within 0.02, its mean position within 0.1) and the loss is in the
tails: a pole
kept at the trained floor is a Lorentzian of half-width 0.157 there, 10% of
its weight more than 0.5 away, and the second fit of (xxii) left it that
wide because the data are indifferent.  A pole the flow pins at its floor
says "as narrow as I can draw"; in the second fit it now keeps its offset
above the floor instead of its width, so it starts pinned at the lowered
floor and the data widen it if they need to (`FLOOR_FOLLOW = False`
restores (xxii)).  Wider poles are untouched.
*Judge of (xxii) again*, same data and seeds; W₁ on the 24 line spectra per
setting, geometric mean:

| setting | as trained | (xxii) | now | MaxEnt | now / MaxEnt |
|---|---|---|---|---|---|
| β = 8, noise 1e-4 | 0.164 | 0.145 | 0.139 | 0.143 | 0.969 [0.846, 1.110] |
| β = 8, noise 1e-3 | 0.254 | 0.241 | 0.233 | 0.291 | 0.799 [0.705, 0.906] |
| β = 8, noise 1e-2 | 0.545 | 0.539 | 0.532 | 0.684 | 0.778 [0.687, 0.882] |
| β = 2, noise 1e-3 | 0.431 | 0.417 | 0.399 | 0.367 | 1.087 [0.971, 1.217] |
| β = 16, noise 1e-3 | 0.224 | 0.218 | 0.215 | 0.338 | 0.636 [0.551, 0.733] |

On the 49 flagged spectra: 0.930 [0.915, 0.944] of (xxii) (43 better by more
than 2%, 2 worse), 0.823 [0.784, 0.863] of the floor as trained (45 better,
3 worse).  At β = 2 the line spectra are no longer measurably behind MaxEnt.
The window intervals of the flagged spectra, every window counted: samples
as fitted 0.414 / 0.854 (0.350 / 0.708 in (xxii)); as the report states them
0.542 ± 0.041 / 0.915 ± 0.017 (0.519 / 0.860) — at their stated level.
Unflagged line spectra (0.290 / 0.638), lattice spectra (0.501 / 0.893, none
flagged) and the bracket (1540 of 1540 windows) are as in (xxii).  Held-out
prior draws (`cal_F3_60k_s1_rep8_follow`): stated intervals 0.523 / 0.897;
on the 29 flagged the window-weight error is 0.94 ± 0.07 of (xxii)'s and the
intervals are wider (0.76 / 0.99).  Real DQMC dimer: W₁ 0.325 (0.327), 5 of 7
windows, misses 0.008 and 0.012.
*Pole labels of exact line data.*  The flow is taught the exactly
diagonalised models as broadened lines — Lorentzians of the floor's width or
more, data computed from the broadened spectrum — while the lattice models
are taught as exact data with the canonical pole label as target.
`DiscreteSpectrum` now carries what the label protocol reads, and the probe
runs it on the judge's 12 line spectra per β (noise-free data, trained
floor), scoring the label like a continuation next to the flow and MaxEnt at
noise 1e-3:

| β | label | flow | MaxEnt | label reproduces G | there: label / flow / MaxEnt |
|---|---|---|---|---|---|
| 2 | 0.375 | 0.406 | 0.323 | 4 of 12 | 0.161 / 0.320 / 0.255 |
| 8 | 0.171 | 0.236 | 0.280 | 4 of 12 | 0.087 / 0.220 / 0.232 |
| 16 | 0.130 | 0.204 | 0.333 | 2 of 12 | 0.084 / 0.265 / 0.435 |

Where the label reproduces the exact G(τ) (dense sets of lines: the spectra
the report cannot flag) it is two to three times closer to the truth than
the flow's posterior mean; where the floor limits it (isolated sharp lines)
it is still closer at β = 16 and worse at β = 2.  The label is a ceiling —
it sees noise-free data — so this bounds what teaching line spectra the way
lattice spectra are taught could gain; it does not measure it.  That is a
change of the training data and a retrain, with no change of the model.

(xxiv) **Leave-families-out arm: 5% on lattice families never seen, nothing
measurable on line families** (*measured*, 2026-11-25;
`scripts/step3/run_leave_out.sh`, `leave_out_bank.py`,
`leave_out_summary.py`, `out/step3/F3_60k_lo.pt`,
`out/step3/leave_out.{json,png}`).  The recipe of (xix), seed 1, with five
lattice families removed from the label bank (tb_square, tb_honeycomb,
ssh_chain, bcs, falicov_kimball: 3157 of 9417 labels) and three line
families removed from the generator (hubbard_dimer, hubbard_ring4,
holstein_atom); judged on the known-answer set at the five settings.  Per
spectrum and setting, W₁ of the leave-out model over W₁ of the full model
(seed 1), geometric mean with a 95% t interval; the other two seeds of the
full model give the size of a ratio that means nothing:

| | n | leave-out / full | other seed / full | leave-out / MaxEnt | full / MaxEnt |
|---|---|---|---|---|---|
| lattice, never seen | 50 | 1.052 [1.028, 1.078] | 1.006 [0.997, 1.014] | 0.482 [0.390, 0.597] | 0.458 |
| lattice, trained on | 50 | 1.001 [0.979, 1.022] | 0.993 [0.981, 1.005] | 0.308 [0.260, 0.365] | 0.308 |
| lines, never seen | 30 | 1.014 [0.990, 1.039] | 0.981 [0.964, 0.998] | 0.901 [0.818, 0.992] | 0.888 |
| lines, trained on | 30 | 1.017 [0.997, 1.038] | 1.014 [1.000, 1.028] | 0.951 [0.784, 1.154] | 0.935 |

By family the largest are bcs 1.085 [1.011, 1.165], hubbard_dimer 1.073
[1.029, 1.120] and tb_honeycomb 1.055 [1.009, 1.103]; holstein_atom and
hubbard_ring4 are at 0.98 and 0.99.  The leave-out model is below MaxEnt on
40 of the 50 never-seen lattice spectra (the full model on 42).  The real
DQMC dimer through the leave-out model, which never saw a Hubbard dimer:
W₁ 0.331 (full model 0.325, MaxEnt 0.777, VAE 0.405), the exact weight
inside the stated interval in 5 of 7 windows as for the full model
(`out/dqmc/F3_60k_lo/`).
Reading: having seen a lattice family is worth about 5%, an order of
magnitude less than the margin over MaxEnt; the known-answer scores of the
full model are therefore not an artefact of training on the judged
families.  One arm, one seed, eight families withheld at once — not a
family-by-family leave-one-out.

(xxv) **Exact line spectra as training targets: same error, twice as many
line spectra flagged, stated intervals on line spectra 0.39 / 0.75 →
0.49 / 0.86** (*measured*, 2026-11-25, one seed; `scripts/step3/
build_physics_bank.py --base`, `run_lines.sh`, `lines_retrain_summary.py`,
`out/step3/F3L_60k_s1.pt`, `out/step3/lines_retrain.{json,png}`).  The
remedy (xxiii) pointed to, with no change of the model: exact line spectra
enter the label bank the way lattice spectra do — data computed from the
lines in closed form, target the canonical pole label fitted to that data.
2129 of 3840 drawn line spectra have a label that reproduces their G(τ) to
1e-5 and are kept (bank 9417 → 11546); at `--p-smooth 0.45 --p-exact 0.10`
the generator gives about 8% such rows, 35% smooth and lattice labels, 46%
pole mixtures and 11% broadened lines.  Otherwise the recipe of (xix), seed
1, 60k steps (2.4 h; held-out loss 0.173 against 0.170, different mixes).
Judged against `F3_60k_s1` on the same known answers and noise draws, per
spectrum, geometric mean of the W₁ ratio with a 95% t interval:

| | n | retrain / before |
|---|---|---|
| lattice, samples as trained | 100 | 1.005 [0.992, 1.018] |
| lines, samples as trained | 60 | 0.965 [0.940, 0.991] |
| lines, through the report | 120 | 0.969 [0.945, 0.992] |

By family as trained the gains are hubbard_trimer 0.875 [0.771, 0.993],
anderson_cluster 0.942 [0.889, 0.997], hubbard_ring4 0.972 [0.954, 0.990];
tb_chain is at 1.049 [1.000, 1.100].  Through the report, line spectra per
setting (24 each), W₁ before / retrain / MaxEnt and retrain over MaxEnt:
β = 8, noise 1e-4: 0.139 / 0.136 / 0.143, 0.95 [0.86, 1.06]; 1e-3: 0.233 /
0.222 / 0.291, 0.76 [0.67, 0.87]; 1e-2: 0.532 / 0.516 / 0.684, 0.76 [0.66,
0.86]; β = 2: 0.399 / 0.406 / 0.367, 1.11 [1.00, 1.23]; β = 16: 0.215 /
0.199 / 0.338, 0.59 [0.49, 0.70].  So the headroom the labels showed in
(xxiii), a factor of two to three, is not what the retrain delivers: 3%.

What changes is the report.  The retrained flow puts poles at the width
floor where it was shown labels that do, so the narrow-line flag of (xxii)
fires on 97 of the 120 line spectra instead of 49 (20, 20, 20, 15, 22 of 24
per setting against 14, 11, 7, 12, 5), on none of the 100 lattice spectra
for either model, and every spectrum flagged before is flagged still.
Share of windows whose exact weight lies inside the 50% / 90% interval the
report states (± one standard error over spectra):

| line spectra | n | before | retrain |
|---|---|---|---|
| all | 120 | 0.393 ± 0.027 / 0.751 ± 0.025 | 0.486 ± 0.027 / 0.855 ± 0.020 |
| flagged by the retrain only | 48 | 0.259 / 0.658 | 0.461 / 0.902 |
| flagged by both | 49 | 0.542 / 0.915 | 0.560 / 0.904 |
| flagged by neither | 23 | 0.354 / 0.596 | 0.379 / 0.652 |

The line spectra the report still cannot flag are 23 of 120 (19%; 71
before), 11 of them holstein_atom, 6 hubbard_ring4, 9 at β = 2; on those
the intervals are as short as before.  On draws of the retrained model's
own prior (288 truths) the flag fires on 41 (14%), where the stated
intervals are wide (0.72 / 0.99); on the 247 others the central sample
quantiles hold 0.558 / 0.928, the same over-dispersion as (xviii), so this
checkpoint needs its own band table (fitted on the unflagged truths, the
ones it is applied to: `fit_band_calibration.py --unflagged-only`) before
its lattice intervals mean what they say — without one they hold 0.58 /
0.93 on the 100 lattice spectra.  Not done here: that table, a second
seed, the real-data runs with this checkpoint.

(xxvi) **The retrained checkpoint with its band table: intervals at their
stated level on prior draws, on lattice spectra and on flagged line
spectra; the real dimer inside its intervals in 7 of 7 windows**
(*measured*, 2026-11-25; `out/step3/cal_F3L_60k_s1_big/` + `cal_F3L_60k_s1/`,
`F3L_60k_s1.pt.bands.json`, `out/step3/floor_option_F3L_60k_s1_table/`,
`out/dqmc/F3L_60k_s1/`, `out/step3/holstein_F3L_60k_s1/`,
`out/step3/suite_F3L_60k_s1/`).  2304 held-out draws of the retrained
model's own prior (eight repetitions of the design of (xviii), the report at
its defaults).  The narrow-line flag fires on 303 of them (13%; 118 of the
178 exact line spectra, 28 broadened-line, 77 pole-mixture, 80 smooth); the
table, per band of error bar, is fitted on the 2001 others, which are the
reports it is applied to (`fit_band_calibration.py --unflagged-only`).
Levels to quote for 50% / 90%: 0.438 / 0.878 pooled.  Each repetition
scored by a table fitted on the other seven:

| held-out draws, not flagged | 50% | 90% |
|---|---|---|
| all 2001 | 0.500 ± 0.006 | 0.899 ± 0.004 |
| by error-bar band | 0.499–0.501 | 0.890–0.900 |
| by β (not a stratum of the table) | 0.478–0.527 | 0.876–0.920 |
| by repetition | 0.482–0.536 | 0.879–0.913 |

Lowest by β is β = 2 at 0.876 ± 0.012.  By kind (the table does not know
it): pole mixtures 0.473 / 0.886, smooth and lattice labels 0.548 / 0.933,
broadened lines 0.495 / 0.909, and the 60 exact line spectra the report
does not flag 0.25 / 0.66.  On the 303 flagged draws the stated intervals
(both readings, no table) hold 0.71 / 0.97: wide.  Data-fit rank over the
2016 new draws 0.50; by error bar 0.44 below 1e-4, 0.55, 0.56, 0.52.

The known-answer judge of (xxii) again, with the table in place — exact
weight inside the stated 50% / 90% interval:

| | spectra | stated 50% | stated 90% |
|---|---|---|---|
| lattice (never flagged) | 100 | 0.484 ± 0.027 | 0.910 ± 0.012 |
| line spectra, flagged | 97 | 0.511 ± 0.030 | 0.903 ± 0.017 |
| line spectra, not flagged | 23 | 0.342 ± 0.062 | 0.615 ± 0.064 |

Lattice by setting at the 90% level: 0.86 (β = 8, noise 1e-4), 0.94, 0.99
(noise 1e-2), 0.87 (β = 2), 0.89 (β = 16); at the 50% level 0.37, 0.46,
0.72, 0.41, 0.45 — too short at the smallest error bar and at β = 2, too
long at the largest error bar, as for `F3_60k_s1` (0.81 and 0.84 there).
The bracket from the data alone holds in 1540 of 1540 windows.
Real data: the DQMC dimer W₁ 0.319 (`F3_60k_s1` 0.325, MaxEnt 0.777, VAE
0.405), 97% of the weight on poles at the trained floor, so flagged, and
the exact weight inside the stated 90% interval in 7 of 7 windows (5 of 7
before).  The Holstein cell: W₁ to the reference continuation 0.143 (0.149;
MaxEnt 0.107), χ² at 0.98 of target, 179 of 200 samples accepted, no
warning (the all-slots warning of `F3_60k_s1` is gone).  The 14-spectrum
suite: 0.0299 / 0.0638 at noise 1e-4 / 1e-3 against 0.0295 / 0.0627
(1.01 and 1.02 per spectrum; worst single spectrum 1.20).
Through the call a user makes (200 samples; `scripts/figures/
known_answers.py`, `figures/README.md`), W₁ of this model / MaxEnt on the
20 lattice and 12 line spectra of the judge: β = 8, noise 1e-4: 0.040 /
0.172 and 0.124 / 0.124; 1e-3: 0.090 / 0.229 and 0.209 / 0.280; 1e-2:
0.302 / 0.578 and 0.507 / 0.702; β = 2: 0.132 / 0.465 and 0.367 / 0.323;
β = 16: 0.108 / 0.213 and 0.185 / 0.333.

(xxvii) **A second training seed of the retrained recipe gives the same
report** (*measured*, 2026-11-25; `scripts/step3/run_lines.sh "2"`,
`seed_summary.py`, `seed_report_summary.py`, `out/step3/seeds_lines.{json,
png}`, `out/step3/seeds_lines_report.{json,png}`).  `F3L_60k_s2` is the
recipe of (xxv) with only the training seed changed, judged by the same
chain.  Known answers with the samples as trained, W₁ of the posterior
mean, geometric mean, seeds 1 / 2:

| setting | lattice (n = 20) | MaxEnt | lines (n = 12) | MaxEnt |
|---|---|---|---|---|
| β = 8, noise 1e-4 | 0.042 / 0.042 | 0.172 | 0.149 / 0.149 | 0.124 |
| β = 8, noise 1e-3 | 0.089 / 0.089 | 0.229 | 0.227 / 0.227 | 0.280 |
| β = 8, noise 1e-2 | 0.302 / 0.292 | 0.578 | 0.517 / 0.515 | 0.702 |
| β = 2, noise 1e-3 | 0.140 / 0.141 | 0.465 | 0.405 / 0.404 | 0.323 |
| β = 16, noise 1e-3 | 0.111 / 0.111 | 0.213 | 0.196 / 0.197 | 0.333 |

*Through the report* (neither seed carries a band table here, so the
comparison is like for like; 100 lattice and 120 line spectra, the same
noise draws, paired per spectrum): W₁ of seed 2 over seed 1 is 0.995
[0.985, 1.005] on lattice spectra and 0.998 [0.989, 1.007] on line spectra;
a single spectrum differs by a factor 1.03 at the median and 1.19 / 1.24 at
most.  The narrow-line flag fires on 98 of 120 line spectra (seed 1: 97)
and on no lattice spectrum for either; the seeds agree on 115 of the 120
(95 flagged by both, 20 by neither, 3 by seed 2 only, 2 by seed 1 only).
Exact weight inside the stated 50% / 90% interval: flagged line spectra
0.501 ± 0.029 / 0.901 ± 0.017 (seed 1: 0.511 / 0.903); unflagged line
spectra 0.40 / 0.66 on 22 (0.38 / 0.65 on 23); lattice, central quantiles
without a table, 0.576 / 0.923 (0.583 / 0.931).
*Held-out prior.*  Plain sample coverage 0.572 / 0.925 (seed 1: 0.574 /
0.929), data-fit rank 0.47 for both, error of the refined mean 0.0505
(0.0507).  Seed 1's band table applied unchanged to the 243 unflagged of
seed 2's 288 held-out draws (`fit_band_calibration.py
out/step3/cal_F3L_60k_s2 out/step3/F3L_60k_s1.pt --evaluate
--unflagged-only`): 0.500 ± 0.018 / 0.908 ± 0.010 at nominal 0.50 / 0.90
(plain quantiles on the same draws 0.553 / 0.919); over the ten strata rms
z 1.28, largest 2.48 (β = 8 at the 50% level, 0.410 ± 0.036).
Reading: what (xxv) and (xxvi) report belongs to the recipe and not to one
training run, including which line spectra go unflagged — 20 of the 22–23
are the same spectra under both seeds.  Seed 1 stays the candidate and its
table serves either seed.

(xxviii) **Known answers at the edges of the trained range: holds in β and
Δτ, not on line spectra at error bars of 1e-5** (*measured*, 2026-11-25;
`scripts/step3/run_edges.sh`, `edges_summary.py`,
`out/step3/edges_F3L_60k_s1/edges.{json,png}`).  The report of `F3L_60k_s1`
with its band table, at its defaults, on 20 exact lattice and 24 exact line
spectra per setting (`floor_option_judge.py` with `JUDGE_DTAU`), MaxEnt on
the same data.  W₁ geometric means; ratio with a paired 95% t interval and
the number of spectra on which the report is the lower; exact window weights
inside the stated 50% / 90% intervals:

| setting (τ points) | lattice: report / MaxEnt | ratio | lines: report / MaxEnt | ratio | lattice intervals | flagged-line intervals |
|---|---|---|---|---|---|---|
| β = 1, noise 1e-2, Δτ = 0.1 (11) | 0.233 / 1.139 | 0.20 [0.13, 0.31], 19 of 20 | 0.570 / 0.775 | 0.74 [0.62, 0.87], 19 of 24 | 0.67 / 0.98 | 0.60 / 0.92 |
| β = 1, noise 1e-3, Δτ = 0.05 (21) | 0.087 / 0.957 | 0.09 [0.07, 0.12], 20 of 20 | 0.386 / 0.417 | 0.93 [0.85, 1.00], 18 of 24 | 0.55 / 0.87 | 0.56 / 0.93 |
| β = 8, noise 1e-3, Δτ = 0.02 (401) | 0.078 / 0.314 | 0.25 [0.19, 0.33], 20 of 20 | 0.194 / 0.434 | 0.45 [0.37, 0.54], 24 of 24 | 0.34 / 0.94 | 0.54 / 0.90 |
| β = 8, noise 1e-3, Δτ = 0.5 (17) | 0.198 / 0.345 | 0.57 [0.45, 0.73], 18 of 20 | 0.342 / 0.375 | 0.91 [0.76, 1.10], 12 of 24 | 0.41 / 0.93 | 0.49 / 0.87 |
| β = 8, noise 1e-5, Δτ = 0.125 (65) | 0.019 / 0.151 | 0.12 [0.08, 0.19], 20 of 20 | 0.105 / 0.068 | **1.56 [1.30, 1.87]**, 2 of 24 | 0.39 / **0.79** | 0.52 / 0.86 |
| β = 20, noise 1e-3, Δτ = 0.125 (161) | 0.067 / 0.239 | 0.28 [0.21, 0.37], 20 of 20 | 0.175 / 0.387 | 0.45 [0.36, 0.56], 24 of 24 | 0.59 / 0.97 | 0.53 / 0.89 |
| β = 20, noise 1e-5, Δτ = 0.05 (401) | 0.014 / 0.100 | 0.14 [0.09, 0.20], 20 of 20 | 0.074 / 0.082 | 0.91 [0.76, 1.08], 16 of 24 | 0.51 / **0.82** | 0.45 / 0.87 |

*What holds.*  Lattice spectra are below MaxEnt at every edge, by a factor
1.7 to 11.  Line spectra are ahead at β = 20 and at Δτ = 0.02, and level at
β = 1 with noise 1e-3, at Δτ = 0.5 and at β = 20 with noise 1e-5.  The
narrow-line flag fires on 20–22 of the 24 line spectra at every setting and
on one lattice spectrum in 140 (β = 1, noise 1e-2); the intervals stated
for flagged line spectra hold 0.45–0.60 / 0.86–0.93.  Half the samples or
more are accepted on every spectrum except on line spectra at noise 1e-5.
*What does not.*  (a) Line spectra at β = 8, noise 1e-5: MaxEnt is the
lower on 22 of 24, by a factor 1.56, and fewer than half of the samples
reach the data on 11 (as few as 9%; at β = 20 on 12, as few as 6%, with the
error level with MaxEnt's).  The report says so on each of them (the
acceptance warning, and "a method without a width floor (MaxEnt) may be
sharper here" where the weight still sits at the lowered floor: 17 of the
21 flagged at β = 8).
(b) Lattice intervals at noise 1e-5 are short at the 90% level (0.79 ± 0.04
at β = 8, 0.82 ± 0.03 at β = 20; 0.86 at noise 1e-4 in (xxvi)), and the
50% interval ranges from 0.34 to 0.67 over the seven settings (0.49 on
average; ±0.05 each) — the pooled level holds, a single setting's does
not.  The misses at small error bars
are small in weight: at noise 1e-5 the stated 90% interval is 0.007 wide
at the median and the 29 misses in 140 windows are outside it by 0.001 at
the median and 0.005 at most (noise 1e-4: 0.012 wide, 20 misses, 0.0006
and 0.003).  Widening every stated end by 0.0005 of the total weight would
give 0.87 and 0.90 there, and would take held-out prior draws below 1e-4
from 0.91 to 0.96 with plain quantiles; not adopted.  (c) The 20 line
spectra the report does not flag hold 0.29 ± 0.07 / 0.63 ± 0.07 pooled, as
in (xxvi).
*Why line spectra lose at 1e-5* (`floor_depth_probe.py`,
`out/step3/floor_depth_F3L_60k_s1/`).  A pole at a quarter of the trained
floor is still a Lorentzian of half-width 0.01 at β = 8; its tails alone
cost W₁ ≈ (2γ/π) ln(Λ/γ) ≈ 0.04, which is the error of the Hubbard atom
(0.03–0.06 against MaxEnt's 0.01–0.03).  Dividing the floor by 16 instead,
on the 21 flagged spectra: W₁ 0.89 [0.79, 1.00] of the factor 4's, still
1.47 [1.27, 1.71] of MaxEnt's; the weight leaves the floor (still pinned on
1 spectrum, from 17), but the fit converges less often — median 14% of the
samples accepted (55%), under half on 15 spectra (10) — at seven times the
fitting time, and the stated 90% interval drops to 0.79.  A lower floor is
therefore not the remedy, and the factor stays at 4.  What would be: poles
of zero width as a component of their own (γ = 0 has a closed form, no
quadrature) and a fit that reaches the data from the flow's proposals at
this precision.  Not built.
*The bracket from the data alone had an assumption, now removed*
(`scripts/step3/bracket_check.py`, `out/step3/bracket_check_F3L_60k_s1/`).
The linear programs ran on the quadrature, |ω| ≤ 20, so a spectrum with
weight beyond it was excluded by construction.  Two consequences in these
seven settings.  (i) One miss in the 2029 windows that had a bracket: a
triangular-lattice spectrum with a Lorentzian lifetime η = 2.3 at β = 1,
7% of whose weight lies beyond |ω| = 20; the exact weight of [−0.5, 0.5)
was 0.055, the bracket [0, 0.051].  (ii) At β = 20, noise 1e-5 the programs
had no solution for 127 of 308 windows — 18 of the 20 lattice spectra,
whose lifetimes leave 0.1–0.4% of the weight beyond the grid, which is
enough at that precision — and the report printed no range.
`posterior.prior_free_bounds` now also admits weight on log-spaced
frequencies out to 2·10⁵ and at ±∞ (where it reaches only G(0) or G(β)).
Recomputed for all 44 spectra of five settings (β = 1 and 2 at noise 1e-3,
β = 8 at 1e-3 and 1e-5, β = 20 at 1e-5): 1539 of 1540 windows have a
bracket and every one holds the exact weight; every stored bracket lies
inside its new one; the mean width grows by 0.0–0.4%, and by 2.8% at β = 1,
where the bracket that missed becomes [0, 0.291].  The one window without:
a program at β = 20, noise 1e-5 that the solver had not finished after ten
minutes (the others take four seconds).  A program is now given 30 seconds
(`BOUNDS_TIME_LIMIT`), and a window without a bracket is printed as "not
computed", with a warning, instead of holding the report up.  Tests: a
line at ω = 30, for which the old programs had no solution at all, and the
not-computed path (`tests/test_posterior.py`).
Reading: inside β = 1–20 and Δτ = 0.02–0.5 at error bars of 1e-3 and above
the report is as good at the edges as in the middle.  Error bars of 1e-5
are inside the trained range and the report runs, but on spectra made of a
few sharp lines MaxEnt is the better tool there, and the report's intervals
on continuous spectra are about ten points short.

(xxix) **Two more real DQMC runs with known answers: a four-site ring and a
hot dimer** (*measured*, 2026-11-25; `scripts/dqmc/hubbard_ring.jl`,
`scripts/dqmc/judge_dimer.py` (now also rings, and the exact weight of every
window against the stated intervals), `out/dqmc/F3L_60k_s1/ring4_judge.*`,
`out/dqmc/F3L_60k_s1_b2/dimer_judge.*`; SmoQyDQMC 2.0.11, half filling,
U = 4t, Δτ = 0.05, 400 bins of 50, under a minute each).  The report of
`F3L_60k_s1` with its table, 200 samples.

| run | lines | rel. error bar | χ² of the exact G / target | W₁ report | VAE | MaxEnt | inside stated 50% / 90% | inside the data-alone bracket |
|---|---|---|---|---|---|---|---|---|
| ring of 4 sites, β = 8 | 20 | 1.9e-3 | 1.09 | **0.320** | 0.513 | 0.657 | 3 / 4 of 7 | 7 of 7 |
| dimer, β = 2 | 8 | 3.9e-3 | 1.60 | 0.413 | 0.344 | **0.350** | 6 / 7 of 7 | 7 of 7 |
| dimer, β = 8 ((xxvi)) | 4 | 1.1e-3 | 1.34 | **0.319** | 0.405 | 0.777 | — / 7 of 7 | 7 of 7 |

*The ring* is the case (xxii) could not flag, on real data: 20 lines read
as two broad features by every method, half of MaxEnt's error, all 200
samples accepted, no warning — and the exact weight outside the stated 90%
interval in three windows, by 0.054 in [−1.5, −0.5) (exact 0.222, stated
0.063–0.168), 0.019 and 0.010.  The line at −1.35 with weight 0.18 sits
0.15 from a window edge; the samples spread it across the edge and agree
with each other about it.  The posterior spans 36% of the data-alone
bracket per window, and the bracket holds.
*The hot dimer* is the β = 2 case of (xx): MaxEnt ahead by 15%, the flag
fires (all weight at the trained floor, 59% still at the lowered one), the
report says a method without a width floor may be sharper, and its
intervals — both readings, 74% of the bracket — hold in 7 of 7.  The
measured G(τ) sits 1.6× further from the exact one than the covariance
allows (rms z 1.11, a slope in τ): at this error bar the Trotter error of
Δτ = 0.05 is visible.
Reading: on real data the synthetic judges predicted both outcomes.  Three
runs with known answers now, two below MaxEnt by a factor two and one
behind by 15%; intervals honest where the report flags lines, and too
narrow, without a warning, on the dense line spectrum.

(xxx) **A statement the user can make, "the spectrum is discrete": honest
intervals on the line spectra the report cannot flag** (*measured*,
2026-11-25; `continue_posterior(discrete=True)`, `poleflow continue
--discrete`, `scripts/step3/discrete_rules.py`, `discrete_option_judge.py`,
`out/step3/discrete_rules_F3L_60k_s1/`,
`out/step3/discrete_option_F3L_60k_s1/`, `scripts/dqmc/windows_figure.py`).
The defect of (xxii), (xxvi) and (xxix): many close lines look like a
continuous band in the data, the prior holds far more bands than dense line
sets, every sample fits, the samples agree, and the exact weight of a
window with a strong line near its edge falls outside the stated interval
with nothing to flag.  No property of the samples separates these spectra
(training on exact lines doubled the flagged share, (xxv); a fifth stayed).
What the data cannot tell the user often can: an atom, a molecule and a
finite cluster have discrete spectra.
*The reading.*  With the statement the fit is unchanged and the window
intervals span two readings of every pole: as fitted, and as one sharp line
somewhere within one half-width of its centre (uniform, 16 draws per
sample), so that a pole straddling a window edge puts all of its weight on
one side.  The second reading is not checked against the data, so its
interval is cut to the range the data alone allow.  The band table is not
applied.
*How it was chosen* (`discrete_rules.py`; the fitted poles of 264 exact
line spectra stored, 18 readings scored offline without refitting): line
positions from the pole's own Lorentzian, uniform within two half-widths or
within one; one, two or three lines per pole.  On the five settings of the
known-answer judge the Lorentzian placement over-covers at twice the width
(unflagged line spectra 0.71 / 1.00, 90% interval 0.28 wide; in the gap of
a Hubbard spectrum it states more weight than the data allow); uniform
within one half-width holds 0.63 / 0.95 at 0.20, and two or three lines per
pole 0.61 / 0.94 and 0.60 / 0.93 at 0.18 and 0.17.  One line within one
half-width was taken: nothing in it is tuned beyond that choice.
*Through the shipped call* (the six edge-of-range settings of (xxviii) took
no part in the choice), exact weight inside the stated 50% / 90% interval:

| line spectra | n | without | with the statement | 90% width | share of the data-alone range |
|---|---|---|---|---|---|
| not flagged, five settings | 23 | 0.34 / 0.62 | 0.67 ± 0.05 / 0.95 ± 0.02 | 0.072 → 0.186 | 0.24 → 0.55 |
| not flagged, held-out settings | 18 | 0.29 / 0.61 | 0.70 ± 0.06 / 0.94 ± 0.03 | 0.052 → 0.206 | 0.20 → 0.61 |
| flagged, five settings | 97 | 0.51 / 0.90 | 0.69 / 0.92 | 0.068 → 0.073 | 0.53 → 0.58 |
| flagged, held-out settings | 126 | 0.54 / 0.90 | 0.69 / 0.94 | 0.101 → 0.119 | 0.58 → 0.66 |
| all | 264 | 0.50 / 0.85 | 0.69 ± 0.02 / 0.93 ± 0.01 | 0.076 → 0.105 | 0.49 → 0.62 |

By setting the 90% interval holds 0.90–0.96 with the statement at all
eleven (0.67–0.91 without; β = 2: 0.67 → 0.92).  The 50% interval is
conservative (0.69).  A spectrum the report already flags changes little.
*A wrong statement* (20 exact lattice spectra, β = 8, noise 1e-3): 0.91 /
1.00 with intervals ten times wider than needed (0.019 → 0.184, 74% of the
data-alone range).  It is a statement about the system, not a safe default.
*Real DQMC* ((xxix); `out/dqmc/F3L_60k_s1_discrete/`,
`F3L_60k_s1_b2_discrete/`): the ring of four sites 4 → 7 of 7 windows
inside the stated 90% interval (3 → 5 at 50%), the intervals at 64% of the
data-alone range (36%); the dimer at β = 8 and at β = 2, both flagged
already, 7 of 7 with and without.
Reading: the weak spot is closed for the user who knows the system is
finite, and it is the only case in which it arises in the judges — every
unflagged failure is an exactly diagonalised cluster.  Left open: a dense
line spectrum the user does not know to be one.

(xxxi) **Zero-width lines in the fit: sharp lines at error bars of 1e-5 no
longer lose to MaxEnt.  Fitted when the data ask for them or the spectrum is
stated to be discrete** (*measured*, 2026-11-27; `physics/poles.py`,
`physics/forward.py`, `models/flow.py`, `posterior.py`,
`scripts/step3/line_fit_judge.py`, `run_line_fit.sh`,
`line_fit_prior_check.py`, `out/step3/line_fit_F3L_60k_s1/`,
`out/step3/line_fit_always_F3L_60k_s1/`).  The defect of (xxviii): at β = 8
and error bars of 1e-5 the report lost to MaxEnt on exact line spectra by
1.56 [1.30, 1.87], with under half the samples accepted on 11 of 24, and a
lower width floor did not help.
*Cause.*  A Lorentzian has tails.  Against a line of the same weight its
cumulative weight differs by W₁ = (2γ/π)(1 + ln(Ω/γ)) per unit weight (Ω
the frequency range): 0.056 at a quarter of the floor at β = 8.  That is the
whole reported error of a Hubbard atom there (0.042 with 0.75 of the weight
at the floor; MaxEnt 0.023), at any error bar.  At error bars of 1e-5 the
data see the tails as well: the fit surrounds each line with further poles
and dispersive residues that cancel them (5 to 11 poles for the atom's two
lines), and half the samples fail.
*The line.*  A pole with γ = 0 is now a zero-width line, a·δ(ω − ε) with
b = 0.  Its transform is a·K(x, ε), exact, with ∂K/∂ε = K·[f(ε) − x]
(`PoleGreens.forward`, `.jacobian`); `cumulative_from_poles` counts it as a
step, `line_density` deposits it on a grid, and `PoleSet.spectral` leaves it
out.  In the flow's coordinates a token marked as a line has a position and
a weight and nothing else (`PoleCoords.decode(lines=)`,
`refine_samples(lines=)`), and a birth borrowed from a line is a line.
*The fit* (`continue_posterior`, when narrow lines are flagged and the rule
below says so).  Same proposals, same redraws of the data.  The poles the
flow pinned at its floor (within 1.25 floors) are lines; the others live in
the lowered-floor coordinates of (xxii); float64 throughout.  After the fit
and its births, a pole the fit has narrowed below the trained floor is tried
as a line too (twice at most; kept when the sample then fits, or fits
better).  A sample has *settled* when it fits and holds no pole narrower
than the trained floor that is not a line.  If a quarter of the proposals
settle, the others start again from one that did (its poles, and which of
them are lines) against their own redraw, and that is the report; otherwise
the lowered floor is fitted as before, with the settled line fits kept
sample by sample.  Window intervals of a report with lines are not stated
more narrowly than the relative error bar of the data: samples made of lines
agree exactly on a window that holds none.  The band: its quantiles are
those of the rest of the spectrum (a line has no height), `band["lines"]` is
the mean weight of the lines per grid node, and the mean includes it.
On the Hubbard atom at 1e-5: both lines to four decimals in position and
weight, W₁ 0.0417 → 0.0013.
*When to fit them.*  Built first to fit lines whenever they fit ("always";
12 settings × 44 spectra, the noise and seeds of (xxii) and (xxviii)):
flagged line spectra (245) W₁ over MaxEnt 0.77 [0.72, 0.82] → 0.52 [0.47,
0.56], lower than MaxEnt on 183 → 219, stated intervals 0.52 / 0.90 → 0.76 /
0.95 at a narrower 90% width (0.073 → 0.057), every setting better or
level.  On held-out draws of the prior that the report flags (41 of 288,
`line_fit_prior_check.py`) it cuts both ways: on exact line spectra (21) the
error of the mean window weights is 0.70 [0.49, 1.02] of before; on the
others (20: pole mixtures whose narrowest pole sits at the prior's minimum
width, and band edges at β ≤ 2) 1.32 [1.06, 1.64] — and the one lattice
spectrum of 240 that is flagged (hypercubic, β = 1, noise 1e-2) goes from
W₁ 0.100 to 0.226.  Nothing the report has tells the two kinds apart at
those error bars: the flow pins its poles the same way for both (share of
the weight within 1.08 floors; height of a pinned pole over the background
of the wide ones: no separation), and both readings fit the data.  Drawing
sharp lines into a continuous spectrum is the worse mistake of the two.
*The rule shipped* (`posterior.PEAKS_FIT_BELOW`): lines are fitted (a) when
the fit at the trained floor reaches the data for fewer than half the
samples — the data themselves ask for something narrower — or (b) when the
user states that the spectrum is discrete (`discrete=True`, `--discrete`).
Otherwise the report is the one of (xxii)–(xxx), to the digit.
*Judged as shipped* (same spectra, noise and seeds, all twelve settings;
with the statement the range the data alone allow is computed as well,
except at β = 20 with error bars of 1e-5, where it takes minutes per
spectrum and the discrete reading was left uncut):

| line spectra | n | W₁ / MaxEnt | lower than MaxEnt | inside stated 50% / 90% | 90% width | fitted with lines | under half the samples fit |
|---|---|---|---|---|---|---|---|
| flagged, before | 245 | 0.77 [0.72, 0.82] | 183 | 0.52 / 0.90 | 0.073 | 0 | 22 |
| flagged, at the defaults | 245 | 0.68 [0.63, 0.73] | 196 | 0.55 ± 0.02 / 0.90 ± 0.01 | 0.067 | 27 | 2 |
| flagged, stated to be discrete | 245 | 0.52 [0.47, 0.56] | 219 | 0.80 ± 0.01 / 0.96 ± 0.01 | 0.042 | 245 | 1 |
| not flagged, before and at the defaults | 43 | 0.94 [0.85, 1.05] | 18 | 0.32 / 0.62 | 0.061 | 0 | 1 |
| not flagged, stated to be discrete | 43 | 0.94 [0.85, 1.05] | 18 | 0.69 ± 0.04 / 0.95 ± 0.01 | 0.193 | 0 | 1 |
| all, before | 288 | 0.79 [0.75, 0.84] | 201 | 0.49 / 0.85 | 0.069 | 0 | 23 |
| all, at the defaults | 288 | 0.71 [0.67, 0.76] | 214 | 0.51 / 0.86 | 0.065 | 27 | 3 |
| all, stated to be discrete | 288 | 0.56 [0.52, 0.61] | 237 | 0.78 ± 0.01 / 0.96 ± 0.01 | 0.051 | 245 | 2 |

With the statement the intervals of the flagged spectra are 0.6 of their
earlier width and hold more often (the 50% interval is conservative); the
spectra the report does not flag keep the reading of (xxx).  By setting the
90% interval holds 0.92–0.98 with the statement.  The 240 lattice spectra
are unchanged at the defaults (0.49 / 0.90, none fitted with lines).  On
the 288 held-out draws of the prior the rule fits lines on none (peaks of
the minimum width fit at least half the samples of all 41 flagged ones):
every sample is the one of before.
At the defaults lines are fitted at the two settings with error bars of
1e-5 and almost nowhere else (15 of 21 flagged spectra at β = 8, 11 of 22
at β = 20, one at β = 8 with 1e-4, none at the other nine): β = 8, 1e-5:
1.56 [1.30, 1.87] → 0.64 [0.45, 0.92] (W₁ 0.105 → 0.043 against MaxEnt's
0.068), lower than MaxEnt on 2 → 14 of 24, under half the samples accepted
on 10 → 0 of the flagged (median accepted 0.55 → 0.98); β = 20, 1e-5: 0.91
[0.76, 1.08] → 0.63 [0.43, 0.92], under half accepted on 12 → 2.  Every
spectrum fitted without lines is unchanged (501 of 501 within 1%).
With the statement, by family: Hubbard atoms 0.67 → 0.27 of MaxEnt's error,
dimers 0.79 → 0.46, Anderson clusters 0.84 → 0.54, trimers 0.72 → 0.63, the
four-site ring 0.81 → 0.70, Holstein atoms 0.88 → 0.90; by setting ahead of
MaxEnt at eleven and level at β = 2 (1.11 [1.00, 1.23] → 0.89 [0.75,
1.06]); β = 8 with 1e-4: 0.95 → 0.55 [0.42, 0.71]; β = 20 with 1e-5: 0.91 →
0.34 [0.20, 0.59].
*Where one line is not enough.*  Lines the data cannot separate: the trimer
at U = 0.48 has four lines within ±0.18 of ω = −3.42; with the statement,
at 1e-5, every sample puts one line at their centroid and a small satellite
beside it, and W₁ goes from 0.044 to 0.073 (MaxEnt 0.038).  With the
statement the error rose by more than 5% on 25 of 245 flagged line spectra,
most of them at β = 1.
*Real DQMC* ((xxix)): peaks of the minimum width fit both dimers (200 and
196 of 200 samples), so at the defaults their reports are unchanged.  With
the statement: dimer at β = 8 W₁ 0.319 → 0.291 (MaxEnt 0.777) and 7 → 5 of
7 windows inside the stated 90% interval — the upper satellite (0.073 of
the weight) and its neighbour, by 0.010 and 0.008; the exact G(τ) itself
misses these bins at 1.34 times the χ² of a perfect fit (Trotter error) —
dimer at β = 2 0.413 → 0.342 (MaxEnt 0.350, VAE 0.344), 7 of 7;
the ring is not flagged and is unchanged.
*Ruled out on the way*: single precision (the lattice spectra at 1e-5
fitted in float64: same error, same coverage 0.39 / 0.79).
*Cost*: none to speak of.  A 200-sample report on a flagged line spectrum
at β = 8 with error bars of 1e-5 takes 104–120 s with lines against 96–109 s
before (three spectra, four threads): the line fit replaces the fit at the
lowered floor, and its quadrature is done for the poles that are not lines
only (`PoleGreens.jacobian(active=)`; the results are the same to six
digits on the 15 spectra rerun).
Tests: lines in the forward map against exact values and central
differences, in the coordinates and the fit (two lines at 1e-5 recovered to
2e-3; the same proposals as Lorentzians cannot reach the data), and through
the report (the rule, the statement, the band, save and plot).
Reading: the error-bar-1e-5 defect is closed where it arose, and a user who
knows the system is finite gets lines at every error bar.  Left open: lines
the data cannot separate (a width the data choose would serve them better
than one line), and the flagged spectrum that is not stated to be discrete
at error bars the data cannot decide — reported as before.

(xxxii) **Stated intervals cut to the possible range; a warning for time
grids outside the trained range** (*measured*, 2026-11-27; `posterior.py`,
`scripts/step3/interval_cut_recount.py`,
`out/step3/interval_cut_F3L_60k_s1/`).  The defect: on the DQMC dimer the
report stated intervals with negative lower ends (−0.034) and upper ends
beyond the range the data alone allow (0.526 against 0.504).  A pole with an
asymmetric residue dips below zero in its tail, and the sharp-line readings
of the narrow poles are not fitted.  The stated interval of a window is now
cut to [max(lower end of the data-alone range, 0), upper end of that range];
an interval wholly outside the range is left as it is and warned about, as
before.
*Recount on stored judge rows* (the cut applied to the stored intervals, no
model run; 15,092 windows of the line-fit, table, edge and discrete-statement
judges): lattice spectra unchanged (0.49 / 0.90, widths 0.2–0.5% narrower);
line spectra 0.48–0.50 → 0.56–0.57 at the 50% level and 0.80–0.86 →
0.82–0.86 at the 90% level, 90% widths 8–10% narrower; through the line-fit
judge 0.65 / 0.91 → 0.68 / 0.91, widths 5% narrower.  The gain at the 50%
level is windows with no line in them, whose interval lay just below zero
and now starts at zero.  One window lost in 15,092: the lattice spectrum at
β = 1 whose stored data-alone range had the support assumption removed in
(xxviii).  The coverage numbers quoted in (xxvi)–(xxxi)
are from before the cut.
*Time grid*: the report warns when the grid has more slices than the
checkpoint was trained on (401) or Δτ is outside its range.  One check, not a
judged setting: a semicircle band at β = 16, error bar 1e-3, on 801 slices
(Δτ = 0.02): exact weight inside the stated 90% interval in 7 of 7 windows;
on 321 slices 6 of 7, the miss by 0.001.
*Also*: checkpoints are read with `weights_only=True` (all 24 checkpoints
under `out/` load that way).

(xxxiii) **Bands of many lines: the default intervals are too narrow up to
about 250 lines, and the sharp window edges are only part of it**
(*measured*, 2026-11-27; `scripts/step3/line_density_judge.py`,
`run_line_density.sh`, `out/step3/line_density_F3L_60k_s1/`,
`out/step3/line_density_soft_F3L_60k_s1/`).  The question left by (xxii) and
(xxx): the report cannot flag many close lines, so how many lines does it
take before it can treat them as a continuous band?  Truths: N lines at
random positions under a semicircle of width 3 to 6, weights scattered around
the envelope (gamma-distributed, relative spread 0.7), N from 4 to 512, 12
spectra each, so that N → ∞ is a spectrum of the training prior.  Continued
at the defaults and with `discrete=True`, 64 samples, three settings.
*At β = 8* (error bars 1e-3 and 1e-4): the report flags narrow lines on
50–75% of the spectra at N = 4, on 33–58% at N = 8 and on none from N = 16
(1e-4: 8%).  From N = 16 to 256 the stated intervals hold the exact window
weight 0.35 / 0.75 of the time (840 windows; 0.40 / 0.76 at 1e-3, 0.31 /
0.73 at 1e-4), and they reach 0.57 / 0.90 and 0.44 / 0.86 only at N = 512
(mean spacing 0.02 π/β).  Nothing in the report signals it: the samples fit
(χ² 0.97, all accepted), they use 8 poles (lattice spectra use 10), and at
1e-3 a warning is printed on 6 of 60 spectra.  The 90% intervals narrow from
0.06 at N = 16 to 0.03 at N ≥ 128, the width they have on lattice spectra.
With the statement: 0.81 / 0.99 at 4.1 times the width, so the statement is
safe here and wider than needed.  The range the data alone allow held the
exact weight in 1344 of 1344 windows.
*At β = 2*: every spectrum is flagged at every N, 512 included, and the
intervals are conservative (0.76 / 0.98 from N = 16).
*Is it the sharp edge of the windows?*  Partly.  The stored samples of the
β = 8, 1e-3 runs rescored on windows whose edges are smoothed over a width s
(the weight in the sharp window of the spectrum broadened by a Lorentzian of
half-width s): N = 16 to 256, sharp edge 0.32 / 0.76; s = 0.25 π/β 0.37 /
0.86; s = π/β 0.45 / 0.88.  Lattice spectra on the same windows: 0.46 / 0.94
sharp, 0.39 / 0.91 at π/β.  So smoothing the edges at the resolution brings
the 90% level close and leaves the 50% level short.
Reading: this is not a property of lines.  A band of 16 to 256 random lines
is, for the data, a continuous band with more independent structure than
anything the model was trained on (12 poles, smooth bands), and the
posterior under that prior is too narrow for it.  The defect is wider than
"the line spectra the report does not flag": it covers any spectrum with many
features that the data do not resolve — the local spectrum of a small
lattice, a cluster, a disordered system — and the report gives no sign.
What holds in every case is the range the data alone allow, and, at 4 times
the width, the intervals with the statement.  Not fixed.  The remedies are a
decision about what the report states by default (the next entry on this is
owed): the user's knowledge that the spectrum is smooth is information the
data do not contain.

(xxxiv) **Input formats: bins that stop at β − Δτ are read, malformed files
are refused with the reason** (2026-11-27; `data/real.py`, `cli.py`,
`tests/test_inputs.py`).  Six versions of the dimer bins were given to
`poleflow continue` as a user might have them.  Before: a file that stops at
β − Δτ (the convention of many codes) was refused; a spin-summed G and a
transposed file were refused with a message about the sign; a NaN crashed
with a traceback; 8 bins gave a report that said "100% accepted" and "NO
sample fits" at once.  Now: the missing endpoint is appended as
G(β) = 1 − G(0) in every bin, which is exact for a fermionic single-particle
G and is what SmoQyDQMC writes (the report on the shortened dimer file equals
the report on the full file); the convention is decided from the data (the
step to G(β) continues the curve, or the sum rule already holds), refused
when neither, and can be stated with `--endpoint`; the three malformed files
are refused with what is wrong.  The report on very few bins is not fixed
yet (the bin-count judge on the DQMC runs is running).  Not done: a warning
for correlated bins (`autocorrelation_report` exists and the report does not
call it).

(xxxv) **Few bins on the real DQMC runs: the intervals fail at β = 8, and on
the dimer the cause is in the bins** (*measured*, 2026-11-27;
`scripts/dqmc/bin_count_judge.py`, `run_bin_count.sh`,
`out/dqmc/bin_count_F3L_60k_s1/`).  Every judge so far used 400 bins or
synthetic noise.  Here the three DQMC runs with known answers are continued
from subsets of 25, 50, 100 and 200 consecutive bins (six subsets each) and
from all 400, at the defaults and with `discrete=True`, 200 samples, and the
stated intervals are scored against the exact window weights (42 windows per
count).
*Dimer at β = 2*: holds at every count (0.55 / 0.95 at 25 bins, 0.74–0.81 /
1.00 from 50; conservative).
*Dimer at β = 8*: 0.40 / 0.62 at 25 bins, 0.52 / 0.74 at 50, 0.48 / 0.67 at
100, 0.43 / 0.57 at 200, and 7 of 7 windows with all 400; with the statement
0.45 / 0.71, 0.50 / 0.71, 0.48 / 0.64, 0.48 / 0.60 and 5 of 7.  The 90%
intervals are as wide at 25 bins as at 400 (0.05).
*Ring of four sites*: at the defaults 0.24–0.31 / 0.55–0.74 at every count
(the defect of (xxxiii)); with the statement 0.33 / 0.79 at 25 bins, 0.40 /
0.74 at 50, 0.43 / 0.88 at 100, 0.48 / 0.95 at 200, 7 of 7 at 400.
*Why the dimer fails*: the exact G(τ) itself does not fit the subsets within
their error bars.  Its χ² against a subset, over the value of a perfect fit:
2.2 to 23.6 at 25 bins, 1.1 to 4.3 at 50, 1.5 to 2.9 at 200, 1.34 at 400
(the dimer at β = 2: 0.9 to 2.6 at every count but one subset; the ring: 0.9
to 2.7 with two subsets at 6 and 10).  The bins are far from Gaussian: at
τ = β/2 the means of blocks of 25 bins differ from the mean of all 400 by 6.2
of the block's own error bars (rms; largest 15), against 0.7 on the dimer at
β = 2 and 1.8 on the ring, while the autocorrelation of the bins is nothing
(statistical inefficiency 1.01; ring 1.37).  Rare bins carry the mean, so an
error bar taken from few bins is far too small, and no method can be right
on those data as given.
*The range the data alone allow* could not be computed for 14 of 42 windows
at 25 bins and 21 of 42 at 50, on the dimer at β = 8 and on the ring alike
(on the ring 7 of 42 at 100 as well; never on the dimer at β = 2, which has
41 time slices): no non-negative spectrum has every whitened residual within
3.5 error bars.  With fewer bins than time slices that is a matter of the
covariance estimate as much as of the bins.  Where it was computed it held
the exact weight in every window.
Reading: two different things.  (a) The report has no check of the bins: it
should say when blocks of bins disagree beyond their error bars, and when no
non-negative spectrum fits (today that reads "not computed").  (b) On the
ring, where the bins are sound, the intervals with the statement are short
at 25 to 100 bins (0.74–0.88 at the 90% level), so the report is also not
calibrated at the larger error bars of few bins on line spectra.  Neither is
fixed.  The 400-bin results of (xxvi) and (xxix) stand, and the dimer's 7 of
7 at β = 8 should be read with its 1.34.
Since (xlv) the misfit of the exact G and the box of the range are measured
on bins held out of the covariance estimate; the table there replaces the
numbers above.

(xxxvi) **The basic spectra through the report: Lorentzians, Gaussians and
pole sets; and the comparison with MaxEnt on a measure that does not count
tails** (*measured*, 2026-11-27; `scripts/step3/basic_spectra_judge.py`,
`run_basic_spectra.sh`, `out/step3/basic_spectra_F3L_60k_s1/`).  One, two
and three Lorentzians (half-widths 0.2 to 1), one, two and three Gaussians
(σ 0.25 to 1), and pole sets of 3 to 8 poles with complex residues;
positions, widths and weights at random, 10 spectra per family, four
settings (β = 8 at error bars 1e-3 and 1e-4, β = 2 and 16 at 1e-3), 64
samples, the report at its defaults, MaxEnt on the same data, exact window
weights in closed form.
*Two measures.*  The cumulative-weight error W₁ counts weight by how far it
is misplaced and is dominated by tails.  The pole model has the tail of a
Lorentzian built in; MaxEnt with a flat default model on |ω| ≤ 15 does not,
and scores about 0.5 on every Lorentzian whatever its peak looks like.  The
second measure is the mean error of the weight in the seven windows (this
model: the mean over its samples).
*Lorentzians*: W₁ 0.005–0.13 against MaxEnt's 0.48–0.57, lower on 120 of
120.  Window weights: 0.0015–0.0185 against 0.0073–0.0246, a factor 1.2 to 6
(β = 8, 1e-3: 0.0034 / 0.0080, 0.0044 / 0.0138, 0.0082 / 0.0130 for one, two
and three).
*Pole sets*: W₁ 0.03–0.12 against 0.39–0.49, lower on 39 of 40; window
weights 0.0040–0.0142 against 0.0072–0.0186, a factor 1.3 to 1.8.
*Gaussians*: at error bars of 1e-3 level with MaxEnt or better (β = 8: W₁
ratio 0.83 [0.61, 1.14], 0.97 [0.66, 1.44], 0.60 [0.45, 0.80] for one, two
and three; β = 16: 0.49, 0.64, 0.38; β = 2: 0.91, 1.07, 0.98; window weights
within 25% of MaxEnt's either way at β = 8 and 2, and 24–42% lower at
β = 16).  At 1e-4, β = 8: MaxEnt is the more
accurate on a single Gaussian by 2.35 [1.88, 2.93] in W₁ and 3 in window
weights (0.0079 against 0.0025), on 10 of 10; on two Gaussians by 1.65
[0.96, 2.81]; three are level.  A Gaussian has no tail, and the model builds
it from poles that have.
*A Gaussian read as lines*: the report flags narrow lines on a single
Gaussian in 5 of 10 at β = 8 (both error bars), 4 of 10 at β = 16 and 10 of
10 at β = 2 (two Gaussians at β = 2: 10 of 10), and prints that the data
favour lines narrower than the model was trained on.  The fit uses its
narrowest poles to make the Gaussian's core; the warning is wrong about the
spectrum.
*Intervals*: over all 1960 windows the stated intervals hold the exact
weight 0.64 / 0.97 of the time (Lorentzians 0.63 / 0.98, Gaussians 0.67 /
0.97, pole sets 0.60 / 0.96; lowest single family 0.87 at the 90% level,
three Lorentzians at β = 2).  Conservative, never short.
*The known-answer judge on the second measure* (the spectra of (xxvi),
MaxEnt recomputed; `known_answers_window_error.json`): lattice spectra,
window-weight error of this model over MaxEnt's 0.47, 0.46, 0.53 at β = 8
(1e-3, 1e-4, 1e-2), 0.55 at β = 16 and 0.80 at β = 2 (W₁: 0.39, 0.24, 0.54,
0.52, 0.30), lower on 16, 18, 15, 14 and 11 of 20.  Line spectra: 0.54,
1.26, 0.49, 0.38 and 1.31 (W₁: 0.76, 0.95, 0.76, 0.59, 1.11).  So on lattice
spectra the model has about half of MaxEnt's error at β = 8 and 16 on either
measure, and at β = 2 the factor 3 in W₁ is mostly tails: on window weights
it is 1.25, lower on 11 of 20.  The W₁ ratios quoted in (xix)–(xxxi) should
be read with this.

(xxxvii) **Leave-families-out and a third seed for the recipe with exact
line spectra as targets: both gates pass** (*measured*, 2026-11-27;
`scripts/step3/run_leave_out_lines.sh`, `leave_out_bank.py`,
`leave_out_summary.py`, `seed_report_summary.py`,
`out/step3/leave_out_F3L.{json,png}`,
`out/step3/seeds_lines_report3.{json,png}`).  Gates (2) and (6) had been met
on the earlier recipe only ((xxi), (xxiv)).
*Leave-out.*  `F3L_60k_lo`: the same eight families withheld as in (xxiv),
five lattice families out of the label bank and three line families out of
the bank and of the generator of broadened lines, 60k steps, seed 1, judged
on the known answers at five settings.  Error over the full model's, per
spectrum: lattice families never seen 1.042 [1.014, 1.071] (50 spectra; one
seed against another 1.004 [0.993, 1.016]), lattice families seen 0.988
[0.964, 1.012]; line families never seen 1.009 [0.981, 1.038] (30), seen
1.011 [0.985, 1.037].  Largest for one family: honeycomb lattice 1.09 [1.01,
1.18], BCS 1.07 [1.00, 1.14].  Against MaxEnt on the families never seen:
0.48 (full model 0.46), below MaxEnt on 41 of 50.
*Third seed.*  `F3L_60k_s3` through the report on the 100 lattice and 120
line spectra of the five settings: over seed 1, lattice 0.991 [0.979,
1.004], lines 1.012 [1.001, 1.023] (seed 2: 0.995, 0.998); narrow lines
flagged on 97 of 120 line spectra, the same as seed 1 on 114, and on none of
the lattice spectra.  Stated intervals without a table: lattice 0.586 /
0.930 (seed 1: 0.583 / 0.931), flagged lines 0.592 / 0.885 (0.511 / 0.903).
Seed 1's band table on the 248 unflagged of seed 3's 288 held-out prior
draws: 0.503 ± 0.017 / 0.901 ± 0.010 (plain quantiles 0.569 / 0.915); by β
0.45–0.60 / 0.82–0.97, low at β = 2 and 8 (0.82, 0.87).

(xxxviii) **A check of the bins in the report: it warns on the runs whose
error bars do not hold, and not on those whose do** (*measured*, 2026-11-27;
`data/real.py::bin_statistics`, `posterior.HEAVY_BINS_SHARE`,
`scripts/dqmc/bin_statistics_judge.py`,
`out/dqmc/bin_statistics_F3L_60k_s1/`).  The cause of (xxxv) made visible to
the user.  The check is the share of time slices whose bins have an excess
kurtosis above 3: 0 for Gaussian bins at any bin count.
*On all 400 bins*: dimer at β = 8 0.85 (median excess kurtosis 28, a single
bin carries up to 78% of one slice's variance), ring 0.86 (median 31), dimer
at β = 2 0.15 (median 0.9), Holstein cell 0.02 (median 0.5).  So both runs at
β = 8 are heavy-tailed, the ring as much as the dimer; the autocorrelation
of the bins had not shown it (1.01 and 1.37).
*On subsets of consecutive bins* (12 per count): the report's threshold of
0.25 is exceeded on the dimer at β = 8 in 92% of the subsets of 16 bins and
in all from 25; on the ring in 83% and in all from 25; on the dimer at β = 2
never; on the Holstein cell in 1 of 72.
*What the report says now.*  Above the threshold: that the bins are far from
Gaussian, with the two numbers, that error bars from such bins tend to be too
small, and what the intervals did on such runs.  With fewer than 16 bins:
that the check cannot be made.  When no non-negative spectrum is within 3.5
error bars of the data (before: "the range could not be computed"): that the
error bars are too small for the data.  When no sample fits, the first line
says so instead of "100% accepted".
*How few bins when the bins are sound*: the dimer at β = 2 from 6, 8, 12 and
16 consecutive bins (five subsets each, 64 samples): the exact weight inside
the stated 90% interval in 137 of 140 windows, 6 or 7 of 7 in every subset.
So the bin count alone is not the problem down to 6 bins on 41 time slices;
the statistics of the bins are.
Not a remedy: the report cannot make an error bar right that the bins do not
support.  It says so.

(xxxix) **Windows with edges as soft as the resolution of the data: the
report leads with them, and their intervals hold on bands of lines**
(*measured*, 2026-11-28; `src/poleflow/resolution.py`,
`posterior.continue_posterior(resolved=True)`,
`scripts/step3/resolved_judge.py`, `scripts/step3/run_resolved.sh`,
`out/step3/resolved_F3L_60k_s1/`).  The remedy for (xxxiii).  The weight in a
window with sharp edges is not fixed by G(τ): weight just inside an edge and
weight just outside it give the same data.  The intervals of such windows
rest on the prior, and were too narrow on bands of many lines.
*The windows.*  From the kernel, the time grid, the error bars and their
correlation: how many components of the spectrum are measured with
signal-to-noise above one, per unit frequency (the singular system of the
whitened kernel).  The inverse is the width of one resolvable cell: 0.75 to
1.0 π/β at ω = 0 and 0.35 to 0.9 |ω| away from it, growing with the error
bars.  An edge is a Gaussian step one cell wide.  The default edges put 2.5
cells in every window, so better data give more and narrower windows (3 to
15 per dataset in the judges, median 7).  These are the only two constants.
`--edges` sets other edges.
*The report* leads with this table: the posterior interval and the range the
data alone allow, per window.  The table of the sharp windows follows, with a
sentence that it rests on the prior.
*No band table for the new windows.*  On draws of the prior (2304 truths,
16920 windows) the plain quantiles of the samples hold the exact weight
0.578 / 0.940 of the time at the 50% / 90% level; by error bar at the 90%
level 0.96 below 1e-4, 0.93, 0.92 and 0.90 above 1e-2; by β 0.93 to 0.95.  A
table would narrow them to 0.50 / 0.90 on the prior and put the bands of
lines, which are not in the prior, below nominal.  The intervals stay the
plain quantiles; they are conservative at small error bars.
*Judged* on 1096 spectra with exact weights, 8356 windows, β = 1 to 20, error
bars 1e-5 to 1e-2, Δτ = 0.02 to 0.5; 64 samples each.  Sharp windows are the
seven default ones, as the report states them (band table, (xxxii)).

| spectra | number | windows | 50% / 90% intervals hold | same, sharp windows | width of the 90% interval | width of the range from the data alone | window error: this model / MaxEnt |
|---|---|---|---|---|---|---|---|
| exact lattice spectra | 240 | 1930 | 0.64 / 0.97 | 0.58 / 0.97 | 0.0040 | 0.028 | 0.0007 / 0.0033 |
| exactly diagonalised lines | 288 | 2308 | 0.64 / 0.96 | 0.60 / 0.88 | 0.0039 | 0.017 | 0.0009 / 0.0031 |
| bands of 4 to 512 lines | 288 | 2016 | 0.59 / 0.96 | 0.48 / 0.82 | 0.0024 | 0.012 | 0.0006 / 0.0012 |
| Lorentzians, Gaussians, pole sets | 280 | 2102 | 0.58 / 0.94 | 0.65 / 0.97 | 0.0028 | 0.023 | 0.0006 / 0.0023 |

By number of lines in the band, 90% level (sharp windows in brackets): 4:
0.91 (0.85), 8: 0.94 (0.76), 16: 0.96 (0.81), 32: 0.94 (0.84), 64: 0.98
(0.83), 128: 0.97 (0.81), 256: 0.95 (0.84), 512: 0.99 (0.92).  The defect of
(xxxiii) is gone in the new windows and stays in the sharp ones.
By setting the 90% intervals hold 0.89 to 1.00.  The lowest: lattice spectra
at β = 16, error bars 1e-3 (0.47 / 0.89); Lorentzians, Gaussians and pole
sets at β = 2 (0.45 / 0.91); bands of lines at β = 8, 1e-4 (0.62 / 0.93).
*The range from the data alone* held the exact weight in every window where
it was computed: 8332 of 8332 (largest distance outside 4e-7).  In 24 windows
the linear program hit its time limit and the report says that the range was
not computed.  The range is 4 to 8 times wider than the 90% interval.
*The three DQMC runs with exact answers* ((xxvi), (xxix)), new windows, 90%
level: dimer at β = 8 8 of 9 (50% level: 7 of 9), ring of four sites 7 of 9
(3 of 9), dimer at β = 2 5 of 5 (1 of 5).  With the spectrum stated to be
discrete the same, except the dimer at β = 2 (5 of 5 at both levels).  The
range from the data alone: 23 of 23.  Largest error of a window mean 0.0054,
0.0063 and 0.0036.  Both runs at β = 8 have bins far from Gaussian and the
report warns ((xxxviii)).
*With the spectrum stated to be discrete* (`run_resolved_discrete.sh`,
`out/step3/resolved_F3L_60k_s1/judge_discrete/`; β = 8, error bars 1e-3, 56
spectra): lattice spectra 0.62 / 0.99 (148 windows), exactly diagonalised
lines 0.87 / 0.99 (180), bands of 64 lines 0.65 / 1.00 (84).  Sharp windows
0.86 / 1.00, 0.79 / 0.96 and 0.85 / 0.98.  The range from the data alone:
412 of 412.  Error of the window means 0.0007, 0.0006 and 0.0005 against
MaxEnt's 0.0024, 0.0026 and 0.0021.  The statement is wrong for the lattice
spectra, and the new windows hold there all the same.

(xl) **The exact weights of the lattice spectra were off: the judges had cut
the frequency axis at ±30** (*measured*, 2026-11-28;
`scripts/eval/exact_models_judge.py::tail_weights`,
`scripts/step3/floor_option_judge.py::true_windows`,
`scripts/step3/truth_recount.py`, `out/step3/truth_recount_F3L_60k_s1/`).  An
error of the judges, not of the model.  The exact window weights of a
continuous truth were taken from its cumulative weight on the judges' grid,
|ω| ≤ 30, and normalised by the weight inside the grid.  The lattice spectra
are broadened by a Lorentzian whose width grows as 1/β, so part of their
weight is beyond the grid: 0.2% at β = 8, up to 5% at β = 1.  The "exact"
weights were shifted by up to 0.0026 at β = 8, 0.0089 at β = 2, 0.0144 at
β = 1 and 0.0011 to 0.0014 at β = 16 to 20.  That is as large as the stated
intervals at small error bars.  Line spectra and the draws of the prior were
not affected (their weights come from the lines and from the quadrature that
made the data).
*Recount*, stored rows of the twelve settings, intervals cut as in (xxxii),
1680 windows: the stated 50% / 90% intervals hold the corrected exact weight
0.586 / 0.970 of the time (with the shifted weights: 0.490 / 0.904).  By
setting at the 90% level: β = 8 with error bars of 1e-5 0.79 → 0.98; β = 20,
1e-5, Δτ = 0.05 0.82 → 1.00; β = 8, 1e-4 0.86 → 0.98; β = 2 0.87 → 0.98;
β = 1 0.86 → 0.99; β = 8, 1e-3 0.94 → 0.95; β = 16 0.89 → 0.89.
So the lattice intervals were never short at small error bars ((xxvi),
(xxviii) and the README said 0.79 to 0.86): they are conservative.  The band
table was fitted on draws of the prior and stands.  W₁ of the lattice spectra
is taken on the cumulative weight inside the grid for the model and the truth
alike and is not changed.

(xli) **The range the data alone allow: the box grows with the number of time
points, and two false warnings are gone** (*measured*, 2026-11-28;
`posterior.box_half_width`, `BOX_CONFIDENCE`, `RANGE_TOLERANCE`).  The range
is over all non-negative spectra whose every whitened residual is inside a
box.  The box was ±3.5 error bars at any number of time points.  With
Gaussian noise the true spectrum is inside it with probability 0.97 at 65
time points, 0.91 at 201 and 0.83 at 401: on one dataset in ten at 201
points the truth is not among the spectra the range is taken over.  Seen on
ACT100 ((xlii)): on test 25 at error bars of 1e-3 one residual of the exact
G was at 3.86, no non-negative spectrum was inside the box, and the report
said that the error bars were too small for the data.  They were exact.
*Now* the half-width is the one that holds the truth with probability 0.99:
3.5 up to 21 residuals, 3.8 at 65, 4.1 at 201, 4.2 at 401.  The range is
wider by that ratio at most (8% at 65 points, 20% at 401).  Test 25 again:
a range for all nine windows, the exact weight inside all nine.  The judges
of (xxxix) up to and including the bands of lines ran with 3.5; the edges of
the range and the basic spectra with the new rule.
*Two false "outside what the data allow" warnings.*  (a) A window the
samples give a slightly negative weight (the tails of poles with asymmetric
residues; −1e-5 to −1e-3) was said to contradict a range that starts at 0.
24 of the 31 such warnings on 654 judged spectra were this.  A weight below
zero now reads as zero.  (b) The range is computed for a measure on a
frequency grid and is good to a few 1e-5 (the one exact weight ever found
outside it, in more than 9000 windows, was outside by 3.6e-5).  A posterior
interval is now said to contradict the data only when it is outside by more
than 1e-4; closer than that it is cut into the range.  One of the 31
warnings was a real one (a sharp window of a band of 4 lines, posterior
0.641–0.695 against a range of 0.618–0.639) and stays.

(xlii) **ACT100 (ACTest): window weights closer than MaxEnt's on 78 of 80
tests; W₁ lower on 20 of 20 Gaussian tests at error bars of 1e-3 and on 9 of
20 at 1e-4** (*measured*, 2026-11-28, run again 2026-11-30 with the code as
released; `scripts/actest/export.jl`,
`scripts/actest/benchmark.py`, `out/actest/`).  ACT100 is the fixed test set
of ACTest (L. Huang, v1.3.2, commit 2bae6a5): 100 spectra, of which 40 are
fermionic, positive and normalised: 20 with one to three Gaussian peaks (FG)
and 20 with one to six narrow peaks (FD: Gaussians of standard deviation
0.02, which ACTest calls delta-like).  ACTest makes Matsubara data for them;
`export.jl` makes G(τ) with ACTest's own spectra and kernel instead: β = 20,
201 time points, white noise of standard deviation 1e-3 and 1e-4 (absolute;
G is at most 1).  The error bar handed to both methods is that standard
deviation (the error-bar column ACTest writes is not the noise it adds).  The
ten spectra that are not positive or not normalised are left out: neither
method assumes anything else.  ACTest's own settings (501 points, noise 1e-6)
are outside the trained range and were not run.

| tests | error bar | W₁: this model / MaxEnt | lower on | window weight: this model / MaxEnt | lower on | 50% / 90% intervals hold |
|---|---|---|---|---|---|---|
| Gaussian peaks | 1e-3 | 0.102 / 0.262 | 20 of 20 | 0.0015 / 0.0053 | 20 of 20 | 0.52 / 0.92 |
| narrow peaks | 1e-3 | 0.140 / 0.431 | 20 of 20 | 0.0013 / 0.0063 | 20 of 20 | 0.53 / 0.90 |
| Gaussian peaks | 1e-4 | 0.047 / 0.052 | 9 of 20 | 0.0004 / 0.0012 | 19 of 20 | 0.55 / 0.94 |
| narrow peaks | 1e-4 | 0.060 / 0.132 | 18 of 20 | 0.0003 / 0.0016 | 19 of 20 | 0.68 / 0.97 |

Window weights are in the resolution-matched windows of (xxxix); the
intervals are the plain sample quantiles of those windows.  The misses are
small: median 0.0002 to 0.0005 of the weight at 1e-3 and 0.0001 at 1e-4, the
largest 0.004 (narrow peaks at 1e-3).  The range the data alone allow held
the exact weight in all 800 windows (the box of (xli)).  15 and 20 of the 20
narrow-peak tests drew a warning, 0 and 1 of the Gaussian tests.
*What it adds.*  A test set made by someone else, at β = 20 with 201 time
points.  The result on Gaussians of (xxxvi) is seen again: at error bars of
1e-4 the shape of a smooth Gaussian is drawn about as well by MaxEnt (W₁
lower on 9 of 20), while the weight per window is still three times closer.

(xliii) **The Holstein DQMC dataset, 384 cells at half filling: a usable
report on 201, in agreement with SmoQyDEAC and MaxEnt within what the data
allow; no answer in the charge-density-wave regime, and the report says so**
(*measured*, 2026-11-28, run again 2026-11-30 with the code as released;
`scripts/dqmc/holstein_dataset_judge.py`,
`out/dqmc/holstein_dataset_F3L_60k_s1/`).  400 bins of the local G(τ) of the
Holstein model for 6 couplings (λ = 0.125 to 0.375), 4 phonon frequencies
(Ω = 0.5 to 2) and 16 temperatures (β = 5 to 20, Δτ = 0.1), with a SmoQyDEAC
spectrum for every cell.  Relative error bars 1e-6 to 8e-4, median 1e-4.
There is no exact answer: SmoQyDEAC is another continuation of the same bins.
The judge counts agreement, not error.
*Usable cells*: the bins pass the check of (xxxviii) and at least half the
samples fit.  201 of 384.  By coupling: 64, 48, 32, 24, 19 and 14 of 64.  By
temperature: all 24 up to β = 7, 21 at β = 8, 15 at β = 10, 10 at β = 13, 4
to 7 from β = 14.  In the other cells the bins are far from Gaussian (178
cells) and few samples fit (below half on 109 cells).  The report warns in
each.

| on the 201 usable cells | samples of the report | SmoQyDEAC | MaxEnt |
|---|---|---|---|
| χ² / target with the covariance of the bins, median | 0.97 | 2.39 | 0.94 |
| same with plain error bars | 0.68 | 0.65 | 0.09 |
| window weight inside the range from the data alone | – | 0.996 | 1.000 |
| window weight inside the report's 50% / 90% interval | – | 0.25 / 0.61 | 0.71 / 0.96 |

1975 windows (those of (xxxix)).  The largest distance of a SmoQyDEAC weight
outside the range is 0.012.  The range is 0.0135 wide and the report's 90%
interval 0.0016, so SmoQyDEAC disagrees with the report inside what the data
allow, and the data cannot say which is right.  It grows with β where every
cell is usable: SmoQyDEAC inside the 90% interval 0.90 at β = 5, 0.65 at 6,
0.47 at 7 (MaxEnt 0.99, 0.99, 0.96).  SmoQyDEAC fits the bins as well as the
samples with plain error bars and worse once their covariance is counted.
*All 384 cells*: SmoQyDEAC inside the range 0.91, inside the 90% interval
0.53; MaxEnt 1.00 and 0.92; MaxEnt gave no spectrum on 39 cells.  Distance
between the spectra (W₁, median): report to SmoQyDEAC 0.148, report to MaxEnt
0.066, MaxEnt to SmoQyDEAC 0.108.  Narrow features flagged on 156 cells.
Median time 119 s per cell (six at a time).
*Found in the first run and changed since.*  (a) "The range was not
computed" appeared on 163 cells.  The cause was the solver, not the load of
the machine ((xlv)); it now appears on 19 cells, none of them usable (β ≥ 14,
λ ≥ 0.25, at most a fifth of the samples fit).  (b) The printed mean of a tail window could be
slightly negative (to −0.0002): the intervals were cut at zero, the mean was
not.  Now it is.  (c) The median curve was jagged next to the two others
where the window weights agree.  The figure of the report now draws the
mean of the samples, each smoothed over a quarter of a resolvable cell
(`PosteriorReport.resolved_band`).  A whole cell was tried and not used: the
cells are narrower towards ω = 0, so a narrow peak is drawn with its maximum
below its position (1.6 for the peak the fit puts at 2.0 on the dimer of
(xxvi)).

(xliv) **Negative spectral weight in the fitted samples: up to 13% on sharp
lines; a restraint in the fit removes it and shortens the intervals on line
spectra below their stated level; it stays off** (*measured*, 2026-11-28 to
2026-11-30; `models/flow.py::negative_weight`,
`NEGATIVE_WEIGHT_TOLERANCE`, `physics/positivity.py::certify`,
`scripts/step3/positivity_arm.py`, `scripts/step3/run_positivity_arm.sh`,
`out/step3/positivity_arm/`, `out/dqmc/arm_tol1e-3/`, `out/dqmc/arm_tol3e-3/`,
`out/dqmc/arm_toloff/`, `out/actest/arm_tol3e-3_all_n1e-3/`,
`out/step3/arm_tol3e-3/`).  A pole has a symmetric part of weight a and an
asymmetric part b.  The decode map gives γ above the floor, a > 0, Σa = N and
Σb = 0 exactly.  It does not give A(ω) ≥ 0: the bound |d| ≤ 0.8 is on d, not
on |b|/a, and a narrow pole with b ≠ 0 carries two lobes of weight
(|b|/π) ln(R/γ) of opposite sign.
*Where the negative weight comes from* (share of the norm, −∫min(A, 0)dω):
training labels at most 0.49% (1500 labels; they use |d| ≤ 0.25); proposals
of the network median 0; samples after the fit, β = 8, error bars 1e-3, at
the 90% level of the samples: exact bands 1.3%, Lorentzians and pole sets
0.45%, Gaussians 3.6%, bands of 64 lines 1.4%, sharp lines 12.9% (largest
58%).  So the fit stage adds it.  The mean and median curves the report draws
have at most 1.3% on 11 spectra.  The window intervals were judged on these
same samples and stand.
*A bug in the certificate.*  `certify` read a negative 1/ω² tail as positive
when Σb = 0 held only to single precision (a spurious zero crossing at
|ω| ~ 1e7).  Fixed; test added.  The posterior report never called it.
*The restraint.*  One more residual in the least-squares fit of every sample:
(negative weight / norm) / τ.  It is zero with zero gradient for a positive
sample.  The network, its coordinates and its training are not touched, so
nothing is retrained.  Off by default (`NEGATIVE_WEIGHT_TOLERANCE = None`).
*Arm test*, β = 8, same spectra, seeds and noise in every arm:

| spectra | error bar | arm | negative weight, 90% of samples | samples that fit | 50% / 90% intervals hold | window error |
|---|---|---|---|---|---|---|
| exact bands (20) | 1e-3 | as it is | 1.3% | 1.00 | 0.62 / 0.99 | 0.0007 |
| | | τ = 0.1% | 0.03% | 1.00 | 0.63 / 0.99 | 0.0006 |
| sharp lines (24) | 1e-3 | as it is | 12.9% | 1.00 | 0.61 / 0.96 | 0.0008 |
| | | τ = 0.1% | 0.24% | 0.97 | 0.57 / 0.91 | 0.0007 |
| | | τ = 0.3% | 0.59% | 0.99 | 0.61 / 0.93 | 0.0007 |
| Gaussians (30) | 1e-3 | as it is | 3.6% | 1.00 | 0.51 / 0.91 | 0.0009 |
| | | τ = 0.1% | 0.11% | 0.99 | 0.50 / 0.91 | 0.0008 |
| Lorentzians and pole sets (40) | 1e-3 | as it is | 0.45% | 0.98 | 0.59 / 0.96 | 0.0007 |
| | | τ = 0.1% | 0.01% | 0.98 | 0.59 / 0.96 | 0.0007 |
| bands of 64 lines (12) | 1e-3 | as it is | 1.4% | 1.00 | 0.65 / 1.00 | 0.0006 |
| | | τ = 0.1% | 0.12% | 0.99 | 0.74 / 1.00 | 0.0004 |
| exact bands (20) | 1e-4 | as it is | 0.41% | 1.00 | 0.61 / 0.93 | 0.0002 |
| | | τ = 0.1% | 0.02% | 1.00 | 0.61 / 0.96 | 0.0002 |
| sharp lines (24) | 1e-4 | as it is | 12.2% | 0.97 | 0.58 / 0.94 | 0.0003 |
| | | τ = 0.1% | 0.31% | 0.89 | 0.59 / 0.87 | 0.0002 |
| | | τ = 0.3% | 0.72% | 0.91 | 0.52 / 0.87 | 0.0003 |

Windows are those of (xxxix).  The restraint removes the negative weight on
every family and the window error is equal or lower.  On continuous spectra
it costs nothing.  On sharp lines the 90% intervals hold less often (0.96 →
0.91 at 1e-3, 0.94 → 0.87 at 1e-4) and fewer samples fit at 1e-4 (0.97 →
0.89; below 0.9 on 10 of 24 spectra, lowest 0.61).  The misses are small:
median 0.0001 to 0.0003 of the norm.  τ = 0.3% does not give the coverage
back.  Pooled over the 1300 windows the 90% intervals hold 0.94 with the
restraint and 0.95 without.  The range from the data alone held in every
window in every arm.  Time +15 to 25%.
*Tried as the default, then switched off* (2026-11-29 and 30).  The
restraint was made the default at τ = 0.1%, then at 0.3%, and the judges were
run again.  On line spectra the 90% intervals of the windows of (xxxix) hold
less often.  Same data, seeds and code in the three columns:

| test, 90% intervals hold | no restraint | τ = 0.1% | τ = 0.3% |
|---|---|---|---|
| Gaussian bins around the exact G of the dimer, β = 8, 100 bins ((xlv)) | 0.94 | 0.78 | 0.84 |
| same, 200 bins | 0.98 | 0.78 | 0.93 |
| DQMC run of the ring, β = 8, 100 to 400 bins (113 windows) | 0.86 | 0.73 | 0.75 |
| sharp lines, β = 8, error bar 1e-3 (the arm above) | 0.96 | 0.91 | 0.93 |
| ACT100 narrow peaks, β = 20, error bar 1e-3 ((xlii)) | 0.90 | – | 0.82 |

The run without the restraint gives the same numbers as the copy set aside
before it was switched on, window for window.  With the restraint the 90%
interval is 8% shorter (ring at 200 bins: 0.0193 → 0.0178): the samples that
fit lines with lobes of both signs are the ones that spread the weight
between neighbouring windows.  On smooth spectra there is no difference (ACT100
Gaussian peaks 0.92 and 0.94 without, 0.91 and 0.94 at 0.3%), and none on
synthetic lines in sharp windows (twelve settings of (xxxi), stated to be
discrete: 0.92 to 0.98 without, 0.90 to 0.98 at 0.3%).  The drawn spectra
were closer to the exact ones with the restraint (ACT100 at 1e-3, W₁:
Gaussian peaks 0.078 against 0.102, narrow peaks 0.115 against 0.140; at 1e-4
0.046 against 0.047 and 0.043 against 0.060).  That is given up.
*Decision.*  Off (`NEGATIVE_WEIGHT_TOLERANCE = None`); the option stays in
the code.  Intervals that hold at their stated level come before single
samples that are positive everywhere.  What is left to state: a single sample
of a spectrum of sharp lines carries up to 13% of negative weight (90% level
of the samples); the mean curve of the report at most 1.3%; window weights
below zero read as zero.

(xlv) **With bins, the misfit the exact G(τ) scores was taken too low when
the bins are few: the report said "no sample fits" on sound data, and the
range from the data alone could miss the exact weight.  Now both are
measured on bins held out of the covariance estimate** (*measured*,
2026-11-29; `data/noise.py::cross_validated_calibration`,
`MeasuredGreens.calibration`, `posterior.continue_measured`,
`scripts/dqmc/gaussian_bins_check.py`,
`out/dqmc/gaussian_bins_F3L_60k_s1/`, `out/dqmc/before_calibration/`,
`out/dqmc/trotter/`).
*The control.*  Gaussian bins drawn around the exact G(τ) of the Hubbard
dimer, with the covariance of the DQMC run's own bins.  Such bins have no
fault, so the report must accept samples and hold the exact weights.
*The fault.*  The χ² of a sample is compared to the value the exact G would
score.  That value was computed from the same bins that gave the covariance
(tr(R⁻¹ R_sample)/L).  With few bins per time slice the estimate fits its own
bins too well and the value comes out low.  Dimer at β = 8, 159 slices, the
exact G against the old target (12 sets per bin count):

| bins | 100 | 200 | 400 | 800 | 1600 | 6400 |
|---|---|---|---|---|---|---|
| χ² of the exact G / old target | 1.82 | 1.39 | 1.27 | 1.13 | 1.09 | 0.99 |
| sets where the exact G is rejected, of 12 | 8 | 7 | 4 | 1 | 0 | 0 |

The samples follow the exact G, so they were rejected with it: "NO sample
fits the data" on 6 of 12 control sets at 100 and 200 bins.  The box of the
range from the data alone ((xli)) had the same fault: the exact G was outside
it in 16 of 40 sets at 50 bins and 10 of 40 at 100 (159 slices); 9, 8 and 4 of
40 at 50, 100 and 200 bins with 39 slices (β = 2).
*The fix.*  A tenth of the bins is set aside.  The covariance and its
whitener come from the rest.  The difference of the two means, divided by
the error bar times √(1/m + 1/(N−m)), is whitened; it stands for "exact G
minus measured mean", being independent of the whitener in the same way.
Over 96 random splits: the *target* is the mean of its χ², the *spread* the
standard deviation over the mean (not below √(2/L)), the *box* the 0.99
quantile of the largest whitened residual (not below the value of (xli)).
A sample is accepted up to target × (1 + 3 × spread).  A simulation from the
shrunk covariance estimate was tried first and corrected too little below
one bin per slice (factor 1.1 where 1.5 was needed).
*After.*  On 240 Gaussian sets the exact G scores 0.93 to 1.06 times the
target at every bin count from 100 to 6400; rejected in none at 159 slices
and in about 1 of 24 at 39.  On the real runs and their subsets it is
rejected in 2 of 96 and never outside the box.  The correction is small with
many bins per slice (dimer at β = 2, 39 slices, 400 bins: target × 1.14).
With heavy-tailed bins the box is wide on purpose: 15 error bars on the dimer
at β = 8 with 400 bins, against 4.1 for Gaussian bins.
*The report on the control* (six sets per bin count, windows of (xxxix),
`out/dqmc/gaussian_bins_F3L_60k_s1/final/`):

| Gaussian bins around the exact G | 50% / 90% intervals hold | range from the data alone |
|---|---|---|
| dimer, β = 8, 100 bins | 0.66 / 0.94 | 50 of 50 |
| dimer, β = 8, 200 bins | 0.72 / 0.98 | 54 of 54 |
| dimer, β = 2, 100 bins | 0.63 / 0.93 | 30 of 30 |
| dimer, β = 2, 200 bins | 0.47 / 0.97 | 30 of 30 |

Samples are accepted on every set.  So on sound bins the report holds, at the
defaults, on a spectrum of lines.
*The DQMC runs from subsets of their bins* (the judge of (xxxv) again; 90%
intervals of the windows of (xxxix), six subsets per count below 400;
`out/dqmc/bin_count_F3L_60k_s1/`):

| run | | 25 bins | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|---|
| dimer, β = 8 | defaults | 0.88 | 0.96 | 0.98 | 0.85 | 8 of 9 |
| | stated discrete | 0.62 | 0.80 | 0.89 | 0.89 | 8 of 9 |
| dimer, β = 2 | defaults | 0.93 | 0.87 | 0.67 | 0.67 | 4 of 5 |
| | stated discrete | 0.93 | 0.97 | 0.93 | 1.00 | 5 of 5 |
| ring, β = 8 | defaults | 0.64 | 0.59 | 0.84 | 0.87 | 8 of 9 |

All samples are accepted at every count, and the range from the data alone
is computed and holds the exact weight in every window (in (xxxv) it could
not be computed for a third to a half of the windows at 25 and 50 bins).
These numbers replace those of (xxxv).  What is still short: the ring at 25
and 50 bins, where a few bins carry the variance at 86% of the time slices
and the report says so; the dimer at β = 2 at the defaults, where lines are
read as peaks, the report asks whether the system is a finite cluster, and
with the statement the intervals hold; the dimer at β = 8 with the statement
at 25 and 50 bins.  With all 400 bins and another seed (the judge of (xxvi),
`out/dqmc/F3L_60k_s1/`): dimer at β = 8 8 of 9, ring 7 of 9, dimer at β = 2
5 of 5.
*Trotter error is not the cause at β = 2.*  The run of the dimer at β = 2 is
2.4 standard deviations from the exact G as a whole.  Runs at Δτ = 0.025 and
0.0125 are as far from it (largest difference 3.5e-3 to 5e-3 at every Δτ,
error bars 4e-3), and a second run at Δτ = 0.05 with another seed scores
0.83 of the target.  So the first run is an unlucky one, not a biased one.
*The linear programs.*  On the Holstein dataset ((xliii)) the range was "not
computed" for 219 of 2688 sharp windows.  Machine load was not the cause: the
simplex method stalls on some of these programs (many have the bound at zero)
and the interior-point method solves the same ones in seconds, to the same
value within 4e-6.  The interior-point method is now tried when the simplex
does not finish in ten seconds.  201 of the 219 are then computed.  The 18
left are on 11 cells of the charge-density-wave regime with relative error
bars of 2e-6 to 3e-5, where the whitened problem spans twelve orders of
magnitude and the solver reports an error; no sample fits on those cells.
In the run of (xliii), with the machine loaded, 50 windows on 19 cells of
that regime are not computed.

(xlvi) **The judges run again with the code as released: the tables stand**
(*measured*, 2026-11-30; `out/step3/line_fit_F3L_60k_s1/`,
`out/step3/basic_spectra_F3L_60k_s1/`, `out/step3/line_density_F3L_60k_s1/`,
which now hold these runs).  Since (xxxi), (xxxiii) and
(xxxvi) the report was changed several times: intervals cut to the possible
range ((xxxii)), a larger box for the range from the data alone ((xli)), a
mean weight that is never negative, the solver of that range ((xlv)), and the
restraint of (xliv) switched on and off again.  The judges on spectra with
exact answers were run once more on the code as it is, so that every number
of the README is one this code gives.  The runs on measured bins, ACT100 and
the Holstein dataset are in (xlii), (xliii) and (xlv).
*Exact line spectra, twelve settings* (sharp windows, 288 spectra).  The
error over MaxEnt's is the one of (xxxi) at every setting, to the digits
printed (1e-5 at β = 8: 0.64 [0.45, 0.92]; 1e-4: 0.91 [0.79, 1.05]; β = 2:
1.11 [1.00, 1.23]).  Intervals, pooled:

| line spectra | default 50% / 90% | stated to be discrete |
|---|---|---|
| flagged by the report (245) | 0.62 / 0.91 | 0.80 / 0.96 |
| not flagged (43) | 0.35 / 0.62 | 0.69 / 0.95 |
| all (288) | 0.58 / 0.86 | 0.78 / 0.96 |

By setting the default 90% intervals hold 0.83 to 0.92 of the time, and 0.67
at β = 2 with error bars of 1e-3; with the statement 0.92 to 0.98.  The
lattice spectra of the same run: 0.59 / 0.97 (240).  Against (xxxi) every
90% level is within 0.01.  The 50% level of the flagged spectra at the
defaults is higher (0.62 against 0.55); the cause was not separated.
*Basic spectra* (four settings, 280 spectra).  Every number of (xxxvi) comes
out again: the errors, the ratios to MaxEnt, and the intervals (pooled 0.64 /
0.97; by family 0.60–0.72 / 0.95–0.99).
*Bands of N lines* (three settings, 288 spectra).  From 16 to 256 lines at
β = 8 the sharp-window intervals hold 0.36 / 0.76 of the time (840 windows;
(xxxiii) had 0.35 / 0.75), and 0.81 / 0.98 with the statement at 4.1 times
the width.  At N = 512: 0.44 / 0.86 and 0.57 / 0.90.  At β = 2 every
spectrum is flagged and the intervals hold 0.73 / 0.95.  The defect of
(xxxiii) is unchanged, as expected: nothing was done about it in the sharp
windows.
*The windows the data resolve* ((xxxix); `out/step3/resolved_F3L_60k_s1/`,
the files it replaced in `resolved_F3L_60k_s1_before_1130/`).  The stored
runs of the five settings, the bands of lines and the 2304 draws of the prior
had the box of the range from the data alone as it was before (xli).  They
were run again, 816 of the 1096 spectra and all the draws.  The intervals of
the first table are the same in every row (0.64 / 0.97, 0.64 / 0.96, 0.59 /
0.96, 0.58 / 0.94 per family; 0.89 to 1.00 by setting), and on the draws of
the prior to four digits (0.578 / 0.940).  The range from the data alone is
up to a tenth wider than stored and held the exact weight in 8333 of 8333
windows; it is 5 to 8 times wider than the 90% interval.
*Tests*, with the changes of (xlvii) in: 378 pass, 1 is skipped (it needs a checkpoint that is not in the
repository).

(xlvii) **A second read of the code before release: bins written with few
digits broke the held-out misfit; fixed, with smaller findings** (*measured*,
2026-11-30; `data/real.py`, `data/noise.py`, `posterior.py`, `resolution.py`,
`cli.py`, `tests/test_real_data.py`, `tests/test_inputs.py`).  The changes
since the last commit were read by a reviewer who had not written them, with
small checks run beside the reading.
*Rounded bins.*  Bins of a gapped spectrum (lines at ±1.4, β = 20, 81 time
slices, 100 bins, 0.2% noise per bin) written with six decimals: where G is
near 1e-6 almost all bins hold the same value.  Two things then went wrong.
The error bar of such a slice comes from the few bins that differ, and the
mean is off by up to half the last digit: the exact G scored a per-point χ²
of 60.  And when the held-out tenth of (xlv) took all the bins that differ,
the rest had no scatter: the held-out target came out at 6e23 and the box at
2e13, every sample was accepted as drawn (χ² of 9e8 per point) and no warning
was printed.  Now a time slice is left out of the fit when more than half of
its bins hold one and the same value, and the report says how many were left
out.  For Gaussian bins rounded to a step q that is q above 1.35 standard
deviations; the mean is biased by rounding by less than 0.005 standard
deviations up to q = 2.  Median over 12 datasets:

| written with | slices fitted, before → now | exact G scores, before → now | held-out target now |
|---|---|---|---|
| 8 decimals | 80 → 70 | 1.99 → 1.14 | 1.13 |
| 7 decimals | 70 → 55 | 50 → 1.24 | 1.36 |
| 6 decimals | 55 → 42 | 60 → 1.52 | 1.55 |

Through the report, six decimals: 39 of 80 slices left out, target 1.54, the
samples fit at 0.9 of it, the warning is printed.  On the inputs judged so
far (the three cluster runs, twelve subsets of their bins, the 384 Holstein
cells) no slice is rounded, and the slices fitted, the target, its spread and
the box are the same to the last digit.  Nothing measured before moves.
*Fewer than 8 bins.*  The held-out measurement of (xlv) started at 8 bins.
Below that the report used the values of a known covariance, which the exact
G does not meet (the reviewer's count on Gaussian bins: rejected in 40 of 40
datasets with 4 bins, 35 with 6, 29 with 7), and the printed line still said
"measured on bins held out".  Holding out one bin works from 4 bins.
Gaussian bins with 41 time slices, 300 to 400 datasets per count:

| bins | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact G over the target, median | 0.16 | 0.38 | 0.58 | 0.69 | 0.80 | 0.85 | 0.88 | 0.90 | 0.90 | 0.92 | 0.95 | 0.98 | 0.99 |
| exact G rejected, % of datasets | 0 | 1.7 | 2.0 | 0.3 | 1.2 | 0.5 | 0.2 | 0.7 | 0 | 0 | 0.5 | 0.8 | 0.8 |
| exact G outside the box, % | 0.3 | 2.0 | 2.3 | 2.3 | 2.5 | 2.5 | 2.8 | 3.0 | 0.5 | 1.0 | 1.8 | 1.2 | 2.8 |

So the target is taken from 4 bins up (loose at 4 to 7), and
`continue_measured` and the command refuse fewer than 4.
*The box at few bins.*  The last row is not the 1% the box is sized for.
Up to 14 bins one bin is held out, there are only as many different splits
as bins, and the 0.99 quantile of the splits was no such thing: 2.3 to 6.7%
of the datasets had the exact G outside.  The box is now not below that of a
Student distribution with N − 2 degrees of freedom (the row above).  From 16
bins nothing was changed.  Taking the largest of the 96 splits instead of
their 0.99 quantile would give 0.2 to 1.5% there, and would move every range
judged on bins; with estimated covariances the box holds the exact G in 97
to 99.5% of the datasets, and this is what the documentation now says.  In
the judges the range held the exact weight in every window.
*Smaller findings, fixed.*  With 13 to 18 accepted samples the 90% interval
of the first table is the range of the samples; the warning about that
looked only at the level of the sharp windows and was not printed.  `--edges`
were checked after the fit, and an edge that is not a number passed: checked
first now.  The printed width of an edge used one step for all edges, wrong
by up to a factor 5 when the user's edges span very different scales; the
default edges were not affected (the example of the README prints the same).
A β given as a 0-d array, a file with one row and the title of the figure
when no sample fits.
*A second read, of the fixes.*  The same reviewer then read the fixes.  Bins
rounded until no slice is left ended in a traceback, and a report was still
printed from a single slice: refused now, with the reason, when rounding
leaves fewer than three slices or fewer than a quarter of them.  A slice
where every bin holds the same value was dropped without being counted in the
warning (24 of the 39 above): counted now.  The model was shown the scatter
of the last digit as the error bar of the lost slices: it is shown that of
the nearest fitted slices.  With 4 to 7 bins the report now says that the
misfit a sample may have is set loosely (the first row of the table above).
The rule itself held: no slice of sound bins is dropped (Gaussian bins from 4
to 100, both DQMC fixtures whole and in blocks of 4 to 50 bins).  And at its
edge it gives the right answer: the 400 bins of the DQMC dimer of (xxvi)
written with two decimals lose 89 of 160 slices; the exact G scores 1.33
against a target of 1.51, and all seven exact weights of the first table are
inside the range from the data alone and inside their 90% intervals.
*Not changed.*  The weights of the first table are summed on a grid in the
cell coordinate; for a pole at the minimum width next to the outermost edge
they are off by up to 4e-4, below the three decimals printed.
*Read and found sound*: the soft windows (coordinate and its inverse to
3e-12, weights sum to 1), the linear programs of the range (lines at
|ω| = 27 to 66 at β = 1 inside all 21 windows), the cut of the intervals to
the possible range, saving and plotting with and without a resolution.

(xlviii) **A network four times larger gives the same spectra** (*measured*,
2026-12-01; `scripts/step3/size_summary.py` → `out/step3/size_test/size.{json,png}`).
The flow had never been trained at another size.  `F3LX_60k_s1`: width 192
and 3 + 6 layers against 96 and 2 + 4, 4.1M parameters against 1.0M, same
recipe, bank and seed, 4.6 h.  Held-out loss 0.148 against 0.173.  Judged on
the same data and the same samples, error of the mean spectrum relative to
`F3L_60k_s1`: lattice spectra 0.95 to 0.98 (the intervals touch 1), line
spectra 0.97 to 1.01, Gaussians 0.93 to 1.16 and Lorentzians 0.75 to 1.04
(every interval holds 1).  The 50% and 90% intervals hold the exact weight as
often.  A single Gaussian at β = 8 and an error bar of 1e-4 stays 2.3 times
MaxEnt.  A lower loss of the flow does not reach the spectra, because every
sample is fitted to the data after the flow ((xii)).  `F3L_60k_s1` stays.

(xlix) **ACT100 against the solvers of ACFlow** (*measured*, 2026-12-01 and
12-02; `scripts/acflow/solve.jl`, `scripts/acflow/score.py` →
`out/acflow/act100_n1e-{3,4}/score.{json,png}`).  ACFlow 2.2.0 with the
settings of the package.  MaxEnt, StochAC, StochSK and StochOM take G(τ);
BarRat, NevanAC and StochPX take Matsubara data only and were not run.
ACFlow takes diagonal error bars, so the common ground is ACT100 (white
noise), not the known answers (correlated noise).  W₁ of the spectrum,
geometric mean over 20 tests:

| | Gaussian peaks, 1e-3 | narrow peaks, 1e-3 | Gaussian peaks, 1e-4 | narrow peaks, 1e-4 |
|---|---|---|---|---|
| poleflow (`F3L_60k_s1`) | 0.1015 | 0.1395 | 0.0472 | 0.0604 |
| StochSK | 0.0913 | 0.1568 | 0.0287 | 0.0563 |
| StochAC | 0.1145 | 0.2208 | 0.0522 | 0.1104 |
| MaxEnt (ACFlow, chi2kink) | 0.1724 | 0.3359 | 0.0393 | 0.0959 |
| MaxEnt (ana_cont, as before) | 0.2619 | 0.4314 | 0.0524 | 0.1320 |

ACFlow's MaxEnt is 25 to 35% below the MaxEnt used so far, so it is the one
to compare with.  StochSK is the strongest of them.  poleflow is below it on
7, 14, 3 and 12 of the 20 tests; the ratio of the two is 1.11 [0.86, 1.43],
0.89 [0.73, 1.09], 1.65 [1.24, 2.19] and 1.07 [0.76, 1.52].  The error of
the window weights relative to StochSK is 1.05, 0.67, 0.62 and 0.56.  So the
one clear loss is the shape of Gaussian peaks at 1e-4.  StochOM at the
settings of the package takes 4.5 h per spectrum; ten tests at 1e-3 gave
0.0925 on Gaussian peaks (poleflow 0.0952 on the same five) and 0.0538 on
narrow peaks (0.0788).  Time per spectrum: StochSK 14 min, StochAC 10 min,
poleflow 1.5 to 4 min.

(l) **Labels closer to the true spectrum change nothing** (*measured*,
2026-12-01 and 12-02; bank `out/step3/bank_closer/`, checkpoint
`out/step3/F3C_60k_s1.pt`, `scripts/step3/size_summary.py` →
`out/step3/labels_test/labels.{json,png}`).  The label of a Gaussian mixture
in the bank matches G(τ) to 3e-6 and is still 0.20 (L¹) from the spectrum.
Taking, among the ranks of the ladder that meet the budget, the one closest
to the true spectrum moves the labels closer: Gaussians 0.201 → 0.156, box
0.091 → 0.061, semicircle 0.082 → 0.055, chain 0.024 → 0.005 (7962 of 9417
rows replaced).  A flow trained on that bank with the recipe and seed of the
candidate: 38 paired comparisons on known answers and basic spectra, ratio
1.00 inside its interval in all but two (one each side).  ACT100: 0.1013,
0.1339, 0.0453, 0.0536 against 0.1015, 0.1395, 0.0472, 0.0604.

(li) **Gaussian peaks are limited by the fit after the flow, not by the
proposals** (*measured*, 2026-12-02; `scripts/step3/oracle_start.py` →
`out/next/oracle_FG_1e-4/oracle.{json,png}`, `scripts/step3/tether_act100.py`
→ `out/next/tether_act100_n1e-{3,4}.{json,png}`; 20 Gaussian-peak tests of
ACT100, error bar 1e-4).  For every test the best 12 poles of the true spectrum were
fitted on the real axis, in the coordinates of the model (W₁ 0.016), and
every proposal of the flow was replaced by that pole set.  The fit to the
data then ran as it is.  W₁ of the mean: 0.0485.  With the flow's own
proposals: 0.0472.  A flow with perfect labels and perfect proposals would
do no better, which agrees with (xlviii) and (l).  What moves the mean is
how far a sample may go from its proposal when it fits its redraw of the
data.  The same 20 tests with the tether λ of (xiii) fixed at other values:

| λ | 10 | 30 | 100 | 300 | 1000 |
|---|---|---|---|---|---|
| W₁ | 0.0472 | 0.0421 | 0.0382 | 0.0331 | 0.0343 |
| exact weight in the 90% interval of the samples | 0.94 | 0.95 | 0.98 | 1.00 | 1.00 |
| width of that interval | 0.0017 | 0.0017 | 0.0019 | 0.0022 | 0.0026 |

At 1e-3: 0.1015, 0.0865 and 0.0803 at λ = 10, 30 and 100.  The gain is on
tests with one or two peaks; with three or more it is level.  Fitting the
measured data in place of the redraws does not help (two tests: 0.045 and
0.050 against 0.037 and 0.042; `scripts/step3/fit_probe.py` →
`out/next/probe/`).

(lii) **A fit in a form that cannot go negative: built, and kept as an
option** (*measured*, 2026-12-02 and 12-03; `models/amplitude.py`,
`posterior.py`, `tests/test_amplitude.py`; `scripts/step3/compare_runs.py` →
`out/positive/compare_pos.{json,png}`, `scripts/step3/positive_readings.py` →
`out/trigger/readings.{json,png}`).
*The form.*  A = |Σ c_p / (ω − E_p)|² with complex amplitudes c_p on the
poles E_p = ε_p − iγ_p.  It is a sum of poles with residues
r_p = c_p Σ_q M_pq c̄_q, M_pq = −2πi / (E_p − Ē_q), so the forward map is the
one already there, and it is not negative whatever the amplitudes.  Checked
numerically: the identity (1e-15), the norm, the moments under the tail
conditions Σ c_p E_p^j = 0, and that a non-negative pole set gives its
residues back (6e-14).  Two things to know.  One spectrum of N poles has
2^(N−1) amplitude vectors (any zero of the numerator can be reflected), so
amplitudes are not usable as what a network draws without one fixed choice.
And the first tail condition (the amplitudes sum to zero) excludes a
Lorentzian: on single and multiple Lorentzians at β = 2 the error went from
0.04 to 0.17.  The tail condition is off.
*The fit.*  After the first fit: (1) a sample with dips above 0.1% of its
weight is fitted again with that tolerance; (2) each sample is written in
the amplitude form, starting from the positive spectrum nearest to it on its
own poles (least squares onto the sample with its dips cut off; merging the
zeros either side of a dip moves a sample by 0.48 in L¹, this by 0.07), and
fitted to its own redraw of the data; (3) a sample that the amplitude form
does not bring onto the data is kept from (1) when its dips are below 1%.
The curve, the samples and the means are then those of the positive samples.
The flags, the warnings and the intervals stay those of the first fit, and
every interval is widened to span the positive samples.
*Why the intervals span both.*  A positive form of a few poles fitted to
noisy data ends near a few sharp peaks, at the same places in every sample.
Intervals from the positive samples alone held the exact window weight 0.67
to 0.85 of the time at 90% on ACT100.
*Where it helps.*  Made where the report flags narrow features (a tenth of
the weight at the trained minimum width), W₁ of the mean against the first
fit, on the tests where it was made:

| tests | made on | ratio | worse / better by a tenth |
|---|---|---|---|
| ACT100 narrow peaks, 1e-3 | 14 of 20 | 0.48 | 1 / 12 |
| ACT100 narrow peaks, 1e-4 | 17 of 20 | 0.57 | 0 / 13 |
| line spectra, β = 8, 16, 20, error bars 1e-3 | 105 of 120 | 0.73 to 0.80 | 3 / 81 |
| line spectra, β = 8 and 20, error bars 1e-4 and 1e-5 | 60 of 72 | 0.82 to 0.89 | 0 / 26 |
| line spectra, β = 2, 1e-3 | 15 of 24 | 0.81 | 2 / 9 |
| line spectra, β = 8, 1e-2 | 20 of 24 | 0.98 | 3 / 5 |
| line spectra, β = 1, 1e-3 and 1e-2 | 42 of 48 | 0.91 and 1.19 | 22 / 10 |
| basic spectra, β = 2, 1e-3 | 30 of 70 | 1.23 | 19 / 7 |
| basic spectra, β = 8 and 16 | 14 of 210 | 1.14, 0.77, 1.03 | 4 / 5 |

On ACT100 narrow peaks the mean goes from 0.1395 to 0.0834 and from 0.0604
to 0.0377 (StochSK: 0.1568 and 0.0563, (xlix)).  The 90% intervals hold as
before (0.90 → 0.91, 0.97 → 0.97) and are 4 to 8% wider.  Of the samples
0.99 and 0.83 are nowhere negative; the largest dip of the others is 0.1%
and 0.8% of the weight (median).  The time is 1.5 times longer.  The
continuum spectra of the lattice models are not flagged (1 of 240).  With
the spectrum stated to be discrete: 0.92 over 201 line spectra, 1.06 and
1.10 at β = 1.
*Where it hurts.*  The basic spectra that are flagged are Gaussians narrower
than the data resolve (σ = 0.3 to 0.9 at β = 2, where a resolvable cell is
3.8 wide).  The first fit draws them broad, with poles at the minimum width
at different places in every sample.  The positive fit draws a few sharp
peaks.  The same happens to the ladder of lines of a Holstein atom (1.01 to
1.43 at every setting) and at β = 1.  The window weights are not harmed
(50% / 90%: 0.83 / 1.00 → 0.86 / 1.00 at β = 2).
*No reading of the first fit tells the two apart.*  Tried on 171 of the
cases above: the share of the weight at the trained minimum width (any
threshold from 10 to 80%), the share still at the lowered minimum, the
spread of the narrow poles pooled over the samples, their spread inside one
resolvable cell within a sample, their number and its scatter between
samples.  The best rule of these keeps 140 cases, 36 of them worse by a
tenth.  This is as it should be: several lines inside one resolvable cell
and a smooth peak inside it fit the data alike, and which one is drawn is
set by the form, not by the data.
*Decision.*  The positive fit is off unless asked for (`positive=True`,
`--positive`; "auto" keeps the rule of the table).  It is for spectra of a
few lines or narrow peaks.

(liii) **A second, firmer fit where nothing narrow is flagged: the default**
(*measured*, 2026-12-02 to 12-04; `posterior.py` (`FIRM_FIT`,
`FIRM_TETHERS`, `FIRM_VIABLE`), `fitting.py`, `tests/test_posterior.py`;
`scripts/step3/compare_runs.py` → `out/firm/compare_firm.{json,png}`; every
judge run again into folders named `*_F3L_60k_s1_firm`).
*The fit.*  (li) says the mean of the samples is closer to the truth on
broad spectra when the samples move less from their proposals.  After the
first fit every sample is fitted once more from the same proposal and to the
same redraw of the data, with a tether of 100 in place of 10.  A sample is
taken from the second fit when its misfit to the measured data is inside the
acceptance band.  When half of the accepted samples or more are taken that
way, the curve, the samples and the means of the report are those of the
second fit; if not, the report is that of the first fit.  The flags and the
warnings are those of the first fit.  Every interval spans both fits, so
none is narrower than without the second fit.
*Where.*  Not where the report flags narrow features: with a tether of 100
everywhere, line spectra and narrow peaks were a tenth worse.  Not with the
positive fit, a lowered width floor, zero-width lines or a count model.  A
tether of 300 and the ladder 100, 300, 1000 gave no more than 100 at error
bars of 1e-3 and worse window weights.
*Every judge again*, W₁ of the mean against the first fit alone, on the
spectra where the second fit was made:

| tests | made on | ratio | worse / better by a tenth |
|---|---|---|---|
| ACT100 Gaussian peaks, 1e-3 and 1e-4 | 39 of 40 | 0.80 | 4 / 25 |
| ACT100 narrow peaks that are not flagged | 8 of 40 | 1.08 | 5 / 1 |
| basic spectra, four settings | 234 of 280 | 0.91 | 57 / 116 |
| lattice spectra, twelve settings | 239 of 240 | 0.80 | 32 / 142 |
| line spectra that are not flagged, twelve settings | 43 of 288 | 0.995 | 4 / 4 |

ACT100 (W₁, Gaussian and narrow peaks at 1e-3, then at 1e-4): 0.0804,
0.1420, 0.0384, 0.0612, from 0.1015, 0.1395, 0.0472, 0.0604.  Against
StochSK of (xlix) (0.0913, 0.1568, 0.0287, 0.0563) the model is now lower on
12, 14, 7 and 12 of the 20 tests; Gaussian peaks at 1e-4 stay behind.  The
error of the window weights is 0.0015, 0.0014, 0.0004, 0.0003 against
0.0014, 0.0017, 0.0005, 0.0004 for StochSK.
Lattice spectra by setting: 0.65 at β = 16, 0.69 to 0.76 at β = 8 with error
bars of 1e-3 and 1e-4 and at β = 2 and 20, 0.83 and 0.88 at β = 1, 0.97 at
error bars of 1e-5, and 1.09 at β = 8 with error bars of 1e-2 (7 worse, 1
better).  Against MaxEnt the lattice ratio goes from 0.20 to 0.16 (lower on
139 of 140).  With 200 samples, as in `figures/`, W₁ on the 20 lattice
spectra is 0.068, 0.029, 0.104 and 0.072 at β = 8 with error bars of 1e-3 and
1e-4, at β = 2 and at β = 16 (0.090, 0.040, 0.132, 0.108 with the first fit
alone), and 0.343 at error bars of 1e-2 (0.302).  Basic spectra by setting: 0.87 (β = 16), 0.90 (β = 8, 1e-3),
0.97 (β = 8, 1e-4), 0.91 (β = 2); two Lorentzians 1.12, 1.26, 0.97 and 0.93
over the four settings, where the same spectrum swings from 0.5 to 2.1
between settings.
*Intervals.*  They hold the exact weight more often and are 8 to 20% wider.
The first table of the report on the 1096 spectra of (xxxix), 50% / 90%:
lattice 0.74 / 0.99 (0.64 / 0.97 before), exactly diagonalised lines 0.65 /
0.96 (the same), bands of lines 0.66 / 0.97 (0.59 / 0.96), Lorentzians,
Gaussians and pole sets 0.71 / 0.97 (0.58 / 0.94); by setting the 90%
intervals hold 0.94 to 1.00 (0.89 to 1.00).  The error of the means is the
same to the fourth decimal on lattice spectra and lines (0.0007, 0.0009),
0.0006 on the other two.  Sharp windows of the same judge: lattice 0.72 /
0.99 (0.58 / 0.97), lines 0.61 / 0.88 (the same), bands of lines 0.55 / 0.85
(0.49 / 0.82), basic spectra 0.77 / 0.98 (0.65 / 0.97).  The range from the
data alone held in 8346 of 8346 windows and is 5 to 7 times wider than the
90% interval.  With the spectrum stated to be discrete the second fit is
still made where nothing is flagged, since no zero-width lines are fitted
there.  At β = 8 and error bars of 1e-3 the first table then holds 0.80 /
0.99 on lattice spectra (0.62 / 0.99), 0.91 / 0.99 on lines (0.87 / 0.99)
and 0.81 / 1.00 on bands of lines (0.65 / 1.00).
ACT100: 0.67 / 0.97, 0.56 / 0.93, 0.65 / 0.98, 0.68 / 0.97.
On the 2304 held-out draws of the prior the samples of the second fit alone
hold 0.584 / 0.941 by the rank statistic of (xxxix) (0.578 / 0.940 with the
first fit).  The draws were run again with the intervals stored as the
report states them, which span both fits: 0.665 / 0.960 over 16920 windows;
0.70 / 0.96 below error bars of 1e-4, 0.67 / 0.97 up to 1e-3, 0.63 / 0.96 up
to 1e-2 and 0.54 / 0.92 above; 0.68 / 0.97 where the second fit is made (0.89
of the windows) and 0.54 / 0.91 where narrow features are flagged.  In the
sharp windows of the draws that are not flagged, 0.59 / 0.93 (0.50 / 0.90).
*Bands of lines* ((xxxiii); N from 4 to 512 lines, 96 bands per setting).
In the sharp windows at β = 8, for N from 16 to 256: 0.45 / 0.79 (0.36 /
0.76), at widths 11% larger; stated to be discrete 0.84 / 0.99 (0.81 /
0.98).  N = 512: 0.61 / 0.89 at error bars of 1e-4 and 0.70 / 0.93 at 1e-3
(0.44 / 0.86 and 0.57 / 0.90).  The defect of (xxxiii) is eased, not
removed.  W₁ against the first fit: 0.97 at 1e-4 (6 worse, 17 better by a
tenth), 1.02 at 1e-3 (21 worse, 10 better).  At β = 2 every band is flagged
and nothing changes.
*The cluster runs* ((xxix), (xxxv)).  The two dimers are flagged, so their
reports are the same to the digit.  The ring of four sites is not: W₁ 0.330
(0.326), 7 of 9 windows as before, and from subsets of its bins the 90%
intervals of the first table hold 0.71, 0.67, 0.84 and 0.87 at 25, 50, 100
and 200 bins (0.64, 0.59, 0.84, 0.87), with W₁ within 3% either way.
*The Holstein dataset* ((xliii)).  The same 201 of 384 cells are usable.
On them χ² / target is 1.12 (0.97; 0.73 with plain error bars, 0.68
before).  SmoQyDEAC is inside the 90% interval of the first table in 0.69 of
the windows (0.61) and MaxEnt in 0.98 (0.96); the interval is 0.0019 wide
(0.0016) against 0.0135 for the range from the data alone.  The distance of
the report's curve to SmoQyDEAC is 0.141 (0.148) and to MaxEnt 0.059
(0.066).  The range from the data alone was not computed on 26 cells, against
19: that range does not depend on the fit, the seven more are at β ≥ 14, and
the machine was more loaded in this run ((xlv)).
*The control with Gaussian bins* ((xlv)): the dimer is flagged at both
temperatures and every number is the same.
*What it does not fix, and where it loses.*  Lattice spectra at β = 8 with
error bars of 1e-2 (1.09), the eight narrow-peak tests of ACT100 that are
not flagged (1.08), two Lorentzians at two settings, bands of lines at β = 8
with error bars of 1e-3 (1.02).  The intervals are conservative now: the 50%
interval of the first table holds 0.65 to 0.74 of the time.  No reading of the data
says where: the change of the median misfit to the measured data between
the two fits against the change of W₁, over 168 cases, has a correlation of
−0.04.  With `--positive` asked for and not viable on a case, the second
fit was still made and was worse on one case each (1.11, 1.17); the second
fit is now skipped whenever the positive fit is asked for.
*Cost.*  One more fit: 15 s → 24 s per basic spectrum, 1 to 3 min on ACT100.
*Layout.*  The fit stage of the report (proposals, the fit of each sample to
its redraw, the lowered floor, zero-width lines, the positive fit, the second
fit) is now `poleflow/fitting.py` (`fit_samples`, `FitOptions`, `FitResult`);
`posterior.py` keeps the constants, the tables and the warnings.  Twenty
reports made before and after the move (ACT100, exact lines and lattice
spectra, DQMC bins, error bars of 1e-5; default, discrete, positive, one fit)
are equal to the last bit in every array.

(liv) **Exact lattice and line spectra against the solvers of ACFlow**
(*measured*, 2026-12-03 and 12-04; `scripts/acflow/exact_spectra.py`,
`scripts/acflow/solve.jl` → `out/acflow/exact_b8_n1e-3_score.{json,png}`,
`out/acflow/exact_b8_n1e-4_score.{json,png}`,
`out/acflow/exact_b16_n1e-3_score.{json,png}`,
`out/acflow/exact_b2_n1e-3_score.{json,png}`).
*Why.*  (xlix) put the report next to StochSK on ACT100 only, which is
Gaussian and narrow peaks at β = 20.  The lattice and line spectra with
exact answers are the other half of the claim.
*Set-up.*  The 20 lattice and 24 line spectra of the judges, G(τ) with white
noise equal to the error bar.  ACFlow with the settings of the package, a
flat default model, a linear mesh of 3001 points on ±30; StochSK and MaxEnt.
The report at its defaults with 64 samples.  W₁ is taken on the weight between −30
and 30 for every method; the window error is the mean error of the weight in
the report's own windows.

| spectra, error bar | W₁: report | StochSK | MaxEnt | window error: report / StochSK / MaxEnt |
|---|---|---|---|---|
| lattice, β = 8, 1e-3 | 0.076 | 0.254 | 0.327 | 0.0015 / 0.0034 / 0.0042 |
| lattice, β = 8, 1e-4 | 0.035 | 0.137 | 0.153 | 0.0003 / 0.0008 / 0.0012 |
| lines, β = 8, 1e-3 | 0.234 | 0.344 | 0.363 | 0.0014 / 0.0029 / 0.0041 |
| lines, β = 8, 1e-4 | 0.153 | 0.171 | 0.165 | 0.0004 / 0.0005 / 0.0008 |
| lattice, β = 16, 1e-3 | 0.087 | 0.217 | 0.351 | 0.0012 / 0.0027 / 0.0041 |
| lines, β = 16, 1e-3 | 0.208 | 0.341 | 0.411 | 0.0015 / 0.0027 / 0.0050 |
| lattice, β = 2, 1e-3 | 0.085 | 0.418 | 0.418 | 0.0013 / 0.0029 / 0.0026 |
| lines, β = 2, 1e-3 | 0.410 | 0.395 | 0.445 | 0.0019 / 0.0021 / 0.0026 |

Lattice: the report is lower than StochSK on 20 and 19 of 20 in W₁ and on 19
of 20 in the window error.  Lines at 1e-3: StochSK failed on 2 tests; on the
22 it finished the report is lower on 19 (0.261 against 0.344) and on 18 in
the window error.  Lines at 1e-4: StochSK failed on 3; on the 21 it finished
the report is lower on 8 in W₁ (0.184 against 0.171) and on 12 in the window
error.  There the three methods are level.
β = 16: on lattice spectra the report is lower than StochSK on 19 of 20 in
W₁ and on 17 in the window error; on line spectra StochSK failed on 2, and
on the 22 it finished the report is lower on 17 in both (0.234 against
0.341).  β = 2: on lattice spectra lower on 20 of 20 in W₁ and on 18 in the
window error; on line spectra StochSK finished all 24 and has the lower mean
W₁ (0.395 against 0.410), the report being lower on 13 in W₁ and on 14 in the
window error.  Against MaxEnt at β = 2 the report is lower on 15 and 18 of
24.  Level again, as in the judge of the report at β = 2.
*The mesh.*  ACFlow's result depends on the mesh.  On ±20 at 1e-3: StochSK
0.212 (lattice) and 0.270 (lines, no failures), MaxEnt 0.257 and 0.337; the
report is still lower on 20 of 20 and on 17 of 24.  MaxEnt on ±12: 0.210 and
0.288.  The report has no mesh.
*Time per test* at β = 8: 17 to 68 s for the report, 13 to 20 min for
StochSK, 1 to 3 s for MaxEnt.  The report took 75 and 167 s at β = 16 and 8
and 11 s at β = 2.  The machine slept during the StochSK runs at β = 16 and
2, so their times are not quoted.
*The intervals in these runs.*  The noise here is independent from one time
to the next and of one size at every τ, and no covariance is given; the
judges of the report draw correlated noise and give its covariance.  The 50%
and 90% intervals of the first table held the exact weight

| setting | lattice | lines |
|---|---|---|
| β = 8, 1e-3 | 0.56 / 0.93 | 0.52 / 0.89 |
| β = 8, 1e-4 | 0.71 / 0.96 | 0.57 / 0.91 |
| β = 16, 1e-3 | 0.62 / 0.92 | 0.48 / 0.88 |
| β = 2, 1e-3 | 0.56 / 0.97 | 0.50 / 0.89 |

against 0.99, 0.99, 0.99 and 1.00 (lattice) and 0.96, 0.94, 0.94 and 0.95
(lines) at 90% in the judge at the same settings.  So with this noise the
intervals hold at about their stated level, inside the ±0.03 of gate (3), and
are not conservative.  The runs were made without the range from the data
alone; twelve of the line tests at β = 2 made again with it have the same
windows and no interval wider (the range only cuts), so the count is not
raised by it.  The note of the report now gives this range too.
*Reading.*  On continuous spectra the margin over StochSK is a factor of 2.5
to 5 in W₁ and 2 to 3 in the window error.  On line spectra it is 1.3 to 1.5
at error bars of 1e-3 at β = 8 and 16, and nothing at 1e-4 or at β = 2.

(lv) **The tool in the hands of someone who knows only the README**
(2026-12-04).  A fresh clone at f812ca2, a new environment, the checkpoint
file alone, and nothing but the README, `figures/README.md`, CONTRIBUTING and
the help of the command.  About 60 runs: the example of the README, ten smooth
spectra with exact weights, and two dozen faulty inputs.

*What held.*  The example of the README comes out to every printed digit, from
the command and from Python, and twice the same.  Its exact weights are those
the README quotes.  On ten sets of bins from one to three Lorentzians (β = 8,
200 bins, error bar 5e-4) every run made the second fit and none warned: the
90% intervals held 76 of 76 windows of the first table and 70 of 70 with sharp
edges, the 50% intervals 57 and 59, the range from the data alone every one.
The area of the mean curve was the exact weight inside the grid to 0.001.
A transposed file, a NaN, a spin-summed G, too few bins and bins written with
too few digits were refused or warned about with the reason.

*What was wrong, and is changed.*
- The sum rule was held to 0.005 whatever the error bars.  Bins with
  independent noise at τ = 0 and τ = β were refused in 8 of 20 noise seeds at
  an error bar of 5e-3 on the mean, and 14 of 20 at 1.5e-2, with advice that
  could not help; the same data ran from Python without a word.  The sum is now
  allowed four standard errors of itself over the bins (at least 0.005, at
  most 0.1), as the test of the time grid already did.  In DQMC the sum is 1 in
  every bin and nothing changes.
- The band table is a second file beside the checkpoint, and nothing said so.
  With the `.pt` alone the second table states plain quantiles.  The report
  and `poleflow info` now say when the table is missing, and it can be written
  into the `.pt` (`scripts/step3/pack_checkpoint.py`).
- β = 30 gave no warning: the check allowed 0.45 to 2.2 times the trained
  range, a margin left from checkpoints trained at one β.  The warnings now
  fire at the edges of the trained range.
- Two sets of numbers printed by the report were not those of the README.  The
  note under the first table gave the numbers of the first fit alone (0.94 to
  0.97, 0.89 to 1.00 by setting); at the defaults they are 0.96 to 0.99 and
  0.94 to 1.00 ((liii)), and the note now gives each where it applies.  The
  warning about bins far from Gaussian pooled the runs with and without the
  statement that the spectrum is discrete; it now prints the range of the
  report at hand: 0.67 to 0.98 in the first table and 0.57 to 0.76 with sharp
  edges at the defaults, 0.62 to 0.89 and 0.60 to 0.95 stated discrete
  (`out/dqmc/bin_count_F3L_60k_s1_firm`, the two runs at β = 8, 25 to 200
  bins).  The third set, 0.92 to 0.98 with the statement against 0.70 to 0.92
  without, is right: it is the range over the twelve settings of (liii), where
  the README gave only the pooled values.
- With `--discrete` the report said "100% of the weight is on zero-width
  lines" for the dimer.  That was the median sample; the mean over the
  samples is 0.83.  Both are printed.
- `report.npz.json` held bare NaN and infinities, which strict readers
  reject.  The help listed the options of the latent-variable model among the
  others and described a figure the command does not draw.  Scripts held the
  path of one machine.  The index of `figures/` put four figures under the
  wrong heading.  All changed; the README gains the second file of the
  checkpoint, the unpublished state of the weights and of the recipe, the
  options the messages point to, the names of the saved arrays, and what the
  first table's edges are.

*What stays.*  No checkpoint is published, so nothing of the Usage section
runs from a fresh clone, and the training recipe is not one command.  With a
wrong β the report comes out rescaled and silent; the data do not say what β
is.  With edges chosen by the user on the DQMC dimer (−3, −1, 1, 3) the 90%
interval held 3 of 5 windows, the centre one missed by 0.010; the run carries
the warning about its bins and the range from the data alone held all five.

(lvi) **Training from a pool of stored labels** (2026-12-21 and 2026-12-22).
*Why.*  Building a batch took 134 of the 194 ms of a training step on the
laptop's GPU (`out/step3/timing/on_the_fly_2k.pt.run.json`): the labels were
drawn, diagonalised and checked for positivity on one CPU core at every step.
A larger model on a faster GPU would have waited for its data.

*What was built.*  `scripts/train/build_label_pool.py` stores the labels once:
4,000,000 pole motifs, 1,000,000 exact models and 10,984 entries of the bank
over the ten temperatures, with 5% more of each kind held out of training
(18 minutes, 1.3 GB).  `train_flow.py --pool` draws from it and computes the
spectrum, G(τ) and the noise on the device.  A batch takes 10 ms, a step
68 ms (`pool_2k.pt.run.json`), and a full training of 60,000 steps 73 minutes
at 72 ms per step.  The wall time of the short pool run (459 s) is not
explained by its steps (136 s) and is not used.

*Same distribution.*  Nine quantities of the spectra and of G(τ) at each of the
ten temperatures, 25,600 spectra per source, by the Kolmogorov–Smirnov test:
the generator against the pool gives p < 0.05 in 4 of 90 tests and a largest
distance of 0.053; the generator against itself with another seed gives 5 of
90 and 0.049.  The shares of the four kinds of label agree within 0.004
(`out/step3/pool/results/pool_vs_generator.txt`).

*What went wrong first.*  The first model from the pool, `F3Pfit_60k_s1`,
looked worse: a loss of 0.1811 against 0.1733 to 0.1735 for the three seeds of
the published recipe.  The loss is measured in standardised coordinates, and
the recipe fits that standardisation on the first 8 batches of a run.  Another
path of the data gives other batches, so another unit of the loss.  The losses
of two runs with different standardisations cannot be compared, and this one
says nothing about the quality of the model.  With a pool the standardisation
is now fitted on the pool, 8192 labels per temperature, so models of every
size share it; `--coords-from` copies it from a checkpoint.  The run record of
this model carries the name and the output path of the next one, because the
files were renamed after the training.

*Like for like.*  `F3P_60k_s1` is trained from the pool with the
standardisation of `F3L_60k_s1`.  On the same batches and the same draws of
the noise (200 batches of 128, one standard error 0.0015;
`out/step3/pool/results/loss_same_batches.txt`):

| model | labels | loss, generator | loss, pool held out |
|---|---|---|---|
| `F3L_60k_s1` | on the fly | 0.1733 | 0.1774 |
| `F3L_60k_s2` | on the fly | 0.1735 | 0.1765 |
| `F3L_60k_s3` | on the fly | 0.1734 | 0.1767 |
| `F3P_60k_s1` | pool | 0.1728 | 0.1780 |

Only the pool model is held out of the last column: the others saw all the
entries of the bank.  Calibration on draws of the prior agrees: samples of the
flow 0.709 / 0.966 against 0.708 / 0.963, after the fit 0.577 / 0.922 against
0.568 / 0.921, median error of a weight 0.040 against 0.043 (2304 and 2016
truths).

*Gates.*  Each against
`F3L_60k_s1` with the same fit.  ACT100: W₁ 0.074 / 0.135 at error bars of 1e-3
and 0.039 / 0.062 at 1e-4 (Gaussian / narrow peaks) against 0.080 / 0.142 and
0.038 / 0.061.  Basic spectra: W₁ within 15% on each of the 28 rows; three
Gaussians at β = 8 and 1e-4 go from 0.90 to 1.03 of MaxEnt's error, inside the
interval of both; one and two Gaussians there stay behind MaxEnt (1.84 and
1.64 times its error).  Bands of 4 to 512 lines: W₁ within 0.01, coverage
different in both directions.

Lines at twelve settings: the error over all settings is 0.98 to 1.00 of the
other model's (`out/compare_F3P_60k_s1.json`).  Windows as wide as the
resolution, 1096 spectra: the 90% intervals hold the exact weight in 0.96 to
0.99 of the windows by group, each within 0.01 of the other model.  DQMC
clusters over 25 to 400 bins: the dimers agree (W₁ up to 5% larger when the
lines are stated), the ring holds 0.75 of the sharp windows against 0.64
(`out/dqmc/bin_count_F3P_60k_s1/pooled_vs_F3L_60k_s1_firm.txt`).  Gaussian
bins: level or better.

*Holstein dataset, worse.*  384 cells, W₁ to DEAC 0.279 against 0.291, but the
samples miss the data (χ² above 3) in 75 cells against 62.  52 cells are missed
by both.  They are cold and strongly coupled, with error bars near 1.5e-5;
DEAC and MaxEnt do not fit them either.  In most cells missed by one model
only, the other fits with 1 to 10 of its 64 samples, so chance was tested: the
85 cells again with another seed of the samples
(`out/dqmc/holstein_seeds/compare_draw10.txt`).  63 against 46 are missed, 24
by the pool model only and 7 by the other only (sign test p = 0.003).  It is
not the draw.  The other two trainings of the recipe on the fly were then put on
the same cells and the same seed (`compare_models_draw10.txt`):

| model | labels | cells missed, of 85 | against the pool model, sign test |
|---|---|---|---|
| `F3L_60k_s1` | on the fly | 46 | p = 0.003 |
| `F3L_60k_s2` | on the fly | 51 | p = 0.017 |
| `F3L_60k_s3` | on the fly | 56 | p = 0.23 |
| `F3P_60k_s1` | pool | 63 | |

One training from the pool does not separate the recipe from the training, so
two more were made, with the settings of `F3P_60k_s1` and the seeds 2 and 3
(65 minutes, and 127 with the fits of the first running beside it):

| model | labels | cells missed, of 85 | samples accepted |
|---|---|---|---|
| `F3P_60k_s1` | pool | 63 | 0.066 |
| `F3P_60k_s2` | pool | 50 | 0.086 |
| `F3P_60k_s3` | pool | 48 | 0.084 |

It is the training, not the pool.  The three from the pool miss 53.7 cells on
average and the three on the fly 51.0 (difference 2.7 ± 5.5, Welch test
p = 0.66).  `F3P_60k_s1` is worse than the two others from its own pool
(p = 0.024 and 0.003).  The cells were chosen because `F3P_60k_s1` or
`F3L_60k_s1` missed them, which counts against these two; without them the
pool has 49.0 and the generator 53.5.  Three against three cannot exclude a
difference of a few cells.

22 cells are missed by all six models, 56 by some and 7 by none at this draw.
A verdict on one training from cells near the limit is not a verdict on a
recipe: a recipe is compared over three trainings from now on.
`F3P_60k_s2` and `F3P_60k_s3` have not been through the gates.

*The training data, compared in full* (2026-12-23).  The nine quantities above
were read one at a time, on the CPU, with the generator of the day.  Four
further tests (`out/step3/pool/results/`):

- The generator has not changed.  The code of 25 November, before the training
  of `F3L_60k_s1`, and today's give the same 200 batches bit for bit from the
  training seed (`same_code.txt`).
- Repeats.  The stream of indices of `F3P_60k_s1` was replayed (`repeats.txt`).
  Its 7,680,000 draws hold 2,861,307 different labels: 2,314,219 motifs, 1.49
  draws each, 536,104 exact models, 1.43 draws each, and 10,984 entries of the
  bank, 315 draws each.  On the fly every motif and exact model is new, about
  4.2 million, and the bank is repeated as often.  Noise and time grid are new
  at every draw in both.
- A classifier on the labels and G(τ), 100,000 examples per source at β = 12,
  16 and 20, cannot tell motifs and exact models apart (area under the curve
  0.494 to 0.505, one standard error 0.003).  On the bank it reaches 0.513 to
  0.523: the pool holds out 562 of 11,546 entries, which would allow 0.525
  (`near_cells.txt`, `split_*.txt`).
- Near the 85 difficult Holstein cells both sources have the same number of
  examples (992 against 999 and 977 in the closest 1%), and the entries held
  out are not closer than the others (5.0% of the 20 closest, 4.9% of the
  bank; `held_near.txt`).

The difference that is left is the repeats and the 562 entries.  The three
trainings from the pool show no loss from them on the difficult cells.

*Found on the way, in both sources.*  G(τ) is computed in single precision on
the GPU.  The error is 4e-7 in the median and up to 3.5e-5 for rare labels,
above the smallest error bar of the training, 1e-5 (`device_path.txt`).
The closest of 100,000 examples is 5.6e-4 away from a difficult cell (root
mean square, median over the cells), whose error bars are about 1.5e-5.

*What went wrong in the gates.*  The Holstein gate failed at its start: the
link to `Data` was missing after the move of the repository.  The range from
the data alone has a limit in seconds, and on a full machine 292 of 660
windows at β = 20 and an error bar of 1e-5 were given up.  The splitting of
that setting was checked on a case that never came near the limit.  The range
does not use the model: in the 8054 windows solved in both runs it agrees
within 3e-7, so the run of `F3L_60k_s1` supplies the missing ones, and the
exact weight is inside in all 292
(`out/step3/resolved_F3P_60k_s1/judge_rerun_b20/ranges_vs_december.txt`).  A
user with a busy computer loses ranges in the same way; the limit is still to
be changed.

(lvii) **Where a report spends its time** (2026-12-22).  Both bundled DQMC
runs, 200 samples, under a profiler.  The machine was loaded by the gates and
the output was not kept, so these are shares to be measured again, not times.
The least-squares fit of the samples is 71 to 76% of a report and the network
3 to 5%.  One function, `PoleGreens.jacobian`, is 44 to 51%, called 700 to
1000 times.  About 60% of the processor time of the judges was system time,
which points to the large arrays the function allocates at every call; that
cause is not tested.  The kernel has numerical rank 37 to 53, and the product
through its factors was 2.6 to 4 times faster with a relative difference of
1e-15.  Measured again on a quiet machine with a clock around each stage, the
fit is 64 and 71% of the two reports and the range from the data alone 30 and
25% (`out/speed/timing.txt`).

(lviii) **The fit made faster, with the same answers** (2026-12-22).  Three
changes to the least-squares fit, none to what it minimises.  (a) The
Jacobian integrates p = δ/D, q = γ/D, p² − q² and 2pq, of which every
derivative is a combination, a block of poles at a time in memory that is used
again.  (b) The kernel is a product of two factors cut at rounding (rank 11 to
95 for β = 1 to 20 and 11 to 401 time points).  (c) Samples that have
finished, or whose last step was rejected, are not evaluated again.

*Accuracy.*  G and the Jacobian agree with the plain formulas to 1e-14 at seven
grids; one call takes a half to a fifth of the time
(`out/speed/kernel_check.txt`).

*Time.*  Old and new code in turn on a quiet laptop (Apple M5 Pro, three
threads), median of five reports (`out/speed/timing.py`, `timing.txt`): the
Holstein run 36.2 → 20.2 s, the dimer at β = 8 84.3 → 38.6 s.  The fit alone
goes 23.0 → 7.1 s and 59.8 → 14.0 s, and system time 28.9 → 4.3 s and
68.6 → 5.7 s, which agrees with the large arrays being its cause.  The difficult
Holstein cell (β = 20, 64 samples) goes 320 → 250 s, the fit 134 → 70 s (two
reports with the new code); the range from the data alone takes 180 s of it
(`timing_difficult_new.jsonl`).  With the
gates running the same reports took 70 → 41 s and 137 → 79 s.  The largest part
of a report is now the range from the data alone (10.6 and 21.2 s).

*Same answers.*  The full suite of tests passes.  The first cases of three
gates were run again and set beside the stored run of `F3P_60k_s1`
(`out/speed/compare_gates.txt`): W₁ changes by at most 3e-8 on 56 basic
spectra and 8 tests of ACT100, and by at most 3e-4 on 48 bands of lines.  The
fit follows rounding: in the bands one sample in each of
three reports, of 96 reports, ends elsewhere.  The largest change of a stated
interval is 0.003 of the weight, no exact weight moves in or out of an
interval (1344 checks) and no flag changes (`out/speed/stated_changes.txt`).
A cold, strongly coupled cell of the Holstein dataset (β = 20, 2 of 64 samples
accepted) gives the same window weights to 1e-16.

*What went wrong.*  The first comparison of the basic spectra differed by up to
0.09 in W₁.  The slice was at fault: the seed of the noise is 100 plus the
number of the case in the whole list, and a shorter list gives a case other
noise.  A slice of a judge must keep the numbers of the cases
(`out/speed/basic_slice.py`).

**Gates for calling it shippable**, and where seed 1 stands (2026-11-25,
after (xxiv)):
(1) known-answer W₁ at or below MaxEnt on every family — *met on the ten
lattice families at five settings; on line spectra ahead of MaxEnt at
β = 8, noise 1e-3 and 1e-2 and at β = 16, level at β = 8, noise 1e-4
(0.97 [0.85, 1.11]) and at β = 2 (1.09 [0.97, 1.22]) once the fit lowers
the floor ((xxii), (xxiii))*; (2) a
leave-families-out arm — *done with eight families withheld at once: 5%
worse on the five lattice families never seen (1.05 [1.03, 1.08]; still
0.48 of MaxEnt's error), no measurable cost on the three line families, the
real DQMC dimer unchanged ((xxiv))*;
(3) coverage within ±0.03 of nominal per noise band and per β — *met on
draws of the prior by the intervals as the report states them (fresh 288
truths: 0.52 / 0.90, per noise band 0.50–0.53 / 0.88–0.92; earlier: by β
0.49–0.51 / 0.90–0.91, by repetition 0.48–0.52 / 0.88–0.92), and pooled on
100 exact lattice spectra (0.50 / 0.89), where two settings are low at the
90% level (0.81 at β = 8, noise 1e-4; 0.84 at β = 2).  On exact line
spectra: met where narrow lines are flagged (0.54 / 0.92, (xxiii)), not met
where they are not (0.29 / 0.64, (xxii)); the bracket from the data alone
holds in every window*;
(4) data-fit rank 0.45–0.55 — *0.49 pooled, 0.43 below
error bars of 1e-4*; (5) the suite no worse than the banked run — *met
(0.0295 / 0.0627 against 0.0296 / 0.0833); 7% behind F_60k at equal
tether at 1e-3*; (6) three training seeds — *met: 0–2% apart on lattice
spectra, 1–6% on line spectra, same verdict against MaxEnt at every
setting, seed 1's band table transfers ((xxi))*;
(7) a real DQMC run of a model with a known spectrum — *done: below MaxEnt
and the VAE, the upper satellite and its neighbour window outside their
intervals by 0.01 in weight*.
Since (xxv) the candidate for release is the retrained `F3L_60k_s1`; the
gates above are stated for `F3_60k_s1`.  For the candidate, after (xxxi):
(1) lattice below MaxEnt on 17–20 of 20 at every one of twelve settings,
the seven at the edges of the range included ((xxviii)); line spectra ahead
at eight (β = 8 with noise 1e-5, 1e-3 and 1e-2, β = 16, β = 20 with noise
1e-3 and 1e-5, Δτ = 0.02, β = 1 with noise 1e-2), level at four (noise
1e-4: 0.91 [0.79, 1.05]; β = 2: 1.11 [1.00, 1.23]; β = 1 with noise 1e-3:
0.93 [0.85, 1.00]; Δτ = 0.5: 0.91 [0.76, 1.10]) and behind at none, since
the fit has zero-width lines ((xxxi); β = 8, noise 1e-5: 1.56 → 0.64
[0.45, 0.92]); with the spectrum stated to be discrete, ahead at eleven
and level at β = 2 (0.89 [0.75, 1.06]);
(2) done for this recipe: 4% worse on the five lattice families never seen
(1.04 [1.01, 1.07]), nothing measurable on the three line families
((xxxvii)); (3) met on unflagged prior draws (0.50 /
0.90 held out), on lattice spectra pooled (0.48 / 0.91 and 0.49 / 0.90 at
the edges; by setting 0.79 to 0.99 at the 90% level, the low ones at noise
1e-5 and 1e-4 with misses below 0.005 of the weight) and on flagged line
spectra (0.55 / 0.90 over the twelve settings, (xxxi)); on the line spectra
the report cannot flag, a seventh of them, *not met as it stands* (0.32 /
0.62) and met at the 90% level when the user states that the spectrum is
discrete (0.68 / 0.95; flagged ones 0.80 / 0.96 at 0.6 of the width, (xxx),
(xxxi));
(4) 0.50 pooled, 0.44 below error bars of 1e-4 and 0.56 between 1e-3 and
1e-2; (5) met (0.0299 / 0.0638); (6) three seeds, within 1% of each other
through the report, the same spectra flagged on 114 to 115 of 120, seed 1's
table transfers to both ((xxvii), (xxxvii));
(7) three runs ((xxvi), (xxix)): dimer at β = 8, W₁ 0.319 against MaxEnt's
0.777, 7 of 7 windows (with the statement 0.291, 5 of 7, the misses 0.01 of
the weight); ring of four sites 0.326 against 0.657, 4 of 7 windows (7 of 7
with the statement); dimer at β = 2 0.413 against 0.350, 7 of 7 (with the
statement 0.331, 7 of 7).
The command a user runs exists since 2026-11-25: `poleflow continue` gives
the posterior report for a flow checkpoint (`posterior.continue_measured`),
and reproduces the dimer judge's report to the digit.  No checkpoint is
published.
Added 2026-11-27, from testing the report as a stranger would use it:
gate (3) is *not met* on bands of many unresolved lines ((xxxiii): 0.35 /
0.75 from 16 to 256 lines at β = 8, no warning), nor from subsets of the
bins of the DQMC runs at β = 8 ((xxxv)); on Lorentzians, Gaussians and pole
sets it is met and conservative ((xxxvi): 0.64 / 0.97).  Gate (1) on a
single Gaussian at error bars of 1e-4 is not met (MaxEnt 2.35 times more
accurate, (xxxvi)), and the W₁ ratios to MaxEnt are tail-sensitive: on
window weights the lattice ratio is about 0.5 at β = 8 and 16 and 0.8 at
β = 2.  The model is not approved for release as it stands.
Added 2026-11-29, after (xxxix)–(xliv): the report now leads with windows
whose weights the data fix.  In them gate (3) is met or conservative on
every family judged, the bands of lines included (0.58–0.64 / 0.94–0.97
pooled per family, 0.89 to 1.00 by setting, 1096 spectra), and on ACT100
(0.50–0.65 / 0.87–0.94).  The defect of (xxxiii) stays in the sharp windows,
which the report prints second with a sentence that they rest on the prior.
The lattice intervals of the sharp windows were never short at small error
bars ((xl): 0.586 / 0.970).  Gate (7) in the new windows: 8 of 9, 7 of 9 and
5 of 5 at the 90% level, the range from the data alone 23 of 23.
Open: the fitted samples carry negative spectral weight, up to 13% on sharp
lines, and the restraint that removes it costs coverage there ((xliv)); on
the Holstein dataset the report is usable on half the cells and SmoQyDEAC is
inside its 90% intervals 0.60 of the time ((xliii)).  The model is not
approved for release as it stands.
Added 2026-11-30, after (xlv)–(xlvii): the restraint on negative weight is
off, every judge was run again on the code as it is, and the code was read a
second time.  Gate (3) in the first table of the report: met or conservative
on every family with exact answers (0.58–0.64 / 0.94–0.97 pooled, 0.89 to
1.00 by setting) and on ACT100 (0.52–0.68 / 0.90–0.97); on the measured bins
of the three cluster runs 8 of 9, 7 of 9 and 5 of 5 at 400 bins, the misses
by 0.003 of the weight or less.  From subsets of the bins ((xlv)): at β = 8
0.84 to 0.98 from 100 bins, and short on the ring at 25 and 50 bins (0.64,
0.59), where the report warns on every subset; on the dimer at β = 2, with
five windows, 0.67 to 0.93 at the defaults and 0.93 to 1.00 with the
statement that the spectrum is discrete, which the report asks for on every
subset.
The range from the data alone held the exact weight in every window judged
(8333 on spectra with exact answers, 800 on ACT100, all windows of the
cluster runs at every bin count).  Not met, and stated in the README: the
sharp windows on line spectra the report cannot flag (0.35 / 0.62; 0.69 /
0.95 with the statement) and on bands of unresolved lines (0.36 / 0.76; 0.81
/ 0.98); gate (1) on a single Gaussian at error bars of 1e-4; runs in an
ordered phase, where the report warns and gives no answer to rely on (201
of 384 Holstein runs are usable); negative weight in single samples, up to
13% on sharp lines.  Nothing found is left without a fix, a warning in the
report or a line under Known limits.  The checkpoint is not published;
release awaits approval.
Added 2026-12-04, after (xlviii)–(liv): the report makes a second, firmer
fit where nothing narrow is flagged, and every judge was run again with it
((liii)).  Gate (1): W₁ of the mean is 0.8 of what it was on lattice spectra
and on the Gaussian peaks of ACT100.  Against StochSK of ACFlow the model is
lower on both kinds of ACT100 peaks at error bars of 1e-3, level on narrow
peaks at 1e-4 and behind on Gaussian peaks at 1e-4 (0.038 against 0.029); on
exact lattice spectra it is 2.5 to 5 times lower, on exact line spectra lower
at 1e-3 at β = 8 and 16 and level at 1e-4 and at β = 2 ((liv)).  Gate (3) in the first table of the
report: conservative on every family with exact answers (0.65–0.74 /
0.96–0.99 pooled, 0.94 to 1.00 by setting), 0.67 / 0.96 on the held-out
draws of the prior, 0.56–0.68 / 0.93–0.98 on ACT100, 0.48–0.71 / 0.88–0.97
with independent noise of one size on the exact spectra ((liv)); the three cluster runs
at 400 bins as before (8 of 9, 7 of 9, 5 of 5); from subsets of the bins the
ring at 25 and 50 bins is at 0.71 and 0.67 (0.64, 0.59).  The range from the
data alone held the exact weight in every window judged (8346 on spectra
with exact answers, 800 on ACT100, all windows of the cluster runs).  Not
met, and stated in the README: the sharp windows on line spectra the report
cannot flag (0.42 / 0.66; 0.74 / 0.95 with the statement) and on bands of
unresolved lines (0.45 / 0.79; 0.84 / 0.99); gate (1) on a single Gaussian
at error bars of 1e-4 and on the Gaussian peaks of ACT100 at 1e-4 against
StochSK; the places where the second fit loses (lattice spectra at error
bars of 1e-2, two Lorentzians); runs in an ordered phase (201 of 384
Holstein runs are usable); negative weight in single samples.  The fit stage
is its own module and reports are unchanged by the move.  The checkpoint is
not published; release awaits approval.

**Step-2 build (1): the smooth-family label bank — built, judged,
pinned** (*measured*, 2026-08-27).  `data/label_bank.py` +
`tests/test_label_bank.py` (10 tests) + `scripts/step2/
build_label_bank.py`; the bank is 1280 labels (256/family, seed 1,
β ∈ [2, 20], P_max = 12) with report, judge arrays and three figures in
`out/step2/`.  The canonical protocol is module constants, and every
clause was forced by a measurement: (i) exact Matsubara data from
closed-form Stieltjes transforms (Faddeeva w for Gaussian components;
Gauss-Legendre with the edge-absorbing u = D sinθ substitution for the
broadened semicircle/box; verified to 1e-15 against brute force — no
τ-grid, no spline transform, no noise); (ii) the fit lives in the
decoder's constrained output space (softmax a, centred-tanh b, width
floor) inside a hard parameter box — two ghost-pole failures are on
record: an unconstrained-sum fit parked 4% of the weight invisibly, and
a softmax'd-but-unbounded fit parked 1e-3 of weight at |ε| ~ 1e20,
invisible in the Matsubara residual (3e-7) but a 1e-3 error in G(0);
(iii) AAA supplies *seeds only* — its interpolation stopping rule says
nothing about the causal-pole-sum error (interpolation at 1e-12 with
the causal subset stuck at 1e-1 for Gaussian tails at β ≥ 8); each
rank rung 1…12 is an analytic-Jacobian trust-region fit
(finite-difference-verified); (iv) the **smoothness budget**: the pure
data objective returned spike combs — floor-width poles peaking 10×
above a smooth truth at residual 1e-7, caught by the rendered overlays
— so every polish carries a mollified-A block at the resolution scale
π/β whose weight descends a homotopy, and the label is the smoothest
fit whose PURE Matsubara residual meets max(1e-6, 1.5× the rank's own
floor).  A fixed weight fails both ways (0.5 alone cost 1e-4–8e-3 in
data fidelity; a pure re-polish afterwards re-sharpened the spikes),
and stopping the ladder at the first in-budget rung cost 2–3× in W₁;
(v) dips bounded, not banned: > 0.5% negative weight triggers a
re-polish under a tightened asymmetry cap — post-hoc b-shrinking cost
17× in residual; merges are fidelity-gated (a stacked pair at one
centre can BE the minimal representation).

**The label A-fidelity floor is the residue-phase bound, NOT
information content** (*measured*, 2026-09-01, forced by the user's
challenge against Zhang & Gull PRB 110, 035154 / arXiv:2504.01163).
The papers reconciled first: arXiv:2504.01163 fits poles to A(ω) GIVEN
on the real axis (1e5 real-frequency points — no continuation; 1e-12
with 9–19 poles), and PRB 110, 035154's own Fig. 2 splits by spectral
type — the near-exact recoveries are its *discrete* (pole-representable)
cases, matching our step-1 exact-recovery tests, while its *continuum*
case reaches err(A) ≈ 1e-3 (L1) at machine-precision ε with M = 11
free complex poles, β = 200, N_ω = 2001.  Then the decisive local
experiment: on OUR truths at β = 8 with only 64 Matsubara points,
UNCONSTRAINED Prony (free complex residues, no cap, no floor) reaches
machine data-residual (1e-12–1e-13) with 7–8 poles and L1(A) =
1e-3 (gauss pair) / 0.014 (semicircle) / 0.016 (box) — so the noiseless
data DOES pin A down, and the earlier "null-space" reading of the label
wiggles was wrong in emphasis.  What binds is the SPE residue
constraint set, isolated dial by dial: the width floor does NOT bind
(free pole depths ≥ 0.11 vs floor 0.041); rank does NOT bind (free fits
use ≤ 8 ≤ P_max); positivity barely binds (free weights all positive,
Σa = 1, dips ≤ 1e-3).  The binding constraint is **|b| ≤ a**: optimal
band-edge poles carry |b|/a ≈ 1.9–2.1, and Gaussian bulk wants
dispersive-dominant poles (b finite as a → 0) that the decoder's
b = a(t − ⟨t⟩ₐ) map cannot express at any cap.  Cap isolation on the
floor-broadened semicircle (t_cap 0.5 / 1.0 / 2.5, all else fixed):
L1 0.187 / 0.041 / 0.014 with residual 4.9e-7 / 1.1e-7 / 7.1e-14 and
negative weight 8.3e-4 / 1.6e-5 / 1.7e-5 — the cap alone recovers
free-fit quality for edge-type spectra WITH positivity essentially
intact.  Consequences: (i) the bank v1 labels stay as built — they are
capacity-matched to the CURRENT decoder, and a label the decoder cannot
emit teaches an unreachable target; (ii) the residue-phase bound is now
a measured expressiveness ceiling of the architecture itself (plausibly
part of the Holstein manifold-floor 24.0 story) and joins the deferred
arms as a candidate: raise the asymmetry cap jointly in the decoder
constraint layer, the pole prior, and the label protocol — one
variable, its own A/B, dips still bounded by the exact certificate at
the standing 0.5% tolerance.

**The candidate residue map, designed and measured** (*measured*,
2026-09-01, follow-up).  Broad sampling first killed the naive option:
free Prony sets are NOT safe to adopt — for Gaussian-bulk and
pseudogap truths the machine-precision representation uses poles with
large NEGATIVE spectral weight (a down to −5.9 behind cancellations),
brittle as targets and meaningless as OT mass; only the edge families
come out all-positive (their transforms are Markov-function-like).
The safe candidate keeps the mass doctrine and decouples only the
dispersive channel: a = softmax (positive, Σa = 1), γ ≥ floor, ε in
the box, and **b_p = d_p − (Σ_q d_q)·a_p with |d_p| ≤ D** — zero-sum
exact by construction, b no longer tied to a (today's map is
b = a(t − ⟨t⟩ₐ), |t| ≤ ½, which both caps |b|/a below 1 AND forces
b → 0 with a).  Measured reachable fidelity of that space at β = 8,
64 noiseless points, pure data objective (L1(A) vs truth; current
label / safe space / unsafe free): gauss pair 0.29 / **0.010–0.015** /
0.001; semicircle 0.055→(this probe) 0.187 / **0.014** / 0.014; box
0.087 / **0.016** / 0.016; pseudogap — / **0.004–0.015** / —; data
residuals 1e-8 to 9e-14, and certified negative weight ≤ 3e-4
everywhere, 20× below the dip tolerance, with NO per-pole surrogate.
D = 0.3 suffices for edge families; D = 0.8 buys the bulk families
(free-fit |b| ≤ 0.2 for edges; safe fits spend |b| ≤ 0.8 where the
unsafe optimum spent negative weight).  Still an arm, not an act: the
change touches the decoder constraint layer + pole prior + label
protocol together, and the open risk is behaviour under noise (the
dispersive channel adds freedom noise can excite) — exactly what the
standing judges measure.

**The map arm, screened on the step-1 world** (*measured*, 2026-09-01;
scope amendment by user directive: the residue-map arm runs BEFORE the
step-2 data arm, on the discrete step-1 prior, so the noise-excitation
question is answered where the channel adds zero needed expressiveness
and any degradation is unambiguous).  Implementation:
`residue_mode="dispersive"` in the decoder constraint layer
(D = 0.8 = `physics.poles.DISPERSIVE_SCALE`), matching d-draws in the
pole prior (`--prior-residue-mode`), unit-tested (reaches |b|/a > 2 and
dispersive-dominant poles; Σb = 0 exact; PH mirror pairwise; prior dips
certificate-bounded).  Three 6k screens, s1_metric recipe otherwise
(β = 8, data poles, width metric, no concentration, seed 1): ctrl
(step-1 map), M0 (dispersive decoder, step-1 prior — pure architecture),
M1 (dispersive decoder + widened prior).  Judged on common fixed probes
via z-descent with PAIRED noise realisations
(`out/step2/map_screen6k.*`): (i) **no noise excitation** — paired-
realisation consistency W₁ is equal or better for M0/M1 on every probe
at both noise levels (e.g. triplet 0.0087/0.0084/0.0081 at 1e-3), and
every reconstruction certifies exactly positive (negw = 0); (ii)
pole-closed probes neutral-to-better (fano W₁ 0.028 → 0.022/0.021;
triplet 0.051 → 0.059 M0 / 0.047 M1 at 1e-4); (iii) the smooth
out-of-vocabulary payoff is large: **semicircle W₁ 0.199 → 0.144 (M0)
→ 0.056 (M1)** at noise 1e-3, and at quiet noise χ² 58.2 → 9.2 → 3.0 —
M0's gain at IDENTICAL training data is the predicted free bonus:
z-descent exploiting the wider reachable manifold.  The ctrl semicircle
render is a spike comb peaking 3× above the truth; M1's is a mildly
rippled semicircle.  Screen verdict: M1 promoted to the judged 60k
tier against s1_metric (the banked 60k control with the same recipe).

**M1 at the judged 60k tier: THE gate falls 6.3x; one probe regression
on record** (*measured*, 2026-09-01, `out/step2/holstein_floor.json`,
`map_judge60k*.json`).  Headline: the Holstein manifold floor (z-refine,
anchor released, 10k steps) drops **23.89 → 3.77** (136x → 21.5x the
calibrated target) — the harness first reproduced the banked s1_metric
number (23.89 vs 23.96), so the drop is real and attributable to the
residue map + widened prior ALONE, with zero smooth training data.  A
substantial part of the step-1 "manifold floor 24" was the |b| <= a
bound, as the free-Prony diagnosis predicted; the remaining 3.77 → 0.56
gap (6.7x) is what the smooth-family data arm now owns.
[*Re-measured 2026-11-24*: both numbers are 10,000-step Adam descents that had not
converged.  With a least-squares solver the s1_metric and the M1 latent
both reach the noise target with the anchor released (662 and 81
iterations).  What the map arm changed is how fast, and how far from the
prior, the fit is found — not whether the manifold contains it.]  The anchored
MAP refine also improves 45.9 → 14.4.  Probes, with a step-budget
control (800 vs 3000 z-descent steps, which matters for M1's sharper
landscape): at quiet noise (1e-4) M1-60k is better or equal — fano W1
0.0139 vs 0.0263, semicircle 0.094 vs 0.216 (2.3x), triplet mildly
worse (0.061 vs 0.049); consistency and dips stay clean everywhere
(negw <= 2.9e-3).  BUT at noise 1e-3 the fano band genuinely regresses
(chi2 4.4 vs 1.0, W1 0.102 vs 0.028, budget-independent) — and
M1-6k did NOT show this (0.0215), so it is a training-length effect
under the widened prior, not the map per se.  Open item for the
promotion decision: seed/length replicates (is 60k past a sweet spot
for this prior mix?), an eval-checkpointed rerun, or proceed to the
data arm (whose labels and curriculum change the mix anyway) with the
fano@1e-3 number tracked as a regression canary.

**Bank v2 in the dispersive map: better labels the frozen loss cannot
price** (*measured*, 2026-11-23, β = 8, 6 truths per family; the label
protocol gained `residue_mode="dispersive"` — same ladder, homotopy,
cleanup and dip bound, fit in b = d − (Σd)a, |d| ≤ 0.8; analytic Jacobian
checked against finite differences to 8e-10; the complex path stays
bit-identical to v1).  Versus v1-protocol labels at the same truths,
median label W₁ (physical): gauss 0.021 → 0.009, gapped 0.030 → 0.011,
semicircle 0.0073 → 0.0029, box 0.0063 → 0.0042, pseudogap 0.020 → 0.006,
with fewer poles (6–9 vs 9–10) and dips ≤ 1e-3.  The gain comes from
dispersive-dominant poles (a → 0, b finite), exactly as the 2026-09-01
diagnosis predicted — and that is the conflict: the frozen pole loss
compares poles through t = b/a, and the label load Σ b²/a (what one
matched-position, t = 0 prediction pays) is median 45–6800, max 1e6 for
gauss/gapped/semicircle/pseudogap, against the M1 prior's median 0.21,
max 30.  A bound |b| ≤ T·a inside the dispersive fit (hinge block +
exact projection) keeps the load ≤ 10 at T = 5–15 and holds v2 quality
for gapped/semicircle/box, but the bounded fit lands in poor optima on
pseudogap (W₁ 0.036–0.08, residual 5e-5 vs v1's 0.020 at 7e-8).
**Decision**: the step-2 data arm uses v1-protocol labels rebuilt at
β = 8 — reachable by the M1 decoder (|b| ≤ a lies inside the dispersive
space), priceable by the frozen loss (t ≤ 1), and already judged; their
W₁ sits 2–10× below today's smooth-case reconstruction errors.  Using
the dispersive space for labels is a follow-up arm that needs either a
loss feature that prices dispersive-dominant poles or a bounded fit seeded
from the v1 solution (feasible inside the bound, so never worse than v1).

**SOS residue sampler, prototyped against the current priors**
(*measured*, 2026-09-01, `scripts/step2/proto_sos_prior.py`,
`out/step2/sos_prior_proto.*`; motivation: the prior's residue
constraints should not silently bias coverage of the physical set — a
nonneg univariate polynomial is a sum of two squares, so at fixed pole
locations P = q1²+q2² parameterises the ENTIRE positive set: positivity
exact by construction, Σb = 0 automatic, no certificate, no shrink
bias; residues r_p = −2i P(z_p)/Q'(z_p), verified).  Matched
position/width draws at β = 8, 300 truths per sampler: step-1 map
max|b|/a med/p95 0.21/0.50, never > 1, dips 1%; M1 rescaled-t
dispersive 0.77/3.30, 40% exercise |b| > a, dips 13% (all within the
0.5% bound) at 2.2 certificate calls/truth (the shrink-loop cost and
bias, now quantified); SOS 2.98/41.5, 80% exercise |b| > a, dips
EXACTLY zero, fastest — and produces qualitatively new physical shapes
neither prior reaches (smooth two-hump backgrounds, one-sided sharp
band edges).  Two measured limitations: (i) 36% of pole arrangements
rejected outright (40 tries never yield all-positive weights — an
arrangement-coverage bias of its own); (ii) the induced weight
structure collapses (effective pole count med 2.3 vs 4.6 — random
numerators concentrate mass, losing the designed envelopes).  Verdict:
a valuable third STREAM, not a replacement.  Queued design that fixes
both at once, pending its own prototype: **SOS-perturbed motif truths**
— P = (1−λ)·P_motif + λ·(q1²+q2²): convex combinations of nonneg
numerators stay nonneg, so exact positivity survives while the motif
envelope and arrangement coverage are inherited at small λ; λ becomes
the fairness dial, A/B'd like every distribution change.

**Reconstruction gallery, nine truths x two models x two stages**
(*measured*, 2026-09-01, `out/step2/recon_gallery_nz*.{json,png}`;
amortized ~2 ms forward pass + z-descent 3000, no scans).  Standing
picture at quiet noise (1e-4), z-descent W₁ s1_metric vs M1-60k: M1
wins the smooth world ~2x (gauss pair 0.183/0.096, semicircle
0.216/0.094, box 0.222/0.111) and the fano band (0.026/0.014), ties
pseudogap (0.21 both — neither map helps its dip structure; the data
arm owns it), cedes ~20% on the discrete probes (triplet 0.049/0.061,
ladder 0.052/0.062).  At loud noise (1e-3) s1 leads most pole probes
(fano 0.028/0.102 — the known 60k regression) while M1 still renders
semicircle/box mildly better AND visibly comb-free where s1 produces
violent spike combs at the chi2 floor.  The amortized stage is rough
everywhere (W₁ 0.09–0.55, chi2 up to 4e3 at quiet noise) and slightly
worse for M1 — the pipeline's quality lives in z-descent onward, as
designed.  Two pipeline-level artifacts caught and measured: (i) the
gapped-pair reconstructions spike 4x above truth AT the chi2 floor
(null-space behaviour at 1e-3, both models); (ii) the lorentz-pair
probe sticks at chi2 ~12 under the default z-prior weight 1.0 for BOTH
models, seed-independent, and releasing to 0.2 reaches chi2 1.7 / W₁
halved — the encoder mis-centres this simple input and the anchor pins
the descent there; prior-weight sensitivity of z-descent joins the
diagnostics watchlist.

**The mis-centering mechanism, isolated: a mirror-symmetry attractor in
the encoder** (*measured*, 2026-09-01, s1_metric — i.e., pre-existing
step-1 behaviour, not a map-arm effect).  Amortized chi2 on two-sided
Lorentzian pairs grows MONOTONICALLY as the side weights balance: 6.6
(a = 80/20) → 18 (65/35) → 36 (55/45) → 97 (50/50), while for the
balanced cases best-of-64 posterior samples barely help (97 → 53: the
posterior fails to COVER, not merely to centre) yet a one-sided pair is
rescued by sampling (30 → 8.7).  The smoking gun: the proposal's mirror
asymmetry is shrunk toward zero by exactly the amount that predicts the
failure — truth/proposal asymmetry 0.540/0.540 at 80/20 (no shrink),
0.331/0.306, 0.253/0.163 (−36%), 0.227/0.104 (−54%) at 50/50.  The
encoder snaps near-balanced two-sided inputs toward the PH-symmetric
submanifold — an amortization prior plausibly trained in by the pole
prior's 30% exactly-mirrored draws.  This retro-explains the banked
step-1 observations (encoder "mis-centred more than multimodal", probe
z-descent floors 6–15, amortized proposal seeding bad basins) and
matters for real data: the Holstein is exactly a near-symmetric-but-
not cell (PH-asymmetric at 4-sigma).  Candidate fixes, each its own
A/B: training side — soften the exact-mirror subpopulation (symmetry-
breaking jitter on the ph draws); inference side — adaptive z-prior
weight or best-of-K seeding when the input is near tau-symmetric.
2026-09-01*).  (i) *Rank-ladder shape verdicts*
(`physics.consolidate.ladder_verdict`, judged in
`out/step2/ladder_verdicts.*`): the discrete-vs-continuum dichotomy of
the noiseless ladders (crash-to-floor vs geometric decay; cf. Zhang &
Gull Fig. 2) applied to the banked dual-output chi2(n) traces.  Arrival
SPEED is not a discriminator (measured overlap: the triplet crash
arrives x9.8 while a semicircle's geometric rungs run x10-40); cliff
DOMINANCE plus the post-arrival shelf is.  Verdicts: asym triplet
**pole-closed at n=3** (cliff share 76%, shelf 4); fano band
**ambiguous** (a resolved band at the comb/smooth boundary -- the
honest answer); **Holstein: continuum-like** (arrives at the
calibration floor still improving x4.9, no shelf, cliff share 36%) --
independent support for the step-2 thesis that the cell carries smooth
spectral content the pole vocabulary lacks.  (ii) *Capacity vs beta*
(`out/step2/capacity_vs_beta.*`, ladders to n=20, 160 labels): with the
cap lifted, 45% (beta=8) to 70% (beta>=12) of smooth labels select
n>12, BUT the cost of capping at 12 is a median 4-7x on residuals
sitting at 1e-7 -- invisible at any training noise -- and the worst
n=12 residual stays <=1e-5 everywhere except one gauss_mixture draw at
beta=20 (1.5e-4, marginally above the 3e-5 quietest noise).  Design
number: **P_max=12 stands through beta=20**; the thin beta=20 tail says
re-run this sweep before any beta-extension beyond 20.  Caveat on
record: the verdict is at the data-residual level; the extra rungs were
separately measured to keep buying A-space W1, so the rendering-level
capacity question reopens if step-2 training shows W1 saturation.

Bank numbers, pinned (also asserted by the unit tests): median
Matsubara residual **1.0e-7** — the roadmap's 1e-4–1e-6 truncation
estimate, beaten; per-family med/p95: gauss 1.6e-7/1.0e-6, gapped
1.4e-7/9.4e-6, semicircle 6.1e-8/2.8e-7, box 6.9e-8/2.7e-7, pseudogap
1.5e-7/8.3e-7.  G-space through the training forward map: **98.8% of
entries below the quietest training noise (3e-5)**; the 15 exceptions
are 12 floor-limited truths at β ≲ 6.5 (features AT the resolution
floor; resid honestly recorded, up to 6.5e-2) plus 3 high-β
amplification cases ≤ 4.8e-5.  W₁(label, truth) median 0.023
(per-family 0.0096–0.049).  Label rank: median n = 10 at cap 12; rank
ladders decay geometrically through the noise band and the supported
rank grows as tolerance tightens — the roadmap's rank-vs-SNR unit test.
97.9% of labels carry a dip (asymmetry is load-bearing for smooth
shapes), every one ≤ the 5e-3 bound; minimum dimensionless width sits
exactly at the 1.05 × 0.1π floor in every family.  Floor-limited
regime documented: truths with features at the floor at β ≈ 2–3 are
representable only to ~1e-3–1e-2 with ~1.4× sub-resolution overshoot —
measured to be representability, not protocol (invariant under block
weight, mollification scale, and extra rank) — and the per-entry
``resid`` records exactly how far the output space can follow each
truth; training can weight by it.

**The user's resolution of the whole capacity question: the scan's top
rung IS the prior-started optimization, and reporting was the only
gap** (*verified*: the pre-refit rung reproduces the prior-start curve
— fano χ² 0.879 / W₁ 0.0118 vs 0.876 / 0.0113).  The good full-capacity
rendering was computed inside every anchored scan and discarded by the
minimal-form selection.  RankScanTrace now exposes it (`full_fit`,
`full_chi2`): the standing n_max = 8 protocol returns BOTH named
outputs from one scan — the LR-certified minimal skeleton and the
prior-started full rendering — no tempered selection, no second dial,
no extra compute.  The tempered machinery remains a diagnostic (its
unique contribution stays the mid-capacity fano n = 11 point).

**Ladder length settled: n_max = 8 stays the default** (*measured*,
n_max = 16 vs 8 at matched anchor weights — the "isn't a fitted descent
more prudent than a cold drop?" question, answered empirically NO at
every tested w).  The long fitted descent degrades the minimal forms
(triplet W₁ 0.023 → 0.056, fano 0.024 → 0.033; Holstein unchanged,
n = 6 in-band) even with the anchor force on: at the low rungs the
anchor is a 16-pole spectrum that few-pole fits cannot represent, so
its gradient pulls toward coverage compromises rather than the crisp
arrangement, and every extra fitted rung is a diffusion step among
floor-equivalent basins.  The unfitted drop-reduction cannot corrupt
what it keeps — the winning principle at all w, not only w → 0.
Standing protocol: the anchored scan with n_max = 8, unfitted drop
init, w ≈ 0.5–1, pure-χ² LR.  The 16-rung ladder and the tempered
selection remain diagnostic instruments (the fano n = 11 result shows
what they can find), not the default path.

**The tempered-prior scan** (*measured*, S(n) = χ²_tot + λ₀k(n) +
w·c(n), c(n) from posterior sampling, ladder to 16, λ₀ never scaled,
n_LR always reported).  The prior's measured count beliefs: fano
n ≈ 11, triplet n ≈ 10, Holstein n ≈ 13.  Headline: **fano at w = 16
selects n = 11 and reaches W₁ 0.0077 — the best reconstruction of the
campaign, better than BOTH limits of the interpolation** (minimal form
0.024–0.035, full 16-pole 0.011): the tempered middle found a point
neither endpoint contained.  The triplet behaves as registered — large
w climbs to n = 10 and degrades toward the 16-pole value (0.045), the
counter-case proving the dial is informative, not uniformly helpful.
The Holstein climbs 6 → 7 → 13 while staying in the calibration band
until w = 64 overreaches (χ² 0.32, anchor force distorting fits).
Negative finding, recorded: at w = 0 on the 16-rung ladder the
triplet's minimal form came back at 0.056, NOT the short-ladder 0.023 —
initialization alone carries the arrangement only a few rungs; over a
13-stage drop-descent the anchor FORCE is needed to maintain it.
Practical recipe: arrangement force floored at w_arr = max(w, 0.5)
(the measured corner where decoupling the two dials genuinely matters);
crossover w* (where selection departs n_LR, here between 4 and 16 for
all three cases) joins the truth-free per-dataset diagnostics.

**Anchored-scan weight sweep: no sharp optimum, and that is the
result** (*measured*, w = 0.1…5 on all three cases).  Certified counts
are w-INVARIANT (5/3/6 at every weight — the pure-χ² LR rule delivers
exactly the intended robustness); probe W₁ is a broad plateau (fano
0.0222–0.0245, triplet 0.0230–0.0251 — ±5% over 50× in w, opposite
gentle trends); the only meaningful gradient is real-data calibration:
the Holstein's certified fit moves from 1.7σ below the perfect-fit band
at w = 0.1 into the band at w = 2 (χ² 0.148).  Default w = 1; the
per-dataset tuner, when wanted, is truth-free: choose w to centre the
certified fit in the calibration band.

**The w = 0 control resolves the phase comparison: the cold merge was
the confound** (*measured*, user-demanded fairness check).  Pure χ²
refit of the UNMERGED 16-pole z-descent configuration reproduces the
"manifold-refit" probe results exactly (fano 0.875/0.0113, triplet
0.860/0.0444) — the penalty contributed nothing on in-vocabulary data
at any weight.  The free scans' spiky, W₁-poor answers came from the
scan's cold-merge destroying the arrangement BEFORE any fitting; the
prior's information lives in the starting arrangement, and plain
likelihood descent preserves it.  Ledger correction: the manifold
penalty's real value is confined to out-of-vocabulary data (Holstein,
where w measurably arbitrates noise absorption); on in-vocabulary data
the operative principle is *don't merge before you fit*.  Queued scan
upgrade from this finding: build count candidates by drop-lightest
pruning of the refitted 16-pole configuration instead of cold-merging
the raw decode.

**Scope decision for step 2** (user directive 2026-08-26): step 2
changes ONE thing — MPM-labeled smooth families in the training data —
judged against the banked targets (manifold floor 24.0, canary 0.438,
w-sensitivity flag, seven probes green).  The latent-basin/menu
unification (auxiliary class heads, structured latent) is explicitly
DEFERRED to its own arm on top of the step-2 checkpoint (heads on/off
A/B at fixed data), per the one-variable-per-step discipline.  Also
recorded from the sweep: initialization is itself a prior — at w → 0
the prior-started refit does NOT recover the free scan's result (it
finds a better-likelihood basin near its start: fano 0.874 vs the
scan's 0.935) — the starting point, not the penalty, carries most of
the prior's influence on in-vocabulary data.

**Fine weight sweep of the prior-started refit** (*measured*, w =
0.05…2 on all three cases): in-vocabulary data makes the weight
irrelevant — probe W₁ flat within noise across 40× in w (fano
0.0104–0.0119, triplet 0.0429–0.0439), every fit at floor χ² with
penalty ≤ 10⁻³; from the prior-started point the χ² floor for
in-distribution data lies ON the manifold and the pull is a safety
rail, not a dial.  On the Holstein the weight matters exactly as the
out-of-vocabulary hypothesis predicts: small w lets the 16-pole refit
absorb noise (χ² 0.042 at w = 0.05, ~2.2σ below the perfect-fit band;
manifold distance 0.17), and even the count-gated answers sit below the
band until w ≥ 0.5 (gated: n = 6 at 0.067–0.069 for w ≤ 0.2; n = 6 at
0.132/0.136 for w = 0.5/1.0 — inside the band; n = 7 at 0.103 at
w = 2).  Consequences: (i) default w ≈ 0.5–2 for real data, anything
for synthetic; (ii) w-sensitivity is itself a *vocabulary-coverage
diagnostic* — a flat plateau certifies in-vocabulary data, w-dependence
flags that the manifold is being outvoted; (iii) the certified Holstein
count is w-stable at 6–7 with the n = 6/7 split sitting inside the
calibration band — report both, per the tie policy.

**The prior-started phase (user design) supersedes the free-started
one** (*measured*, decisive).  Same objective and budget, opposite
starting point: begin AT the z-descent decode (penalty starts ~0) and
let whitened χ² pull away with the manifold as a continuous prior
force.  Direction of approach decides the basin: on fano the
prior-started fit reaches **floor χ² 0.877, manifold distance 0.0008,
W₁ 0.011 — template-quality with zero template knowledge**, the best
assumption-free reconstruction the pipeline has produced (free scan
0.054, free-started 0.045, best template 0.012); triplet W₁ 0.043 vs
free 0.062.  Canonical per-dataset order is now: z-descent →
**prior-started manifold refit** → count-gated scan → menu; the
free-started variant retires to a diagnostic.  On the Holstein the
ungated 16-pole phase overshoots (χ² 0.054–0.16 vs target 0.175 — no
count control), and the count-gated scan from that basin gives the
best-certified real-data answer yet: **n = 7 at χ² 0.103**.
Calibration honesty: the perfect-fit χ² distribution under this
correlation structure is 0.175 ± 0.061 (only ~17 effective independent
dof of 80), so 0.103 sits ~1.2σ below expectation — mild residual
overfit at worst, not the clean pathology the ungated 0.054 was.  The
real-data fit gap is effectively CLOSED by inference improvements
(20× → 3.2× → 2.2× → ~0.6×, within calibration uncertainty); what
remains for step 2 is expressiveness (manifold floor 24.0), the canary,
and the structured/physics description of the 7-pole answer.

**Manifold-regularized refits: the harshness dial, built and measured**
(`refine.manifold_refit`).  Free-pole refits with an A-space pull toward
the decoder manifold's projection (anchor z re-projected each round):
w → ∞ recovers z-descent, w → 0 the free refit.  Contract verified on
the probes (manifold distance monotone in w; χ² pinned at floor; W₁
improves 10–15% over the free fit — the hierarchy stands: declared
structure > manifold prior > no prior, so the dial upgrades the
*fallback*, not the menu).  On the Holstein it beats the design goal:
starting from free(6) at 0.559, the regularized refits reach **χ²
0.38–0.45** (ratio 2.2–2.6× vs 3.2×) while pulling 3–5× closer to the
manifold — the manifold guide *accelerates* likelihood descent (also
seen at short budgets in the unit test) rather than trading against it.
Real-data ratio now 2.2×.  Operational lesson, learned twice in one
day: the encoder must always see the dataset's FULL native grid (a
one-token 80-vs-81 change re-collapsed the scan); fits see the
statistical slices — `refine_latent`'s internal split is now the
mandated convention for every entry point.

**Step-1 gate closed with the boundary proof** (*measured*, Holstein
cell).  z-descent with the prior anchor released (λ = 0, 10k steps)
reaches χ² 23.96 — **137× the calibrated target**: the decoder
manifold's expressiveness floor on this data, free of regularisation or
optimiser excuses.  Free poles off-manifold reach 0.56 (3.2×).  The gap
between those two numbers IS the vocabulary step-1 training lacks (no
smooth families, no MPM labels) — step 2's training must pull the
manifold floor down toward the free floor; both numbers are now the
gate.  [*Re-measured 2026-11-24*: the 23.96 is NOT an expressiveness floor.  The
10,000-step descent was still falling when it stopped (19.4 at 40,000
steps), and Levenberg–Marquardt on the same objective reaches the noise
target, χ² 0.169 = 0.96× target, in 662 iterations.  The s1_metric
manifold contains a noise-level fit of this cell; it lies far from the
prior (|z| = 212 against ≈ 5 for a typical draw) and first-order descent
does not get there.  See "Solver and calibration re-measurement" in the
step-2 roadmap.]  Two more verdicts from the final menu: (i) the cell is NOT
PH-symmetric — established by the *paired* per-bin test (the correct
one: mirrored slices share bins and are positively correlated, so the
naive independent-slices test *understates* the significance):
τ-array verified exact (0…8 inclusive, uniform, mirror sums = β to
0 ulp), per-slice-pair t-statistic max |t| = 4.1, rms 2.5,
symmetry-hypothesis χ² = 6.5/dof — so the
asymmetric free(6) winner reflects real data asymmetry, every mirrored
entry (ladder AND the new mirrored_peaks, best 4.7) is floored by the
symmetric-model bound, and the earlier "robust mirrored_ladder(3)" was
the best *symmetric* story told to a broken scan; (ii) the winner's
sharp sub-thermal spikes are width-unidentifiable at χ² ≈ floor —
honest-resolution display remains the convention for such features.

**Real-data checkpoint A** (*measured*, half-filled Holstein β = 8,
Ω = 1.0, λ = 0.325, 400 bins, arm-C and arm-A models): the menu selects
**mirrored_ladder(3)** — PH symmetry detected from the bins by model
comparison, no declaration — and the result is *doubly robust*: identical
winner and parameters to 3 digits (ε₀ = 1.29, Ω = 1.45, γ at the width
floor, r = 0.94) under both models AND under two very different
whiteners (LW ρ = 0.012 vs structured-target ρ = 0.45, ξ = 3.05).  Open
gaps, banked as step-2 targets: (i) winner χ² sits ~20× above the
calibrated perfect-fit target with either whitener — the real spectrum
is richer than any current menu entry; (ii) the free-pole scan collapses
on real data (best fit 3 orders above the 4-parameter template,
non-monotone in n) — the amortized proposal seeds a bad basin the warm
descent cannot escape; template-informed scan starts are the queued fix.
Whitening: `covariance(method="structured")` shrinks toward the physical
exp(−|Δτ|/ξ) target (Schäfer–Strimmer intensity); on synthetic
exp-correlated bins it calibrates the perfect-fit target near 1 where
LW sat at ~0.24.  Bin autocorrelation ruled out as an explanation of the
gap (*measured*: blocking curve flat, Sokal τ_int = 0.53 ≈ white,
g = 1.07, n_eff = 375/400 — the bins are pre-blocked past their
correlation time), so the ~19–20× χ² excess is genuine spectral
mismatch and step 2 owns all of it.

**The rank scan closes the count question** (*measured*, built after the
comb-aliasing discovery).  `rank_scan` replaces the fixed point's local,
path-dependent count decision with a global one: warm-started descent in
n (each candidate = the fitted (n+1)-parent reduced by merge-closest or
drop-lightest, plus jittered restarts; χ² keeps the best basin per n),
selected by the sequential likelihood ratio (a step to n+1 must buy
≥ 9.5 in total whitened χ² — the pruner's doctrine applied to globally
optimised fits).  On the ladder probes from the composite model's output
it recovers the pole count on *all* cases: 3-rung → 3 (escaping the
6-pole alias the fixed point could never leave), mirrored → 4 with no
symmetry knowledge, and 4-rung → 3 — correctly: the faintest rung's
evidence is 6.6 < 9.5 at this noise realisation, so "the data does not
demand it" is the statistically right answer.  Within-count positions
are recovered to the information limit only — several χ²-equivalent
minima within ±0.3–0.5 exist for faint rungs (measured), so no χ²-based
method can pin them tighter; dominant poles are sharp.  The χ²(n) curve
in the trace is the honesty artifact: a sharp elbow = data-determined
count, a shelf = report the ambiguity.  (Mirror-constrained scan is
guarded off pending a correct folded descent; the plain scan needs no
symmetry declaration.)

**Noise-convergence study** (*measured*, full pipeline over σ = 3×10⁻³
… 10⁻⁵ on the ladder probes): the three error classes separate exactly
as the analyticity argument predicts.  *Counts* staircase up fast
(evidence ∝ 1/σ²): the 4-rung flips 3 → 4 at σ = 3×10⁻⁵, as computed in
advance from its 7.1-vs-9.5 evidence at 10⁻⁴.  *Spectra* converge then
plateau at W₁ ≈ 0.03 — not to zero at any tested noise.  *Faint-rung
positions* stagnate at ~0.3 across three decades — the logarithmic wall
drawn in data.  New phenomenon at extreme SNR: mild count *overshoot*
(4/3, 5/4 at σ ≤ 3×10⁻⁵) — at that precision the within-count position
slop of the refit basins is itself worth ≫ 9.5 in χ², so the LR test
honestly demands an extra pole to absorb it; an optimization/amortization
precision limit, not physics.  Together these are the quantitative case
for structured-template priors at selection time: only shared-parameter
structure can cross the log wall.

**Structured templates cross the log wall** (*measured*,
`physics/templates.py`).  Physics hypotheses fit as competing models —
a ladder is 4 parameters (base, spacing, shared width, decay) for *any*
rung count — selected against free poles by an ascending-complexity LR
walk (Wilson–Hilferty χ² quantiles; equal complexity decided by fit
alone).  On the probes: 3-rung recovered to **four digits**
(ε₀ = 0.4999, Ω = 0.9996, γ = 0.300, r = 0.5504; W₁ 2×10⁻⁴); the
4-rung's faint rung — individually below the 9.5 evidence threshold —
is recovered *through the template* (ladder(4) vs ladder(3) is an
equal-k contest: 0.906 vs 153, decisive) with all parameters to 3–4
digits; the mirrored case selects mirrored_ladder(2) exactly
(1.198, 1.001, 0.299, 0.454 vs 1.2, 1.0, 0.3, 0.45), i.e. symmetry
*detected by model comparison*, no declaration needed; and the
extreme-SNR count overshoot vanishes (templates leave no slop for an
absorber pole).  Free poles stay on the menu as the assumption-free
fallback, so the floor is the plain rank scan; a template only wins
when the data is consistent with it AND it is more parsimonious.  The
selection trace (winner, χ², margins over runners-up) is part of the
output — the prior's entire contribution is declared, per dataset.

**The three error laws, measured with guide lines and no fits**
(template sweep, σ = 3×10⁻³ … 10⁻⁵): *detection* evidence rides slope
−2 over four decades (the 3-rung's faint-rung evidence crosses the
χ²₄ threshold at σ ≈ 2×10⁻³, exactly where its noisiest-point selection
degrades — the panels interlock); *identification* error (template W₁
and rung positions) rides slope +1 down to W₁ ~ 10⁻⁴–10⁻⁵; free-pole
*resolution* sits on the 1/ln(1/σ) wall (flat at ~0.3–0.8 position
error across all noise) while the template track descends linearly
through it — three to four orders of magnitude below at the clean end.
Templates also recover full structure at σ = 3×10⁻³ where the free scan
supports only half the poles (ladder(4) at W₁ 0.005 from data the
likelihood reads as two bumps).  At fixed data quality, the declared
prior is the resolution.

Residual (ii) resolves the same way — and exposes what pretraining
quality is *for* (*measured*).  The consolidation fixed point run from
the pole-loss model's amortized output recovers the **exact minimal
pole set** on all three probes: 16 → 1 / 2 / 2 poles with the true
(ε, γ, a) to 3–4 digits, b collapsed to ≤ 2×10⁻⁴, χ² ≈ 0.88–0.92.
From the A-space model's messier output the same procedure stalls at
5–7 poles: the main features are right, but the single true pole stays
split into two just outside the π/β merge resolution (separation 0.404
vs threshold 0.393) plus ~1%-weight dust — a χ²-equivalent local fixed
point the data cannot distinguish from the truth.  Consolidation is a
*local* fixed point: the pretraining basin decides which representation
is recovered, not just how accurate the spectrum is.  That is the
measured argument for pole-first pretraining.
| fast 6k | preset defaults, β ∈ [6,10] | ~16 min | does the winner survive full width? |
| fast 24k | `--steps 24000` | ~1 h | pre-production confirmation |
| full | `--preset full`, β ∈ [2,20], larger d_model, ≥100k steps | hours | the shipped model |

**Micro probes must match the training grid exactly** (*measured*, the hard
way).  A micro-trained model has seen exactly one τ-grid; probing the
Lorentzian identity model on a 64-point midpoint grid instead of its
65-point endpoint grid turned W₁ 0.04 into W₁ 1.35 — a catastrophic score
that was pure grid mismatch, not model failure.  Narrow tiers are
single-grid specialists; only wide training buys grid robustness.  Any
probe of a micro checkpoint must reuse the generator's own (β, Δτ) grid
convention.

Promote **recipes, not constants**: which terms are on and their rough
ratios transfer between tiers; tuned magnitudes and convergence step counts
do not (gradient scales differ across families).  Never warm-start a wider
tier from a narrower tier's checkpoint — a model converged on a narrow
distribution is a biased prior, and a from-scratch fast-tier run costs
minutes.  `--init-from` is for rescuing killed runs and extending
same-distribution runs only.

## 3. Fixed judges

Every claim of improvement must come from yardsticks that never move during
a campaign:

1. **Frozen legacy stream** (`scripts/pole_count_report.py`): the full
   family generator under `fixed_scalars`, so rows differ only in the model.
   W₁, relative L², χ²_geo, active units, effective pole count.
2. **Frozen pole-labeled stream**: same protocol on `PolePriorGenerator`;
   this is where pole-placement accuracy and the ripple/ripple-excess
   metrics live (excess = prediction's sub-thermal oscillation minus the
   truth's own — the pole-comb artefact isolated from real structure).
3. **Named probes**: single physical cases scored end to end (the
   two-Lorentzian probe; the ground-truth suite in
   `scripts/eval_groundtruth.py` — semicircle, pseudogap, gapped Mott,
   double Gaussian — with the honest-resolution convention of DESIGN.md §8).

Aggregates hide the failure that matters, so every eval stratifies per
family; the release gate below is stated per family, not on the mean.

**Since 2026-11-23 the judges run through `poleflow eval`** (docs/EVAL.md):
one case registry, one scorer for every method, MaxEnt and DEAC in every
scorecard, 8 noise draws per case, hierarchical bootstrap intervals and
paired comparisons. It reproduces the banked judges (204 of 212 checks;
every χ², count, stream and Holstein number bit for bit; the 8 drifts are
the 2026-09-01 map judge banked in the previous environment).

**First full scorecard, s1_metric vs M1-60k** (*measured*, 2026-11-23,
`out/eval/s1_vs_M1_full/`; the scan pipeline on the first draw pair only):

- **Versus MaxEnt (exact noise covariance, flat default model)**, scan
  pipeline: poleflow's W₁ is 2–550× lower on all nine pole-closed cases at
  both noise levels, every interval excluding 1 (minimal form 2.1–550×,
  full rendering 2.1–55×; Lorentzian pair 0.001 vs 0.49 at 1e-4). MaxEnt is
  better on the smooth truths — gapped pair 9.2× (1e-4) / 2.6× (1e-3),
  Gaussian pair 3.6× (1e-4), pseudogap 2.4× / 1.9×, semicircle 1.3× (1e-4);
  box splits (MaxEnt 1.1× at 1e-4, poleflow 1.3× at 1e-3). This is the step-2
  target stated as a number: close the smooth gap to MaxEnt without
  giving up the pole-closed advantage.
- **The M1 fano regression is a z-descent-stage effect.** Under zd3000
  M1/s1 on the Fano band at 1e-3 is 3.55× [3.48, 3.62] over 8 draws; under
  the scan pipeline it is 1.11 [0.99, 1.23] (minimal) and 1.02 (full). With
  the scan pipeline M1 vs s1 is a wash (scan_full 10 better / 10 worse of
  28 cells); M1's distinct gains are the Holstein manifold floor
  (23.96 → 3.83; step-capped descents, see the 2026-11-24
  re-measurement) and smooth truths under z-descent (semicircle zd3000
  0.216 → 0.094 at 1e-4).
- **The amortized pass is far from the data**: χ² 50–6000 per point at
  1e-4 for both models; the inference pipeline (≈60 s per dataset for the
  scan) does the work. This amortization gap is the measured case for a
  stronger posterior model.
- **Holstein**: every poleflow scan output, MaxEnt (χ²/target 0.39) and DEAC
  (0.96) fit the data within noise, yet poleflow returns sharp phonon-ladder
  peaks while MaxEnt and DEAC return broad humps. The data do not decide
  between them; the prior does. The training prior is therefore the
  quantity to get right for real data.
- **Noise-draw intervals are narrow** (errors are systematic per
  checkpoint); recipe claims need training-seed replicates, which the suite
  takes as repeated `--model TAG=...`.

## 4. The production run

Recipe, from the campaign:

- `--data mixed --p-pole 0.9 --p-pole-final 0.1` (the measured curriculum;
  constant 50/50 pays a coverage cost — see §1), `--pole-eps1 0.1` (no
  annealing), coherence off.
- **No positivity pressure in training** (design decision, 2026-08-21):
  the positivity loss defaults to 0 and training labels are allowed small
  negative dips (bounded at 0.5% negative spectral weight via `dip_tol`,
  not banned).  Forcing A ≥ 0 during training biases the prior — small
  dips are sometimes what a good reconstruction needs.  Positivity is
  enforced where the user is owed it: the consolidation refit and the
  certificate gate at inference (release gate 4 is unchanged).
- Full preset: β ∈ [2,20], all Δτ choices, all families, complex residues.
- EMA on (0.999) — the shipped weights are the EMA weights.
- Full cosine schedule; **no early stopping** on the production run.  Early
  stopping is for exploratory tiers where the question is cheap; the
  production run should spend its entire schedule (*measured*: eval metrics
  were still descending at every milestone of every run we did).
- Rolling `.partial` checkpoints stay on; a multi-hour run must not be
  losable to one kill (this happened three times before the guard existed).
- Scale in this order: steps first (pure data budget, monotone), then
  d_model/enc_layers (capacity), then P (`--num-poles`) only with the
  noise-regime map in mind — past the noise-supported rank extra poles buy
  nothing on noisy data (Gull's noiseless monotonicity does not transfer;
  DESIGN.md §7).
- Run ≥3 seeds of the final configuration.  The seed spread on the frozen
  judges is the epistemic error bar quoted for the model itself; if the
  spread straddles a release criterion the run was too short.

### On Perlmutter (or any A100 machine)

The port is `--device cuda` plus a Slurm script; the code is plain PyTorch.
Worth adding when the production run is set up, in this order of payoff:
worker-process prefetch of batches (generation currently serializes with the
step), `torch.compile` (fuses the many small ops that dominate the step),
bf16 autocast, larger batch size (near-free throughput when overhead-bound).
Use multiple GPUs for *seeds and arms*, not DDP — the model is far too small
to shard.  Keep micro-tier iteration local: queue wait exceeds runtime.

## 5. Reliability gates before shipping a checkpoint

A user should be able to run the model blind.  A checkpoint is releasable
when, and only when:

1. **No per-family regression** on the frozen legacy stream vs the previous
   released checkpoint (W₁ and L² per family, not the average).
2. **Pole-stream advantage retained**: pole-labeled W₁ at least as good as
   the released model's; ripple excess ≤ 0 (smoother than the truths
   themselves, never noisier).
3. **Ground-truth suite** at both noise regimes of the noise-regime map
   (high noise where we beat MaxEnt, low noise where MaxEnt wins) with
   honest-resolution scoring; no case may cross from win to loss.
4. **Structural invariants spot-checked at inference**: G≡0 → A≡0 exactly
   (1-homogeneity), Σ Re a = 1 × measured norm, positivity certificate on
   the decoded pole set, all γ above the width floor.
5. **χ² calibration** on at least one real dataset (Hubbard/Holstein bins):
   χ²/target within [0.8, 1.5] after the statistical-slice exclusion; a
   model that cannot reach its own noise floor on real bins is not shipped.
6. **UQ coverage** (once calibrated intervals exist): nominal 68/95%
   intervals must cover at their stated rates on the frozen streams.

Ship with the eval harness versioned alongside the weights: the checkpoint,
the judge scripts, and the frozen-stream seeds together are the release.

## 6. Practices with negative results on record

Kept here so they are not re-tried by accident (details in git history and
DESIGN.md):

- Stack-coherence loss at weight 1.0 — raised ripple everywhere.
- OT ε-annealing — no measurable benefit over fixed ε.
- argmin-χ² model selection — over-resolves; use the parsimony elbow.
- MPM/AAA as a noisy-bin engine — four falsified iterations; it is a
  noiseless validation engine and a label generator only.
- Warm-starting across distribution widths — see §2.
- Comparing the losses of runs whose token coordinates were standardised on
  different batches — the unit differs, not the model ((lvi)).
