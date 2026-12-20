# PoleFlow and the VAE before it

The first model of this project was a variational autoencoder (VAE). It is no
longer in the package. Its code is at the tag `v0.2.0`
(`src/poleflow/models/vae.py` and what it needs), and the record of its
training is in the first sections of [`TRAINING.md`](TRAINING.md). This note
says what changed and why the present model does better.

## The two models

| | VAE | PoleFlow |
|---|---|---|
| Output | one pole set for a G(τ) | 200 pole sets, drawn from p(poles given G) |
| Path from data to poles | G(τ) → one latent vector (24 numbers in its last version) → decoder → 16 poles | 12 pole tokens that attend to every time slice of G(τ) |
| Training loss | data χ², spectral distances, a pole-matching loss, a KL term with free bits, positivity penalties, each with a weight | one regression loss (flow matching) |
| Training target | spectra on a grid and pole labels, mixed | exact pole labels only |
| Fit to the data | descent on the latent vector | least squares on the pole parameters of every sample, with the covariance of the data |
| Uncertainty | spread of decoded latent samples | intervals of the fitted samples, tested against exact answers |

Both models write the spectrum as a sum of poles, use the same transformer
encoder over time slices, and work in the variables x = τ/β and ν = βω, so
that one set of weights serves every β and Δτ.

## Why the flow does better

1. **The answer to this problem is a distribution.** Many spectra give the
   same G(τ) within its error bars. A model trained to return one of them
   returns a compromise between them, or commits to one and is too sure of it.
   The VAE did the second: its 90% intervals held the truth 0.62 of the time.
   Flow matching learns the distribution itself. Two samples differ where the
   data do not decide, and agree where they do.
2. **No bottleneck.** The VAE passed everything it knew about G(τ) through
   one latent vector. In PoleFlow every pole token reads every time slice by attention,
   at every layer.
3. **One loss.** The VAE balanced six or more terms, and the balance had to be
   found again when the data changed. Flow matching regresses one velocity
   field with a mean squared error. There is no term to collapse and no weight
   to tune.
4. **A set, treated as a set.** Poles have no order. The flow uses no position
   information on the pole tokens, pairs noise with labels by the Hungarian
   algorithm, and marks an unused slot with a presence coordinate.
5. **The model proposes and the fit decides.** The flow supplies what the data
   cannot: which spectra are plausible. The fit supplies what the network
   cannot: agreement with the measured G(τ) to the last digit, with its
   covariance. The VAE asked one network for both.
6. **Uncertainty that can be checked.** Samples give intervals, and intervals
   can be counted against exact answers. This is what the tables of
   [`RESULTS.md`](RESULTS.md) are.

## Measured, side by side

Same data for every method in a row, 2026-11-23 and 2026-11-24
(`TRAINING.md`). The flow here is the first one trained, not the released
model, which has since been trained on more families and fitted twice.

| Test | Flow, fitted | VAE | MaxEnt |
|---|---|---|---|
| 20 lattice spectra with exact answers, β = 8, error bars 10⁻³, error W₁ (geometric mean) | 0.123 | 0.181 | 0.229 |
| 12 line spectra with exact answers, same setting | 0.246 | 0.386 | 0.280 |
| Measured DQMC bins of the Hubbard dimer, error W₁ | 0.328 | 0.405 | 0.777 |
| Share of truths inside the 90% interval, 256 draws of the prior (nominal 0.90) | 0.97 | 0.62 | |

The last row is the raw flow, before any fit: too wide where the VAE was too
narrow. The fit and the band table bring it to the stated level.

## Where this sits in machine learning

- **Flow matching** (Lipman et al., ICLR 2023, arXiv:2210.02747) trains a
  generative model by regression, without simulating it. It belongs with
  diffusion models and is what current image generators are trained with
  (Esser et al., ICML 2024, arXiv:2403.03206).
- **Posterior estimation by simulation.** Training pairs come from a simulator
  (spectrum → G(τ) → noise), and the network learns the posterior over the
  parameters. Flow matching was brought to this setting by Wildberger, Dax et
  al. (NeurIPS 2023, arXiv:2305.17161), for gravitational-wave signals.
  PoleFlow is the same construction for analytic continuation, followed by a
  fit of every sample.
- **Transformers for sets.** An encoder over the tokens of the input and a
  decoder over a fixed number of output slots, matched to the targets by the
  Hungarian algorithm with a mark for an empty slot, is the design of DETR for
  object detection (Carion et al., ECCV 2020, arXiv:2005.12872). Here the
  objects are poles.

## Scaling

The design scales: transformers, one loss, inputs of any length, and training
data without limit, since the simulator makes them. Whether a larger model
gives better spectra is not settled. One test was made: a network four times
larger (4.1M parameters against 1.0M) reached a lower loss, 0.148 against
0.173, and gave the same spectra after the fit, within their intervals
(`TRAINING.md` (xlviii)). In image generation a lower loss does give better
images (Esser et al.). Here the fit stands between the network and the answer,
and so far what moved the results was the range of spectra and noise in the
training data, and the fit. A ladder of sizes with the data grown alongside is
the test that would settle it.
