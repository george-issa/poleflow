# Design

Why the pipeline is built the way it is: the representation, the variables,
the forward map, and the three stages of the model.

---

## 1. The problem

Determinant quantum Monte Carlo returns an imaginary-time Green's function on a
grid $\tau_i = i\,\Delta\tau$, $i = 0 \ldots \beta/\Delta\tau$, with correlated
statistical noise. The physics of interest lives on the real-frequency axis:

$$G(\tau) \;=\; \int_{-\infty}^{\infty}\! d\omega\; A(\omega)\,
\frac{e^{-\tau\omega}}{1+e^{-\beta\omega}},
\qquad A(\omega)\ge 0,\quad \int A\,d\omega = 1 .$$

Inverting this is ill-posed: the kernel's singular values fall exponentially, so
spectral features that differ visibly on the real axis can produce $G(\tau)$
that differ by less than the Monte Carlo noise. Any method must therefore supply
information the data does not contain. The question is only *where that
information comes from and whether it is stated honestly*.

Three answers exist in the literature. **Maximum entropy** supplies it as a
default model plus an entropic prior. **Stochastic methods** (SAC, and
`SmoQyDEAC.jl`) supply it as a sampling measure over configurations. **Learned
methods** supply it as a training distribution. This package is the third kind,
with two additions. As much of the prior as possible is moved out of the training
distribution and into *hard structural constraints*, because a constraint that
holds by construction does not need a control experiment. And the model returns
samples, each fitted to the data, so that what the data leave open is reported
and not hidden in one curve.

---

---

## 2. Representation: a simple pole expansion

$$g(z) = \sum_{p=1}^{P} \frac{r_p}{z-z_p},\qquad
z_p = \varepsilon_p - i\gamma_p,\qquad r_p = a_p + i b_p$$

$$A(\omega) = -\frac1\pi \operatorname{Im} g(\omega+i0^+)
= \frac1\pi \sum_p \frac{a_p\gamma_p - b_p(\omega-\varepsilon_p)}
{(\omega-\varepsilon_p)^2+\gamma_p^2}$$

Consequences that matter in practice:

- **No frequency grid.** A spectrum is $4P$ numbers, with $P \le 12$. $A(\omega)$
  can be evaluated anywhere, at any resolution: no rebinning, no interpolation.
- **Compact.** A dozen poles against $10^3$ grid points, which is a far
  better-conditioned thing to ask a network to produce and a fit to adjust.
- **Well-founded.** Pole representations are the modern high-accuracy approach to
  this problem: minimal pole representations converge systematically with data
  quality ([Zhang & Gull, PRB 110, 035154 (2024)][mpm]), stochastic pole expansion
  resolves sharp and smooth features together ([Huang & Liang, PRB 108, 235143
  (2023)][spx]), and barycentric/AAA rational fits do the same very cheaply
  ([Huang, PRB 111, 125139 (2025)][aaa]).  The same work carries a warning this
  package inherits deliberately: real-axis error grows exponentially with the
  Matsubara noise level, so the *recoverable* pole count is set by the data, not
  by ambition. $P$ is an upper bound: a pole token can be absent.

### What holds by construction

| requirement | how |
|---|---|
| causality | $\gamma_p > 0 \Rightarrow$ all poles in the lower half plane |
| $\operatorname{Re} r_p > 0$ | `softmax` weights $a_p$ over the poles present |
| $\sum_p \operatorname{Re} r_p = 1$ (× measured norm) | `softmax` + norm rescaling |
| $\sum_p \operatorname{Im} r_p = 0$, individually $\neq 0$ | $b_p = d_p - a_p \sum_q d_q$, $d = D\tanh(u)$, $D = 0.8$ |
| $A \sim c_2/\omega^2$ | follows from $\sum_p b_p = 0$ |
| width floor $\gamma_p \ge 0.1\pi/\beta$ | $\gamma = \gamma_{\min} + e^{u}$ |

The nonzero $b_p$ buy **asymmetric line shapes**: band edges and van Hove peaks
are not sums of a few Lorentzians, and a symmetric-only basis pays for every
asymmetry by stacking extra poles.

### Positivity

The price of $b_p \ne 0$ is that $A(\omega) \ge 0$ stops being a property of
each term. A single pole with $b_p\neq0$ has

$$\min_\omega A_p = \frac{a_p - \sqrt{a_p^2+b_p^2}}{2\pi\gamma_p} < 0,$$

and positivity of the total relies on cancellation between poles. Three things
keep this in hand:

1. the **width floor** removes the $\gamma \to 0$ divergence;
2. the **labels the model is trained on are checked exactly**
   (`poleflow.physics.positivity.certify`): $A \ge 0$ on all of $\mathbb{R}$
   reduces to a real-root count of the degree-$2P{-}2$ numerator polynomial,
   and where $A$ dips the weight of the dip is integrated in closed form. A
   label may carry at most 0.5% of its weight below zero;
3. the fit can be made in a form that **cannot go negative**,
   $A(\omega) = |\sum_p c_p/(\omega - E_p)|^2$ (`poleflow.models.amplitude`,
   the option `--positive`).

Positivity is not imposed on the samples by default, and there is no penalty
for it in training. A restraint on negative weight in the fit was tried and
switched off: it shortens the intervals on line spectra. How much weight
single samples carry below zero is measured and stated in
[`LIMITS.md`](LIMITS.md). With all $b_p = 0$ the expansion is a positive mixture of Lorentzians,
the discrete analogue of the observation that respecting the Nevanlinna
analytic structure yields positive and normalised spectra
([Fei, Yeh & Gull, PRL 126, 056402 (2021)][nevanlinna]).

---

## 3. The dimensionless reduction

Substituting $x = \tau/\beta \in [0,1]$ and $\nu = \beta\omega$:

$$G(x) = \int d\nu\; \tilde A(\nu)\, K(x,\nu),
\qquad K(x,\nu) = \frac{1}{e^{x\nu}+e^{(x-1)\nu}},
\qquad \tilde A(\nu) = A(\nu/\beta)/\beta .$$

**$\beta$ has vanished from the kernel.** The inverse problem is one problem, not
a family indexed by temperature. Three things follow.

1. **The input-dimension problem dissolves.** $L_\tau = \beta/\Delta\tau + 1$
   changes with the simulation, but $x \in [0,1]$ does not. Combined with a
   transformer encoder over time slices (one token per τ point), one set of
   weights accepts any grid.
2. **The width floor becomes a constant.** The finest resolvable structure is set
   by the first Matsubara frequency $\omega_0 = \pi/\beta$, i.e.
   $\tilde\nu_0 = \pi$. So $\tilde\gamma_{\min} = 0.1\pi$ is one number at every
   temperature, rather than a $\beta$-dependent hyperparameter to re-tune.
3. **Training transfers across $\beta$.** A gapped spectrum at $\beta = 5$ and
   one at $\beta = 20$ are the same learning problem in $\nu$.

$\beta$ still enters as *conditioning*: it does not change the map, but it does
change the prior (bandwidth measured in units of temperature), so it is fed to
the encoder and it sets the physical frequency cutoff.

---

---

## 4. Exact 1-homogeneity: "zero maps to zero"

Analytic continuation is a **linear** inverse problem, so the estimator should be
positively homogeneous: $A[cG] = c\,A[G]$. The package enforces this exactly.

The spectral norm is read off the data by the fermionic sum rule,
$N = G(0)+G(\beta) = \int A\,d\omega$. The encoder sees only $\hat G = G/N$ and
is therefore *exactly* scale-invariant; the weights of the poles are multiplied
by $N$. Hence

$$A[cG] = c\,A[G] \quad\text{for all } c, \qquad\text{in particular}\qquad A[0]=0,$$

identically in the weights of the network. The *poles* are scale-invariant and
the *residues* are 1-homogeneous: rescaling $G$ changes how much spectral
weight there is, not where it sits.

---

## 5. The forward map

The fit to the data is only as good as the map that produces $G$ from the
poles. Requirement: accuracy well below the DQMC bin-mean noise
($\sim 2.5\times10^{-5}$), *uniformly over the pole sets the model can draw*.

### What was wrong with the tangent-substituted rule

The natural rule for a Lorentzian is $\nu = \varepsilon+\gamma\tan(\pi t/2)$,
which flattens the pole's own measure and covers $\mathbb{R}$ exactly. It is adapted to the *pole* but
not to the *kernel*: the Fermi factor turns over on a scale $\Delta\nu\sim1$ at
$\nu=0$, which in $t$ coordinates is a boundary layer of width
$2\gamma/\pi\varepsilon^2$ pinned at $|t|\to1$. Resolving it needs

$$n_{\rm nodes} \gtrsim \pi^{3/2}\,|\varepsilon|^{3/2}/\gamma^{1/2},$$

which measured convergence reproduces: ~225 nodes at $\beta\omega=8$, but
$\sim4\times10^4$ at $\beta\omega=250$. Accuracy therefore degrades silently as
$\beta$ or the bandwidth grows. Measured here: with $|\varepsilon| \lesssim 24$
and 64 nodes the error was $2\times10^{-5}$ — already at the noise floor — and
it gets worse from there.

### What is used instead

`SpectralQuadrature` is a fixed, batch-shared rule with two panels:

- **Core** — trapezoid on a uniform grid over $[-\nu_c,\nu_c]$, spacing $h$. By
  Poisson summation the error for an integrand analytic in a strip of half-width
  $\gamma$ is $2e^{-2\pi\gamma/h}$: spectral accuracy, *uniform in where the
  feature sits*. At $h = \tilde\gamma_{\min}/3.5$ that is $5\times10^{-10}$.
- **Tails** — $\nu = \pm\nu_c/u$, $u\in(0,1]$, Gauss–Legendre in $u$. The
  Jacobian $\nu_c/u^2$ exactly cancels the $1/\nu^2$ decay, so the fat Lorentzian
  tails are handled *exactly* rather than truncated (a plain uniform grid would
  need $\nu_c\sim10^6$).

Measured against adaptive quadrature: $10^{-9}$–$10^{-12}$ across
$|\varepsilon|$ up to 200 and $\gamma$ from the floor to $5\times10^3$, and
$\sim10^{-10}$ in the worst case with every pole pinned at the width floor. The
dependence on $h$ is exponential, as predicted — 0.2 gives $10^{-5}$, 0.09 gives
$10^{-10}$ — so `nodes_per_width` is not a knob to economise on.

The nodes are shared, so the whole map is one matrix product with
$O(BM + ML)$ memory instead of $O(BPNL)$, and the same rule integrates pole
sets and the smooth spectra of the training data.

A pole of zero width (a line) needs no quadrature: its $G(\tau)$ is the kernel
at its position, in closed form.

---

---

## 6. The model, the fit and the report

**Flow.** The model learns the distribution of pole sets given the data,
$p(\text{poles} \mid G)$, by flow matching. A pole is a token of four
coordinates (position, width, weight, dispersive amplitude) and a fifth that
says whether the pole is present. A transformer over the 12 pole tokens attends
to the output of a transformer over the time slices of $G(\tau)$. Training
pairs a draw of noise with a pole label, token to token by the Hungarian
algorithm, and regresses the velocity between them. Sampling integrates that
velocity from fresh noise. The training data are spectra with exact pole
labels (pole motifs, smooth and lattice spectra, exactly diagonalised models)
and their $G(\tau)$ with correlated noise. `scripts/train/run_training.sh` is
the whole recipe.

**Fit.** The flow alone does not use the precision of the data: its samples
are plausible spectra, and their $\chi^2$ is far from 1 at small error bars.
Every sample is therefore fitted to the data by Levenberg–Marquardt on its
pole parameters, with the covariance of the bins, tethered to where the flow
put it, each against its own redraw of the data. Samples that fit within the
noise are kept. Narrow features can be fitted as zero-width lines.
`poleflow/fitting.py`.

**Report.** What the kept samples agree on: the spectral weight in frequency
windows whose edges are as soft as the resolution of the data, with 50% and
90% intervals. Next to it, the range of weight that any non-negative,
normalised spectrum consistent with the data could have, from two linear
programs per window, with no trained model. `poleflow/posterior.py`,
`poleflow/resolution.py`.

What was measured on the way to this design, and every table of [`RESULTS.md`](RESULTS.md),
is in [`TRAINING.md`](TRAINING.md). The scripts of experiments that did not
enter the pipeline are at the tag `v0.2.0`. How this model differs from the
variational autoencoder it replaced is in [`FLOW_VS_VAE.md`](FLOW_VS_VAE.md).

---

## 7. What is *not* claimed

- **$\chi^2 \approx 1$ does not imply a correct $A(\omega)$.** It means the fit is
  consistent with the data at the noise level. Nothing more.
- **The intervals are a posterior under the training prior.** They were tested
  on the spectra of [`RESULTS.md`](RESULTS.md) and say nothing about a spectrum unlike
  all of them. The range allowed by the data alone does not have this limit.
- **A single sample is not a spectrum to plot.** The report is about what the
  samples share.
- **Agreement with MaxEnt or DEAC is agreement between methods**, not proof of
  correctness. Where no exact answer exists, none of them is ground truth.

---

## References

[anacont]: https://doi.org/10.1016/j.cpc.2022.108519
[fournier]: https://link.aps.org/doi/10.1103/PhysRevLett.124.056401
[nevanlinna]: https://link.aps.org/doi/10.1103/PhysRevLett.126.056402
[mpm]: https://journals.aps.org/prb/abstract/10.1103/PhysRevB.110.035154
[pes]: https://journals.aps.org/prb/abstract/10.1103/PhysRevB.107.075151
[spx]: https://journals.aps.org/prb/abstract/10.1103/PhysRevB.108.235143
[aaa]: https://journals.aps.org/prb/abstract/10.1103/PhysRevB.111.125139
[kondo]: https://link.aps.org/doi/10.1103/PhysRevB.104.235111
[bias]: https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.4.043082
[yoon]: https://journals.aps.org/prb/abstract/10.1103/PhysRevB.98.245101
[ae]: https://journals.aps.org/prb/abstract/10.1103/PhysRevB.110.115119
[deac]: https://scipost.org/SciPostPhysCodeb.39

**Machine learning for analytic continuation**

- R. Fournier, L. Wang, O. V. Yazyev, Q. Wu, *Artificial Neural Network Approach
  to the Analytic Continuation Problem*, [PRL **124**, 056401 (2020)][fournier].
  Supervised ANN; matches MaxEnt at low noise, substantially better at high
  noise, ~1000× faster.
- H. Yoon, J.-H. Sim, M. J. Han, *Analytic continuation via domain-knowledge free
  machine learning*, [PRB **98**, 245101 (2018)][yoon].
- M. Kliczkowski, L. Keyes, S. Roy, T. Paiva, M. Randeria, N. Trivedi,
  M. M. Maśka, *Autoencoder-based analytic continuation method for strongly
  correlated quantum systems*, [PRB **110**, 115119 (2024)][ae]
  (Editors' Suggestion). The closest published prior work: a **VAE-type
  encoder** (its supplement is explicit — a `DenseVar(μ, σ)` bottleneck citing
  Kingma–Welling) feeding a *fixed, non-trainable kernel-matrix decoder* on an
  $\omega$ grid of 250–1000 points, trained by data-space $\chi^2$ + moment
  regularisers at one fixed $\beta$ with $M = 40$ $\tau$-points. Equals or
  beats MaxEnt, most clearly at high noise. This package differs in the
  representation (a grid-free pole set with the constraints hardwired),
  variable $(\beta, \Delta\tau)$, a model that draws samples of the posterior
  in place of one spectrum, and the fit of every sample to the data.
- R. Zhang, M. E. Merkel, S. Beck, C. Ederer, *Training biases in machine
  learning for the analytic continuation of quantum many-body Green's
  functions*, [PRR **4**, 043082 (2022)][bias]. **The** cautionary reference on
  prior inheritance; also the source of the MC-dropout uncertainty idea.
- C. Miles, M. R. Carbone, E. J. Sturm, D. Lu, A. Weichselbaum, K. Barros,
  R. M. Konik, *Machine learning of Kondo physics using variational
  autoencoders and symbolic regression*, [PRB **104**, 235111 (2021)][kondo].
  VAE latent coordinates align with the Kondo temperature and particle–hole
  asymmetry.

**Pole representations and analytic structure**

- J. Fei, C.-N. Yeh, E. Gull, *Nevanlinna Analytical Continuation*,
  [PRL **126**, 056402 (2021)][nevanlinna]. Respecting the analytic structure
  gives intrinsically positive, normalised spectra.
- L. Zhang, E. Gull, *Minimal pole representation and controlled analytic
  continuation of Matsubara response functions*,
  [PRB **110**, 035154 (2024)][mpm]. Noise sets a hard budget on the
  recoverable pole count; codes: MiniPole / PronyAC (Green-Phys).
- L. Huang, S. Liang, *Stochastic pole expansion method for analytic
  continuation of the Green's function*, [PRB **108**, 235143 (2023)][spx].
- L. Huang, *Barycentric rational function approximation made simple*,
  [PRB **111**, 125139 (2025)][aaa].
- Z. Huang, E. Gull, L. Lin, *Robust analytic continuation of Green's functions
  via projection, pole estimation, and semidefinite relaxation*,
  [PRB **107**, 075151 (2023)][pes]. "Denoise onto the causal manifold, then
  fit poles".

**Flow matching, posterior estimation and set prediction**

- Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le, *Flow Matching for
  Generative Modeling*, ICLR 2023, [arXiv:2210.02747](https://arxiv.org/abs/2210.02747).
- J. Wildberger, M. Dax, S. Buchholz, S. Green, J. H. Macke, B. Schölkopf,
  *Flow Matching for Scalable Simulation-Based Inference*, NeurIPS 2023,
  [arXiv:2305.17161](https://arxiv.org/abs/2305.17161). Flow matching for the
  posterior of a simulator's parameters; the construction used here.
- N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, S. Zagoruyko,
  *End-to-End Object Detection with Transformers*, ECCV 2020,
  [arXiv:2005.12872](https://arxiv.org/abs/2005.12872). A set of outputs matched
  to the targets by the Hungarian algorithm, with a mark for an empty slot.
- P. Esser et al., *Scaling Rectified Flow Transformers for High-Resolution
  Image Synthesis*, ICML 2024, [arXiv:2403.03206](https://arxiv.org/abs/2403.03206).

**Benchmarks**

- J. C. Neuhaus, N. Nichols, D. Banerjee, B. Cohen-Stead, T. A. Maier,
  A. Del Maestro, S. Johnston, *SmoQyDEAC.jl*,
  [SciPost Phys. Codebases **39** (2024)][deac].
- J. Kaufmann and K. Held, *ana_cont: Python package for analytic
  continuation*, [Comput. Phys. Commun. **282**, 108519 (2023)][anacont].
  Vendored under `src/poleflow/_vendor/ana_cont` (MIT); see its `VENDORED.md`.
