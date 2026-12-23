---
title: >-
  [Paper Note] "Deep lifts": Neural networks can generalize even with the dumbest optimizer
description: >-
  [ICLR 2027][Learning Theory][Deep Lifting] This paper introduces continuous-weight deep lifting to prove that even uniform random interpolating ReLU networks adaptively generalize whenever a narrow, stable witness exists, including under adversarial label noise, unrealizable targets, and classification.
tags:
  - ICLR 2027
  - Learning Theory
  - Generalization Bounds
  - Deep Lifting
  - Overparameterized Neural Networks
date: 2026-12-19
content_hash: f7b60b7cfc337b47
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer/) for clean math rendering, diagrams, and cross-venue search.

# "Deep lifts": Neural networks can generalize even with the dumbest optimizer

**Conference**: ICLR 2027  
**arXiv**: [2610.23009](https://arxiv.org/abs/2610.23009)  
**OpenReview**: [https://openreview.net/forum?id=qY0WTSkFj9](https://openreview.net/forum?id=qY0WTSkFj9)  
**Area**: Learning Theory  
**Keywords**: generalization bounds, deep lifting, overparameterized neural networks, structured stability, tempered overfitting  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer/](https://en.papernotes.org/ICLR2027/learning_theory/deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer/)  

## TL;DR
This paper develops a continuous-weight "deep lifting" proof technique showing that even the dumbest learner—drawing parameters uniformly at random from the interpolating set of a width-$W$, depth-$D$ continuous ReLU network—adaptively generalizes whenever a small stable witness exists, extending across adversarial label noise, unrealizable targets, and classification.

## Background & Motivation
Overparameterized deep neural networks (DNNs) continue to challenge classical statistical learning theory: a width-$W$, depth-$D$ ReLU architecture can easily memorize completely random labels, so standard VC-dimension or uniform convergence arguments yield a pessimistic $\tilde{O}(W^2 D / n)$ generalization rate. Much of the literature explains deep learning's simplicity bias through the implicit regularization of gradient-based optimizers paired with specific losses, showing preferences for low-norm, low-rank, max-margin, or flat solutions. Yet empirical generalization persists across diverse optimizers and loss functions, raising a foundational question: how much of generalization actually requires a clever optimizer, and how much arises purely from the parameter-space geometry of deep ReLU architectures?

To isolate architecture-induced bias from optimizer bias, one studies the "dumbest possible" learner: sampling a parameter vector uniformly at random from all parameters that interpolate the training set. Earlier work by Buzaglo et al. (2024) and Harel et al. (2024) proved via counting arguments that in discrete- or binary-weight networks, a small $w \times d$ interpolating witness generates exponentially many functionally equivalent $W \times D$ interpolators, improving the rate to $\tilde{O}(wWD/n)$. However, two major barriers remained: in continuous parameter spaces, exact functionally equivalent lifts have zero Lebesgue measure, breaking discrete counting completely; and existing analyses largely assumed noiseless realizable data or restricted binary settings, leaving adversarial label noise and unrealizable targets (such as discontinuous halfspaces) unresolved.

This paper overcomes both barriers by replacing discrete counting with continuous volume lower bounds and incorporating a data-dependent memorization construction. **Core idea: formalize structured stability for a small witness network to explicitly construct a positive-Lebesgue-measure set of near-equivalent "deep lifts" inside the continuous $W \times D$ parameter box, and bolt on a proof-only trapezoidal memorization gadget to absorb corrupted labels, proving that ReLU architectural volume alone drives adaptive generalization across noiseless, noisy, and unrealizable regimes.**

## Method

### Overall Architecture
Rather than proposing a new training algorithm, the paper builds a theoretical framework to bound the $\tau$-precision interpolation risk $\Delta_\tau(\hat{\theta}; f) := \Pr_{x \sim \mu_X}[\|g_{\hat{\theta}}(x) - f(x)\|_\infty > \tau]$ of a uniform random interpolator $\hat{\theta} \sim U_{\tau,n}^{W,D,M}$ drawn from the bounded parameter box $\mathcal{C}_M(W, D) = [-M, M]^{N_{W,D}}$. Given i.i.d. data $\{(x_i, y_i)\}_{i=1}^n$, the proof pipeline proceeds in four stages: it first constructs a narrow $\tau/2$-interpolating witness by identity-padding a small base witness to depth $D$ (and attaching a trapezoidal memorization gadget in parallel when labels are corrupted or $f$ is unrealizable); it then bounds the witness's structured stability via a modular disturbance-stability certificate; next, it lifts that narrow witness into a high-volume continuous set of $\tau$-interpolating $W \times D$ parameters; finally, it applies a numerator/denominator volume decomposition to obtain high-probability generalization and nonparametric rates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training sample & narrow witness"] --> B["Trapezoidal Memorization Gadget & Depth Padding<br/>direct pass (noiseless) / local spikes (noisy)"]
    B --> C["Structured & Disturbance Stability<br/>control output drift under weight perturbations"]
    C --> D["Continuous Deep Lifting Construction<br/>zero out added units & free redundant blocks"]
    D --> E["Numerator/Denominator Volume Decomposition<br/>expected bad volume ÷ lift volume lower bound"]
    E --> F["High-probability interpolation & nonparametric bounds"]
```

### Key Designs

**1. Trapezoidal Memorization Gadget & Depth Padding: preserve a narrow interpolator under adversarial noise**

In the noiseless realizable case, padding a depth-$d$ witness to depth $D$ via identity layers immediately yields a width-$w$ $\tau/2$-interpolator. Under $(m, \Gamma)$ adversarial label corruptions, however, the clean witness for $f$ no longer interpolates the corrupted training points, breaking any direct lifting argument.

To handle this, the authors construct a proof-only, data-dependent memorization gadget $\theta_{\mathrm{mem}}$ (Lemma 12) placed in parallel with the padded ground-truth witness. Along the first coordinate $x[1]$, the gadget uses four ReLU hinges per corrupted point to form a localized trapezoidal bump that outputs the exact correction vector $\delta_i$ at each corrupted point $x_i$ and zero elsewhere. By distributing the $m$ corruptions across all $D$ layers ($B = \lceil m/D \rceil$ points per layer), the gadget requires only $w_{\mathrm{mem}} = 2 + 2s + 4B$ extra width. Under mild $\Lambda$-marginal boundedness of $\mu_X$ (Assumption 5), sufficiently narrow intervals isolate all corrupted points without disturbing clean points with high probability. Crucially, the sampled network $\hat{\theta}$ is never expected to implement this gadget—the gadget merely certifies that a large-volume interpolating neighborhood exists in parameter space.

**2. Structured & Disturbance Stability: turn layer-wise error propagation into a composable certificate**

In discrete spaces, witness weights can be frozen exactly while still leaving exponentially many completions; in continuous spaces, freezing any single coordinate collapses the Lebesgue measure to zero. A positive-measure lift therefore requires every carried weight to vary freely inside a radius-$\rho$ neighborhood around the witness while keeping output drift within $\tau/2$ uniformly over the input support.

The paper formalizes this via $(H, L, C)$-structured stability (Definition 9): hidden activations are bounded by $H$, and every $\ell_\infty$-neighbor within $\rho \le C^{-1}$ retains activation bound $H+1$ and deviates in output by at most $L\rho$. Identity-padding a generic depth-$d$ witness to depth $D$ incurs exponential stability dependence only in the witness depth $d$ (not ambient depth $D$), giving $\log(H \vee L \vee C) = \tilde{O}(d)$. To avoid brittle ad hoc inductions when composing witnesses with memorization gadgets or specialized approximators, the authors introduce a stronger, modular notion called disturbance stability (Definition 26), which bounds activation and output drift under bounded per-layer perturbations. Disturbance stability directly implies structured stability (Lemma 27) and is closed under identity padding and parallel composition, enabling linear-in-depth stability for deep Barron witnesses and yielding minimax-matching nonparametric rates.

**3. Continuous Deep Lifting Construction: exploit ReLU zero-clamping to unlock free parameter volume**

Given a narrow $(H, L, C)$-structured-stable interpolator $\theta^\dagger \in \mathcal{C}_M(u, D)$, the construction partitions each layer of a large network $\phi \in \mathcal{C}_M(W, D)$ into a $u$-dimensional carried state and a $(W-u)$-dimensional added state, with weight blocks $(A_k, B_k, C_k, D_k)$, biases $(a_k, c_k)$, and readout $(Q_1, Q_2)$. By restricting the coupling weights $C_k$ to intervals of width $2\rho'$ and setting added biases $c_k \in [-M, -M + 2\rho']$, the bounded carried activations cannot overcome the strongly negative bias, so every added pre-activation stays negative and is zeroed out identically by ReLU.

Because added activations vanish everywhere on the input domain, the blocks $B_k$, $D_k$, and $Q_2$ have zero effect on the output and can be chosen completely freely across $[-M, M]$, while the carried blocks $A_k, a_k, Q_1$ vary over radius-$\rho$ intervals around $\theta^\dagger$. Every parameter in the resulting continuous lift set $\mathscr{L}_{u \to W}^{\rho,\rho'}(\theta^\dagger)$ belongs to the $\tau$-interpolating set $S_{\tau,n}^{W,D,M}$, and its exact Lebesgue measure factorizes as

$$\lambda\!\left(\mathscr{L}_{u\to W}^{\rho,\rho'}(\theta^\dagger)\right) = (2M)^{F_{u,W,D}}\,\rho^{N_{u,D}}\,(2\rho')^{K_{u,W,D}},$$

where $F_{u,W,D}$, $N_{u,D}$, and $K_{u,W,D}$ count the free, carried, and coupling parameters, respectively. Because the free blocks absorb almost all of the $W^2 D$ parameter dimensions, the relative volume inside $[-M, M]^{N_{W,D}}$ decays only as $q_{\mathrm{eff}}^{-O(uWD)}$, eliminating the naive quadratic width penalty.

**4. Numerator/Denominator Volume Decomposition: derive high-probability bounds without uniform convergence**

Let $B_t$ denote the set of $\tau$-interpolating parameters whose population risk exceeds $t$. Conditioned on the high-probability data event $\mathcal{G}$ (probability at least $1-\eta$) where a stable narrow interpolator exists, the failure probability of $\hat{\theta} \sim U_{\tau,n}^{W,D,M}$ is bounded by $\eta + \Pr(\mathcal{G})\,\mathbb{E}[\lambda(B_t)/\lambda(S_{\tau,n}^{W,D,M}) \mid \mathcal{G}]$. The denominator is deterministically lower-bounded by the lift volume and pulled outside the expectation.

For the numerator, exchanging integration via Fubini's theorem reduces the expectation to the probability that a fixed high-risk parameter $\theta$ interpolates all uncorrupted training points. With at most $m$ adversarially corrupted labels, any fixed bad $\theta$ must still match at least $n-m$ clean points over at most $\binom{n}{m}$ adversary choices, bounding the expected bad volume by $(2M)^{N_{W,D}} \binom{n}{m} e^{-t(n-m)}$. Dividing numerator by denominator cancels the $(2M)^{F_{u,W,D}}$ free-parameter factor completely, leaving a complexity term proportional to $uWD \log q_{\mathrm{eff}}$ and directly establishing Lemma 11 and all main theorems without invoking VC dimension or PAC-Bayes bounds.

### A Worked Example

Consider learning $p$-dimensional halfspaces $f(x) = \mathbf{1}\{a^\top x - b > 0\}$ in the unrealizable regime (Section 3.3 / Appendix I.2). Because $f$ is discontinuous across the hyperplane while ReLU networks are continuous, no network satisfies uniform $\tau$-realizability for $\tau < 1$, so Theorem 3 cannot apply. Instead, a tiny width-$2$, depth-$1$ ramp network $f_h(x) = \frac{1}{2h}(\sigma(a^\top x - b + h) - \sigma(a^\top x - b - h))$ agrees exactly with $f$ whenever $|a^\top x - b| \ge h$ and differs by at most $\Gamma = 1/2$ inside the margin strip. Under $\Lambda$-bounded linear marginals, setting $h_n = \frac{1}{2\Lambda n}$ shrinks the disagreement measure to $\epsilon_n = 1/n$; any training points falling inside that strip are treated as "pseudo-noise" and absorbed by the memorization gadget. Whenever $W > 6 + 4\lceil (2 + \log(4/\delta))/D \rceil$ and $M_n$ grows polynomially in $n$, the uniform random interpolator achieves $L_1$ risk $\tilde{O}(WD/n)$ with high probability.

## Key Experimental Results

### Main Results

This is a purely theoretical paper with no empirical experiments or numerical ablations. The table below summarizes the main high-probability generalization guarantees established across regression, nonparametric function classes, and classification ($\tilde{O}(\cdot)$ hides logarithmic factors and constants in $p, s$).

| Setting | Core Assumptions & Witness Size | Architecture Condition | Generalization Bound | Reference |
|---|---|---|---|---|
| Noiseless realizable regression | $w \times d$ witness uniformly $\tau/2$-approximates $f$ | $W > w,\; D \ge d$ | $\Delta_\tau(\hat{\theta}; f) \le \tilde{O}\!\left(\frac{wdWD}{n}\right)$ | Theorem 3 |
| Hölder smooth functions ($\beta$) | $\beta$-Hölder $f$ on $[0,1]^p$; $w \asymp \tau^{-p/\beta},\; d \asymp \log(1/\tau)$ | $W \asymp w,\; D \asymp d$ | $\|\hat{f}-f\|_{L_1(\mu_X)} = \tilde{O}\!\left(n^{-\frac{\beta}{\beta+2p}}\right)$ | §3.1, Appendix I.1 |
| ReLU-Barron functions (norm $Q$) | Barron $f$ on $B_p$; $w = 2p+3,\; d_\tau \asymp (Q/\tau)^{\frac{2p}{p+3}}$, linear stability in $d_\tau$ | $W > 2p+3,\; D \asymp d_\tau$ | $\|\hat{f}-f\|_{L_2(\mu_X)}^2 = \tilde{O}\!\left(Q^2 \left(\frac{W}{n}\right)^{\frac{p+3}{2p+3}}\right)$ | §3.1, Theorem 36, Appendix I.1 |
| Adversarial label noise regression | At most $m$ labels perturbed by $\Gamma$; $\Lambda$-marginal boundedness | $D \ge d,\; W \gtrsim w + s + m/D$ | $\Delta_\tau(\hat{\theta}; f) \le \tilde{O}\!\left(\frac{W(wD+m)d}{n}\right)$ | Theorem 6 / Theorem 37 |
| Constant noise rate (tempered overfitting) | $m \sim \mathrm{Binom}(n, \epsilon)$ at fixed sample size $n$ | $W \gtrsim w+s+B,\; D = \Theta(n)$ | $\Delta_\tau(\hat{\theta}; f) \le \tilde{O}\!\left(Wd(1+w/B)\epsilon\right)$ | Corollary 7 / Theorem 40 |
| Unrealizable regression (halfspaces) | Witness $\tau/2$-approximates $f$ on measure $1-\epsilon_n$; halfspaces use $\epsilon_n = 1/n,\; w_n=2,\; d_n=1$ | $W_n > w_n + \tilde{O}(1 + \epsilon_n n/D_n)$ | Halfspace $L_1$ risk $\tilde{O}\!\left(\frac{W_n D_n}{n}\right)$ | Theorem 8 / Appendix I.2 |
| Noisy classification & Boltzmann sampling | Margin-$\gamma$ witness for ground truth; cross-entropy Boltzmann inverse temperature $\beta$ | $D \ge d,\; W > w + O(1 + m/D)$ | Uniform: $\tilde{O}\!\left(\frac{W(wD+m)d}{n}\right)$; Boltzmann adds factor $\beta$ | Theorems 44–47, Remark 48 |

### Ablation Study

No empirical ablations are reported; the table below contrasts the theoretical effect of each structural mechanism against naive or prior analyses.

| Theoretical Dimension | Naive / Prior Result | This Paper's Result & Mechanism |
|---|---|---|
| Width scaling (overparameterization cost) | Classical VC / uniform convergence gives $\tilde{O}(W^2 D / n)$ | Reduced to linear $\tilde{O}(wWD / n)$ because free blocks $B_k, D_k, Q_2$ range freely over $[-M, M]$ and cancel the $W^2$ ambient volume |
| Parameter space | Buzaglo et al. (2024) / Harel et al. (2024) require discrete or binary weights | Extended to continuous bounded weights $[-M, M]$; $\log q_{\mathrm{eff}}$ replaces discrete alphabet size via structured stability |
| Witness depth $d$ stability | Generic deep witnesses suffer exponential-in-$d$ stability, adding a factor $d$ | Disturbance stability + Theorem 36 remove exponential blowup for linearly stable deep witnesses (e.g., Barron class), matching the minimax $L_2^2$ exponent $\frac{p+3}{2p+3}$ |
| Interpolating corrupted labels | Prior continuous-weight analyses required noiseless realizability | Memorization gadget amortizes $m$ corruptions across $D$ layers ($m/D$ per layer), relaxing width to $W \gtrsim w+s+m/D$ and yielding a $\tilde{O}(W\epsilon)$ tempered-overfitting floor |

### Key Findings
- **Architectural volume alone drives adaptive generalization**: Because Theorem 3 and Lemma 11 hold simultaneously for every stable witness embeddable in the $W \times D$ architecture, the bound automatically adapts to the smallest explanation, and growing width $W$ incurs only a linear rather than quadratic statistical cost.
- **Direct conversion from approximation theory to generalization**: Whenever approximation theory supplies a narrow, stable witness, deep lifting turns it into a nonparametric generalization guarantee—for ReLU-Barron functions, the $L_2$ exponent approaches $1/4$ as $p \to \infty$, avoiding the curse of dimensionality and matching minimax Gaussian-noise lower bounds up to log factors.
- **Depth amortizes noise memorization**: Under adversarial label corruption, the required width slack scales with $m/D$, allowing deeper networks ($D = \Theta(n)$) to absorb a constant fraction of corrupted labels with constant extra width and exhibit tempered-overfitting risk $\tilde{O}(W\epsilon)$.
- **Seamless transfer to cross-entropy Boltzmann sampling**: For classification, every interpolating parameter has empirical cross-entropy bounded above by $\log s$, capping the likelihood ratio of the conditioned Boltzmann distribution relative to uniform sampling at $s^\beta$ and extending the rate directly to a natural Langevin/noisy-GD proxy.

## Highlights & Insights
- **Continuous volume replacing discrete counting**: Translating "freeze core weights, free redundant weights" into "$\rho$-neighborhood on carried blocks, $\rho'$-negative-bias clamping on coupling blocks, and full $[-M, M]$ freedom on redundant blocks" cleanly resolves the zero-measure obstacle of continuous parameter spaces.
- **Proof-only trapezoidal memorization gadget**: By using localized 4-hinge bumps strictly as an existence witness rather than an algorithmic assumption, the paper shows that almost all large networks interpolating noisy data still agree with the ground truth on the population.
- **Modular disturbance stability**: As candidly noted in the AI use statement, introducing per-layer disturbance stability unified previously cumbersome inductions for identity padding and parallel gadget composition into clean composable lemmas, offering a reusable tool for analyzing other architectures.

## Limitations & Future Work
- **Unrealistic sampling rule**: Exact uniform sampling over the non-convex interpolating set $S_{\tau,n}^{W,D,M}$ is computationally intractable; while Appendix H.1 links conditioned Boltzmann sampling to Langevin dynamics, real SGD dynamics can diverge from uniform sampling (and can outperform dumb sampling in settings like matrix factorization).
- **Non-asymptotic risk floor under constant noise**: Corollary 7's $\tilde{O}(W\epsilon)$ tempered-overfitting guarantee holds at a fixed sample size window rather than asymptotically, because the $\log n$ factor inside $\log q_{\mathrm{eff},n}$ eventually causes the upper bound to grow as $\Theta(\log n)$.
- **Architecture and regularity restrictions**: The continuous lift relies heavily on ReLU's exact zero-clamping to decouple $B_k$ and $D_k$, leaving smooth activations (GELU/SiLU) and attention layers open; noisy and unrealizable results also require bounded one-dimensional marginal density (Assumption 5) and polynomially growing weight bounds $M$.

## Related Work & Insights
- **vs Buzaglo et al. (2024) & Dziugaite & Roy (2025)**: These works pioneered narrow-teacher counting bounds for uniform random interpolators and loss-based Boltzmann distributions, but required discrete weight alphabets and noiseless realizability; this paper lifts the framework to continuous $[-M, M]$ weights, adversarial label noise, and unrealizable targets.
- **vs Harel et al. (2024)**: Established provable tempered overfitting for typical interpolating networks in noisy binary classification, but only for binary-weighted networks; this paper covers arbitrarily deep continuous-weight ReLU networks for multi-output regression and multi-class classification.
- **vs Optimizer Implicit Bias (Soudry et al., 2018; Lyu & Li, 2020; Arora et al., 2022)**: While implicit-bias analyses attribute generalization to max-margin, low-rank, or flat-minimum preferences of gradient descent, this paper provides an orthogonal architectural baseline showing that ReLU parameter-space volume alone induces strong adaptive generalization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic continuous-weight deep lifting framework for deep ReLU networks, unifying adversarial noise, unrealizable targets, and nonparametric approximation-to-generalization conversion.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Purely theoretical paper without empirical experiments, but thoroughly stress-tested via Hölder, Barron, and halfspace nonparametric rates plus multi-class Boltzmann extensions.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp terminology (deep lifting, structured/disturbance stability, memorization gadget), clear proof sketches backed by complete appendices, and transparent AI-assistance disclosure.
- Value: ⭐⭐⭐⭐☆ Establishes a rigorous continuous-space benchmark separating architectural bias from optimizer bias and offers a clean pipeline for turning stable approximation results into generalization bounds.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Universal interpolation for deep residual self-attention networks](universal_interpolation_for_deep_residual_self-attention_networks.md)
- [\[ICLR 2026\] Why High-Rank Neural Networks Also Generalize?: An Algebraic Framework Based on RKHS](../../ICLR2026/learning_theory/why_high-rank_neural_networks_generalize_an_algebraic_framework_with_rkhss.md)
- [\[ICLR 2027\] Quantitative Generalization Bounds for Multi-Layer Transformers: A Few Long Strings can Beat Many Short Ones](quantitative_generalization_bounds_for_multi-layer_transformers_a_few_long_strin.md)
- [\[ICLR 2026\] Random Label Prediction Heads for Studying Memorization in Deep Neural Networks](../../ICLR2026/learning_theory/random_label_prediction_heads_for_studying_memorization_in_deep_neural_networks.md)
- [\[ICLR 2026\] On Universality of Deep Equivariant Networks](../../ICLR2026/learning_theory/on_universality_of_deep_equivariant_networks.md)

</div>

<!-- RELATED:END -->
