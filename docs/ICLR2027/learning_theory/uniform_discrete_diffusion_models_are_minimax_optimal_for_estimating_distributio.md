---
title: >-
  [Paper Note] Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size
description: >-
  [ICLR 2027][Learning Theory][Uniform Discrete Diffusion] Proves that uniform discrete diffusion models achieve minimax-optimal TV risk and near-minimax KL risk governed by the effective support size rather than ambient cardinality.
tags:
  - ICLR 2027
  - Learning Theory
  - Uniform Discrete Diffusion
  - Effective Support Size
  - Minimax Optimality
date: 2026-12-19
content_hash: c421cf3b22f8f4f3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio/) for clean math rendering, diagrams, and cross-venue search.

# Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size

**Conference**: ICLR 2027  
**arXiv**: [2610.07655](https://arxiv.org/abs/2610.07655)  
**OpenReview**: [https://openreview.net/forum?id=86fbF6dWZt](https://openreview.net/forum?id=86fbF6dWZt)  
**Area**: Learning Theory  
**Keywords**: Uniform Discrete Diffusion, Effective Support Size, Minimax Optimality, Total Variation, KL Divergence  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio/](https://en.papernotes.org/ICLR2027/learning_theory/uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio/)  

## TL;DR
This paper characterizes the statistical complexity of discrete data distributions via the sample-size-dependent effective support size $\mathfrak{s}_n(P_0)$, proving that uniform discrete diffusion models attain the minimax-optimal total variation (TV) rate $\mathcal{O}(\sqrt{\mathfrak{s}_n(P_0)/n})$ and, with early stopping at $\delta=1/n$, match the minimax KL rate up to a $\log n$ factor without polynomial dependence on the ambient state-space size $K^d$.

## Background & Motivation
Discrete diffusion models have become a central generative paradigm on finite product spaces $[K]^d$ for text, graphs, molecules, and combinatorial optimization, dominated by coordinatewise **uniform diffusion** and absorbing **masking diffusion**. While reverse-time sampler convergence (notably fixed-grid $\tau$-leaping) is well studied, existing guarantees assume an $\varepsilon_{\mathrm{score}}$-accurate score oracle and do not establish end-to-end finite-sample distribution-estimation bounds when the discrete score is learned from $n$ i.i.d. observations.

Without structural assumptions on the target distribution $P_0$, finite-sample estimation on $[K]^d$ hits the ambient curse of dimensionality: minimax expected risks scale as $\Theta(\min\{1,\sqrt{K^d/n}\})$ in TV and $\Theta(\log(1+K^d/n))$ in KL, requiring $K^d/n \to 0$ for consistency. In practical settings such as SEDD language modeling ($K=50{,}257, d=1024$), the ambient space size $50{,}257^{1024}$ dwarfs any feasible dataset. Recent finite-sample bounds for discrete diffusion (Wakasugi & Suzuki 2025; Cho & Wu 2026; Zhang et al. 2026) still scale as $\widetilde{\mathcal{O}}(K^d/n)$ or exponentially in $d$, turning vacuous when $n \ll K^d$, while attempts to remove explicit $K^d$ dependence rely on hard-to-verify spectral decay conditions or full-support assumptions with maximum score ratios that can themselves reach $K^d$.

Real discrete data such as language and biological sequences concentrate on a tiny fraction of $[K]^d$ due to semantic or physical constraints. Even when the raw support $|\operatorname{supp}(P_0)|$ is large, tail states with probability well below $1/n$ are rarely observed in $n$ draws and should not each count as a full unit of complexity. Drawing on classical occupancy and missing-mass theory, the authors calibrate distributional complexity to the sample size using the effective support size $\mathfrak{s}_n(P_0)$. **Core idea: decompose the end-to-end estimation risk of uniform discrete diffusion into the statistical risk of the empirical distribution (or its early-stopped forward marginal $\widehat{P}_{1/n}$) and the sampling error of a clipped ReLU network approximating the empirical score, proving minimax-optimal TV rates and near-minimax KL rates over effective support classes $\mathcal{P}_{s_n}$ without spectral or full-support assumptions.**

## Method

### Overall Architecture
The theoretical framework analyzes distribution estimation on $[K]^d$ from $n$ i.i.d. samples $X_0^{(1)},\dots,X_0^{(n)} \sim P_0$ under coordinatewise uniform continuous-time Markov chain (CTMC) diffusion. It proceeds through five linked components: first, formulating the effective support size $\mathfrak{s}_n(P_0)$ and the distribution class $\mathcal{P}_{s_n}$; second, constructing a clipped ReLU score network trained on the empirical denoising score-entropy (DSE) objective over a fixed time grid $\mathcal{T}=\{\delta=t_0<t_1<\dots<t_N=T\}$ to feed any fixed-grid sampler satisfying a standard score-entropy guarantee (Assumption 2); third, deriving matching end-to-end upper and minimax lower bounds under TV loss (with no early stopping, $\delta=0$); fourth, establishing near-minimax KL upper and lower bounds by pairing early stopping at $\delta=1/n$ with an entropy-variational KL bridging lemma; and finally, designing an exact one-step empirical reverse sampler to separate statistical KL optimality from the exponential-in-$d$ computational cost of fixed-grid discretization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["n i.i.d. samples from unknown P0"] --> B["Effective Support Size & Class<br/>Calibrate complexity via s_n(P0)"]
    B --> C["Clipped ReLU Empirical Score<br/>Fit empirical DSE on fixed grid"]
    C -->|TV path: no early stopping delta=0| D["TV End-to-End & Minimax Bounds<br/>Polynomial network & step complexity"]
    C -->|KL path: early stopping delta=1/n| E["KL End-to-End & Minimax Bounds<br/>Early-stop smoothing & KL bridging"]
    E -->|Remove fixed-grid exp(d) cost| F["Exact One-Step Reverse Sampler<br/>O(d(Dn+K)) ops per sample"]
```

### Key Designs

**1. Effective Support Size & Class: replacing ambient cardinality with sample-calibrated complexity**

In the realistic regime $n \ll K^d$, both the ambient size $K^d$ and raw support size $|\operatorname{supp}(P_0)|$ drastically overstate statistical difficulty. The paper adopts the sample-size-dependent effective support size:

$$\mathfrak{s}_n(P_0) := \sum_{\bm{x} \in [K]^d} \min\{n P_0(\bm{x}), 1\} = \left|\{\bm{x}: P_0(\bm{x}) \ge 1/n\}\right| + n \sum_{\bm{x}: P_0(\bm{x}) < 1/n} P_0(\bm{x})$$

States above the sampling resolution $1/n$ contribute one unit each, while rarer states contribute only their expected counts in $n$ samples. Lemma A.2 shows that $\mathfrak{s}_n(P_0)$ equals the expected number of distinct observations $D_n$ up to universal constants. Under representative tail decays (Lemma A.1), $\mathfrak{s}_n(P_0)$ scales as $\min\{|\operatorname{supp}(P_0)|, n\}$ for near-uniform mass, $\min\{|\operatorname{supp}(P_0)|, n^{1/\alpha}\}$ for Zipfian decay $p_{(j)} \asymp j^{-\alpha}$, and only $\min\{|\operatorname{supp}(P_0)|, \log n\}$ for geometric decay $p_{(j)} \asymp e^{-cj}$. The induced class $\mathcal{P}_{s_n} = \{P_0 \in \Delta_{K^d} : \mathfrak{s}_n(P_0) \le s_n\}$ recovers the full simplex $\Delta_{K^d}$ when $s_n = \min\{n, K^d\}$.

**2. Clipped ReLU Empirical Score: avoiding $K^d$ scaling by targeting the $D_n$-point empirical forward score**

Because each coordinate evolves independently under the uniform generator with single-coordinate transition kernel $\bm{P}_t^{\mathrm{coord}}(a,b) = e^{-t}\bm{1}\{a=b\} + (1-e^{-t})/K$, the reverse CTMC only requires probability ratios $\sigma_t^\star(\bm{y},\bm{x}) = P_t(\bm{y})/P_t(\bm{x})$ on Hamming-distance-1 state pairs at grid times $t_1,\dots,t_N$. Lemma A.14 establishes that the empirical denoising score-entropy loss $\widehat{\mathcal{L}}_{\mathcal{T}}^{\mathrm{DSE}}(\sigma)$ differs from the empirical score-entropy loss $\mathcal{L}_{\mathcal{T}}^{\mathrm{SE}}(\sigma;\widehat{P}_0)$ only by a $\sigma$-independent constant, reducing score estimation to approximating the forward score of the empirical measure $\widehat{P}_0$ supported on $D_n$ observed points.

Exploiting the uniform natural score bound $M = \frac{1+(K-1)e^{-t_1}}{1-e^{-t_1}}$ valid for all $t \ge t_1$ and $d_{\mathrm{Ham}}(\bm{x},\bm{y})=1$ (Lemma A.4), Lemma A.18 constructs a clipped ReLU network taking the grid index $k/N$ and coordinatewise one-hot encodings $\bm{e}(\bm{y}), \bm{e}(\bm{x})$. It composes time selectors, single-coordinate kernel lookups, $2D_n$ parallel ReLU multiplication subnetworks (approximating $\bm{P}_{t_k}(\bm{z}_v,\bm{x})$ and summing with empirical weights), a reciprocal subnetwork, and final clipping to $[M^{-1}, M]$. Because the sum runs only over the $D_n$ distinct training points rather than $K^d$ states, network width and sparsity scale linearly with $D_n$ (controlled by $\mathfrak{s}_n(P_0)$ in expectation and with high probability).

**3. TV End-to-End & Minimax Bounds: optimal rate with polynomial network and step complexity**

Under TV loss, the empirical distribution already attains $\mathbb{E}_{P_0}[d_{\mathrm{TV}}(P_0,\widehat{P}_0)] \le \frac{3}{2}\sqrt{\mathfrak{s}_n(P_0)/n}$ (Lemma A.6). Combining any fixed-grid sampler satisfying Assumption 2 with Pinsker's inequality and the forward refresh coupling $d_{\mathrm{TV}}(\widehat{P}_0,\widehat{P}_\delta) \le d\delta$, Theorem 3 yields $\mathbb{E}_{P_0} d_{\mathrm{TV}}(P_0, Q_\delta^{\mathcal{A}}) \lesssim \sqrt{\mathfrak{s}_n(P_0)/n}$ via the triangle inequality. Instantiating $\tau$-leaping (Corollary 4) with no early stopping ($\delta=0$), terminal time $T = \log\!\left(\frac{edn\log K}{\mathfrak{s}_n(P_0)}\right)$, and step size $\Delta = \frac{\mathfrak{s}_n(P_0)}{dn\log(Kdn/\mathfrak{s}_n(P_0))}$ keeps the step count $N = \widetilde{\mathcal{O}}(dn/\mathfrak{s}_n(P_0))$, clipping level $M$, depth $L$, width $W$, and sparsity $S$ all polynomial in $K$, $d$, and $n/\mathfrak{s}_n(P_0)$. Theorem 5 matches this upper bound via a hypercube perturbation family over $2\lfloor s_n/2 \rfloor$ states, proving $\inf_{\widetilde{P}}\sup_{P_0 \in \mathcal{P}_{s_n}} \mathbb{E}_{P_0} d_{\mathrm{TV}}(P_0,\widetilde{P}) \asymp \sqrt{s_n/n}$.

**4. KL End-to-End & Minimax Bounds: generalizing beyond training samples via $\delta=1/n$ early stopping**

Unlike TV, the empirical distribution $\widehat{P}_0$ incurs infinite expected KL risk whenever any state goes unobserved, making KL divergence a stringent test of true distributional generalization. Setting the early-stopping time to $\delta=1/n$ diffuses probability mass from observed points across $[K]^d$ according to Hamming distance: an unseen state $\bm{y}$ receives mass lower-bounded in terms of its nearest-neighbor Hamming distance $R_{\bm{y}}$ to the training sample. Using a weighted Caro-Wei independence-number bound (Lemmas A.9–A.10), the authors bound $\mathbb{E}_{P_0}[R(Y)] \lesssim \frac{\mathfrak{s}_n(P_0)}{n}\big(1+\frac{\log(eK^d/\mathfrak{s}_n(P_0))}{\log K}\big)$, proving that $\widehat{P}_{1/n}$ itself satisfies $\mathbb{E}_{P_0} D_{\mathrm{KL}}(P_0 \| \widehat{P}_{1/n}) \lesssim \frac{1}{n}\mathfrak{s}_n(P_0)\log(eK^d/\mathfrak{s}_n(P_0))\log n$ (Lemma A.11).

Because KL divergence lacks a triangle inequality, $D_{\mathrm{KL}}(P_0\|\widehat{P}_{1/n})$ and $D_{\mathrm{KL}}(\widehat{P}_{1/n}\|Q_\delta^{\mathcal{A}})$ cannot be summed directly. Instead, Lemma A.13 uses the entropy variational inequality (Lemma A.12) and $\chi^2$ control to show that whenever $\nu(\bm{x}) \ge B^{-1}$ everywhere and $D_{\mathrm{KL}}(\nu\|\xi) \le \eta/B$, one has $D_{\mathrm{KL}}(\mu\|\xi) \le 2D_{\mathrm{KL}}(\mu\|\nu) + C_\eta D_{\mathrm{KL}}(\nu\|\xi)$. Applying this to $\nu=\widehat{P}_{1/n}$ with $B = B_0(1/n) = (K/(1-e^{-1/n}))^d$ yields Theorem 6. Theorem 8 establishes the matching minimax lower bound $\asymp \frac{s_n}{n}\log(eK^d/s_n)$ via Bayes risk over a heavy anchor $\bm{x}_\star$ and a uniformly random subset of $m-1$ rare states, showing uniform discrete diffusion is minimax optimal in KL up to a $\log n$ factor.

**5. Exact One-Step Reverse Sampler: decoupling KL statistical optimality from fixed-grid exponential cost**

Under fixed-grid $\tau$-leaping (Corollary 7), enforcing $D_{\mathrm{KL}}(\widehat{P}_{1/n}\|Q_{1/n}^{\tau}) \lesssim ((1-e^{-1/n})/K)^d$ for Lemma A.13 forces $N$, $W$, and $S$ to grow exponentially in $d$. To prove this computational blow-up is not intrinsic to the statistical KL rate, Appendix D constructs an exact one-step empirical reverse sampler (Algorithm 1): starting from $X_T \sim \pi$, it samples an observed training point index $I \in [D_n]$ with posterior weights $w_i(X_T) \propto N_{\bm{z}_i}\prod_{\ell=1}^d \bm{P}_T^{\mathrm{coord}}(z_i^\ell, X_T^\ell)$, and then draws the $d$ coordinates independently from the exact coordinatewise forward bridge $B_{I,\ell}^{T,\delta}(\cdot \mid X_T^\ell)$. This requires only $\mathcal{O}(d(D_n+K))$ operations per generated sample while matching the exact TV and KL rates of Theorems 3 and 6 (Theorem D.2).

### Loss & Training

Training minimizes the interval-weighted empirical denoising score-entropy (DSE) objective on the deterministic grid $\mathcal{T} = \{\delta = t_0 < t_1 < \dots < t_N = T\}$:

$$\widehat{\mathcal{L}}_{\mathcal{T}}^{\mathrm{DSE}}(\sigma) = \sum_{k=1}^N (t_k - t_{k-1})\,\mathbb{E}_{X_0 \sim \widehat{P}_0,\, X_{t_k}\mid X_0 \sim \bm{P}_{t_k}(X_0,\cdot)}\!\left[\sum_{\bm{y}:\bm{Q}(\bm{y},X_{t_k})>0} \bm{Q}(\bm{y},X_{t_k})\Big(\sigma_{t_k}(\bm{y},X_{t_k}) - \sigma_{t_k\mid 0}^\star(\bm{y},X_{t_k}\mid X_0)\log \sigma_{t_k}(\bm{y},X_{t_k})\Big)\right]$$

where $\sigma_{t\mid 0}^\star(\bm{y},\bm{x}\mid \bm{x}_0) = \bm{P}_t(\bm{x}_0,\bm{y})/\bm{P}_t(\bm{x}_0,\bm{x})$. The analysis assumes an $\varepsilon_{\mathrm{opt}}$-approximate empirical minimizer $\widehat{\sigma} \in \mathcal{F}(L,W,S,B;M)$ with outputs clipped to $[M^{-1}, M]$. TV estimation requires $\delta=0$ and $\varepsilon_{\mathrm{opt}} \lesssim \mathfrak{s}_n(P_0)/n$, whereas KL estimation requires $\delta=1/n$ and $\varepsilon_{\mathrm{opt}} \lesssim ((1-e^{-1/n})/K)^d$.

## Key Experimental Results

### Main Results

As a statistical learning theory paper, the primary comparison contrasts finite-sample estimation rates, assumptions, and applicability in the $n \ll K^d$ regime against prior discrete diffusion theory and classical estimators:

| Method / Work | Loss | Expected Risk Upper Bound | Key Assumptions | Informative when $n \ll K^d$ |
|---|---|---|---|---|
| Zhang et al. (2026) | TV | $\widetilde{\mathcal{O}}(\sqrt{d K^{d+1}/n})$ | Uniform discrete diffusion | No (exponential in $d$) |
| **Ours (Thm. 3 / Cor. 4)** | **TV** | **$\mathcal{O}(\sqrt{\mathfrak{s}_n(P_0)/n})$ (minimax optimal)** | Only $\mathfrak{s}_n(P_0)$ & Assumption 2 | **Yes (no explicit $K^d$)** |
| Cho & Wu (2026) | KL | $\widetilde{\mathcal{O}}(K^d/n)$ | Requires $n \gtrsim K^d$ | No |
| Wakasugi & Suzuki (2025) | KL | $\widetilde{\mathcal{O}}(K^d/n)$ or spectral refinement | Fast generator-eigenbasis decay | Only under unverifiable spectrum |
| Srikanth et al. (2026) | KL | Polynomial in max initial score ratio | Full-support assumption | No (score ratio can reach $K^d$) |
| Empirical distribution $\widehat{P}_0$ | KL | $\infty$ (whenever states go unseen) | None | No |
| Laplace smoothing ($\lambda=1$) | KL | $\Theta(\log(1+K^d/n))$ | Unrestricted simplex $\Delta_{K^d}$ | No (non-vanishing) |
| Adaptive add-$\lambda$ ($\lambda=D_n/K^d$) | KL | $\mathcal{O}\big(\frac{\mathfrak{s}_n(P_0)}{n}\log(eK^d/\mathfrak{s}_n(P_0))\big)$ | Classical estimator (Mourtada 2026) | Yes (minimax optimal) |
| **Ours (Thm. 6 / App. D)** | **KL** | **$\mathcal{O}\big(\frac{\mathfrak{s}_n(P_0)}{n}\log(eK^d/\mathfrak{s}_n(P_0))\log n\big)$** | Early stop $\delta=1/n$, no spectral/support cond. | **Yes (within $\log n$ of minimax)** |

### Ablation Study

To test whether effective support size governs empirical difficulty at fixed ambient cardinality, the authors train a $K=2048$ byte-level BPE tokenizer and an 88M-parameter 12-layer autoregressive Transformer teacher on TinyStories, freeze it at temperatures $\{0.4, 0.7, 1.0\}$ to define three distributions over $d=32$-token sequences (shared ambient space $2048^{32}$), and train 96M-parameter uniform SEDD models across seven dataset sizes ($n=10\text{K}$–$1\text{M}$, 50 epochs, 3 runs each, evaluated with 100K generated vs. 100K teacher samples). Because the paper reports these controlled curves graphically in Figure 2 without raw numerical tables, the table below summarizes the controlled regimes and sampler trade-offs:

| Config / Regime | Setup Details | Observed Trend / Theoretical Cost | Note |
|---|---|---|---|
| Teacher temp $T_{\mathrm{temp}} = 0.4$ | Smallest effective support, ambient $2048^{32}$ | Lowest Teacher-NLL KS & $1-\mathrm{MAUVE}$ at every $n$ | Confirms smaller $\mathfrak{s}_n(P_0)$ eases estimation |
| Teacher temp $T_{\mathrm{temp}} = 0.7$ | Medium effective support, ambient $2048^{32}$ | Strictly intermediate curves, decreasing with $n$ | Difficulty tracks effective support at fixed $K^d$ |
| Teacher temp $T_{\mathrm{temp}} = 1.0$ | Largest effective support, ambient $2048^{32}$ | Highest discrepancy across all $n$ | Flatter population requires more samples |
| Fixed-grid $\tau$-leaping (TV, $\delta=0$) | $N=\widetilde{\mathcal{O}}(dn/\mathfrak{s}_n(P_0))$ | $L, W, S, N$ all polynomial in $K, d, n/\mathfrak{s}_n(P_0)$ | Statistically optimal & computationally tractable |
| Fixed-grid $\tau$-leaping (KL, $\delta=1/n$) | Remainder $\lesssim ((1-e^{-1/n})/K)^d$ | $N, W, S$ incur exponential dependence on $d$ | Artifact of KL lacking triangle inequality |
| Exact one-step reverse sampler (KL, $\delta=1/n$) | Appendix D Algorithm 1, no time grid | $\mathcal{O}(d(D_n+K))$ ops per sample, same KL rate | Exponential cost is not statistically intrinsic |

### Key Findings
- **Three asymptotic consistency regimes (Figure 1)**: When $K$ and $d$ vary with $n$, consistent estimation holds under TV if and only if $s_n/n \to 0$, and under KL if and only if $(s_n/n)\log(eK^d/s_n) \to 0$. The gap between these two thresholds partitions high-dimensional discrete estimation into impossible, TV-only consistent, and both-TV-and-KL consistent regimes.
- **Empirical alignment with effective support size (Figure 2)**: Across $n=10\text{K}$ to $1\text{M}$ on the identical $2048^{32}$ state space, both Teacher-NLL KS (whose population version lower-bounds full-sequence TV) and $1-\mathrm{MAUVE}$ decline monotonically toward teacher-vs-teacher null floors, with lower-temperature (smaller effective support) populations consistently achieving lower error at every sample size.
- **Divergent roles of early stopping in TV vs. KL**: TV risk requires no early stopping ($\delta=0$) because the empirical distribution already attains the optimal TV rate; in KL, early stopping at $\delta=1/n$ acts as an implicit Hamming-geometry smoother that assigns positive probability to unseen sequences and enables generalization beyond memorization.

## Highlights & Insights
- **Connecting early-stopped uniform diffusion to missing-mass geometry**: By bounding the expected nearest-neighbor Hamming distance of unseen test points via the weighted Caro-Wei theorem, the paper elevates early stopping at $\delta=1/n$ from a heuristic into a provably near-minimax smoothing mechanism.
- **Reusable KL bridging lemma without triangle inequality (Lemma A.13)**: Combining the entropy variational inequality with $\chi^2$ control yields a clean inequality $D_{\mathrm{KL}}(\mu\|\xi) \le 2D_{\mathrm{KL}}(\mu\|\nu) + C_\eta D_{\mathrm{KL}}(\nu\|\xi)$ under a lower-bounded pivot $\nu$, a technique readily transferable to KL generalization analyses of other discrete or continuous generative models.
- **Sampler-agnostic modular analysis (Assumption 2)**: Decoupling score-estimation risk from any fixed-grid sampler's remainder $\mathcal{R}_{\mathcal{A}}(\mathcal{T};M)$ allows future improvements in discrete diffusion samplers to automatically sharpen the end-to-end finite-sample guarantees.

## Limitations & Future Work
- **Remaining $\log n$ KL gap and exponential fixed-grid complexity**: The KL upper bound exceeds the minimax lower bound by a $\log n$ factor, and under fixed-grid $\tau$-leaping (Corollary 7), controlling the global KL remainder down to $((1-e^{-1/n})/K)^d$ induces exponential-in-$d$ width, sparsity, and step counts; tighter localized KL bridging is needed to remove this overhead for neural fixed-grid samplers.
- **Optimization dynamics and memorization-style network construction**: The theory assumes an $\varepsilon_{\mathrm{opt}}$-approximate global minimizer of the empirical DSE loss and relies on an explicit ReLU network encoding all $D_n$ distinct training points, leaving open how gradient-based optimization on Transformer architectures (as in SEDD) achieves comparable generalization.
- **Scope limited to uniform diffusion and qualitative curves**: The analysis does not yet cover masking discrete diffusion, and the empirical section provides only controlled synthetic curves without numerical tables or direct comparisons against masking diffusion or classical smoothing baselines.

## Related Work & Insights
- **vs Zhang et al. (2026) & Cho & Wu (2026)**: Those works derive uniform discrete diffusion bounds of $\widetilde{\mathcal{O}}(\sqrt{dK^{d+1}/n})$ (TV) and $\widetilde{\mathcal{O}}(K^d/n)$ (KL), which become vacuous when $n \ll K^d$; this paper replaces ambient cardinality with $\mathfrak{s}_n(P_0)$ and proves matching minimax lower bounds over $\mathcal{P}_{s_n}$.
- **vs Wakasugi & Suzuki (2025) & Srikanth et al. (2026)**: Prior refinements avoiding explicit $K^d$ dependence require unverifiable generator eigenbasis decay or full-support assumptions with potentially $K^d$-sized score ratios; this paper removes all such structural conditions.
- **vs Classical discrete estimators (Falahatgar et al., 2017; Mourtada, 2026)**: Adaptive additive smoothing and absolute discounting also attain minimax KL rates over $\mathcal{P}_{s_n}$, but operate as tabular non-parametric estimators rather than scalable generative models; this work shows parametric uniform discrete diffusion shares the same adaptive statistical optimality.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First end-to-end minimax TV and near-minimax KL statistical theory for uniform discrete diffusion governed by effective support size in the $n \ll K^d$ regime.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Clean controlled TinyStories + uniform SEDD validation of the effective-support hypothesis, though limited to one figure of curves without numerical tables or masking-diffusion baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear theorem statements and self-contained, modular proofs (Caro-Wei bound, KL bridging lemma, and exact one-step reverse sampler).
- Value: ⭐⭐⭐⭐☆ Provides a foundational statistical explanation for why discrete diffusion generalizes in astronomically large sequence spaces and clarifies the theoretical role of early stopping.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Benign Overfitting Does Not Occur in Diffusion Models](benign_overfitting_does_not_occur_in_diffusion_models.md)
- [\[ICLR 2027\] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity](bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity.md)
- [\[ICLR 2027\] Parallelism, critical windows, and separations among diffusion language models](parallelism_critical_windows_and_separations_among_diffusion_language_models.md)
- [\[ICLR 2026\] Information Estimation with Discrete Diffusion](../../ICLR2026/learning_theory/information_estimation_with_discrete_diffusion.md)
- [\[ICLR 2027\] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity](arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi.md)

</div>

<!-- RELATED:END -->
