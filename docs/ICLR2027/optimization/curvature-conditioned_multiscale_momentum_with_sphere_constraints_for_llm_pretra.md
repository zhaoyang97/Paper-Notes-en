---
title: >-
  [Paper Note] Curvature-Conditioned Multiscale Momentum with Sphere Constraints for LLM Pretraining
description: >-
  [ICLR 2027][Optimization & Theory][Multiscale Momentum] Curvature-conditioned multiscale momentum with learnable-radius sphere constraints and parallel transport accelerates Muon in dense and MoE LLM pretraining, cutting terminal loss by ~0.03 over Muon.
tags:
  - ICLR 2027
  - Optimization & Theory
  - LLM Pretraining
  - Multiscale Momentum
  - Sphere Constraints
date: 2026-12-19
content_hash: 5a1997d11e40d951
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra/) for clean math rendering, diagrams, and cross-venue search.

# Curvature-Conditioned Multiscale Momentum with Sphere Constraints for LLM Pretraining

**Conference**: ICLR 2027  
**arXiv**: [2608.28442](https://arxiv.org/abs/2608.28442)  
**OpenReview**: [https://openreview.net/forum?id=C6FKzgeUB4](https://openreview.net/forum?id=C6FKzgeUB4)  
**Area**: Optimization  
**Keywords**: LLM pretraining, multiscale momentum, sphere constraints, parallel transport, Muon optimizer  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra/](https://en.papernotes.org/ICLR2027/optimization/curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra/)  

## TL;DR
This paper introduces a curvature-conditioned multiscale momentum method with sphere constraints (instantiated as `MuonM`) that injects slow-decay momentum solely along flat loss directions for variance reduction while using learnable-radius Frobenius sphere constraints and parallel transport to eliminate weight-norm inflation, consistently lowering terminal validation loss by ~0.03 over Muon and ~0.02 over sphere-constrained MuonS across 0.12B–2.3B dense and MoE LLMs.

## Background & Motivation
Pretraining accounts for the bulk of compute in building large language models (LLMs), yet optimization is severely hindered by noise-dominated stochastic gradients and highly ill-conditioned loss landscapes. Empirical studies of neural network Hessians reveal a stark dichotomy: a small subset of sharp directions with large positive eigenvalues coexists with an overwhelming number of flat directions with near-zero or negative eigenvalues. While long-term loss reduction is driven primarily by steady progress along the flat directions, the global learning rate is capped by the largest sharp-direction eigenvalues and gradient noise. Adaptive optimizers such as AdamW and Muon partially relieve ill-conditioning through coordinate-wise or matrix-level whitening, yet flat-direction progress remains sluggish. Recent attempts to estimate flat subspaces and directly boost learning rates along them amplify stochastic noise as well, yielding modest gains or training instability.

From a variance-reduction standpoint, slow-decay momentum (smaller decay coefficient $\alpha$) can filter out stochastic noise effectively along flat directions where the true gradient evolves slowly, whereas applying slow decay to sharp directions introduces severe bias and triggers oscillations. Even when slow momentum is restricted to flat subspaces, naively combining it with weight-decayed Muon runs into a subtle failure mode: slow momentum inflates the Frobenius norm of weight matrices under noise-dominated updates. Because modern Transformers with RMSNorm exhibit scale invariance, weight-norm inflation accelerates the decay of the effective learning rate (angular update speed $\|\Delta W\|_F / \|W\|_F$), causing early gains to erode as the baseline catches up. Raising the weight decay coefficient brings the norm back down but degrades final validation loss even further.

To break this trade-off, the authors couple curvature-aware subspace filtering with Riemannian manifold constraints. **Core idea: linearly combine a fast-decay momentum for rapid curvature adaptation with a slow-decay momentum strictly projected onto flat directions for variance reduction, and replace weight decay with learnable-radius Frobenius sphere constraints plus parallel transport on both momentum buffers to prevent norm inflation and tangent-space distortion.**

## Method

### Overall Architecture
`MuonM` re-parameterizes each Transformer weight matrix as a learnable scalar radius times a directional matrix constrained to a fixed-norm Frobenius sphere, turning parameter updates into angular evolution on a manifold. At each iteration, the stochastic gradient is projected onto the current tangent space while both fast and slow momentum buffers are moved from the previous tangent space via sphere parallel transport. An online power iteration then tracks the top 10% singular subspaces of the Nesterov fast momentum as sharp directions, forming an orthogonal flat-direction projector in the tangent space. Finally, the `msign`-preconditioned fast momentum and the row-scaled, flat-projected slow momentum are combined and retracted back onto the sphere.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Weights & Stochastic Gradient"] --> B["Learnable-Radius Sphere Parameterization<br/>Decouple radial scale & angular updates"]
    B --> C["Tangent Projection & Parallel Transport<br/>Move fast & slow momenta to new tangent space"]
    C --> D["Online Flat-Direction Subspace Projection<br/>Filter out top 10% sharp singular directions"]
    D --> E["Curvature-Conditioned Multiscale Fusion<br/>msign fast momentum + flat slow momentum"]
    E --> F["Sphere Retraction Update"]
```

### Key Designs

**1. Learnable-Radius Sphere Parameterization: Decoupling Radial Inflation from Effective Learning Rate**

Under standard Euclidean updates with weight decay, adding slow-decay momentum systematically inflates the weight norm through long-horizon noise accumulation (proved in closed form via a random-walk model in Appendix E.2), which collapses the angular effective learning rate $\|\Delta W\|_F / \|W\|_F$. To sever the coupling between weight decay and norm drift, each Transformer weight matrix is re-parameterized as $W = r \widehat{W}$, where $\widehat{W}$ stays on the fixed Frobenius sphere $S_R = \{\|\widehat{W}\|_F = R\}$ and $r \in \mathbb{R}$ is a learnable scalar. Unlike fixed-radius sphere optimizers (such as MuonH and SSO), the learnable scalar adapts automatically to natural scale heterogeneity across blocks and layers; for vocabulary-heterogeneous embedding and output matrices, the authors use row-wise re-parameterization $W = \operatorname{diag}(\gamma)\widehat{W}$ so each token row evolves on its own sphere. Rescaling updates to norm $R$ turns the learning rate $\eta_k$ directly into angular velocity, markedly stabilizing the optimal peak learning rate across training horizons.

**2. Tangent Projection & Parallel Transport: Preventing Geometric Distortion in Slow Momentum**

On a sphere manifold, gradients are projected onto the current tangent space via $P_{T_{W_k} S_R}(G_k) = G_k - \frac{\langle G_k, W_k \rangle}{R^2} W_k$, and momentum stored in the previous tangent space $T_{W_{k-1}} S_R$ cannot simply be added to the new tangent space without accumulating directional error as the iterate curves along the manifold. The method applies the closed-form parallel transport of the Frobenius sphere to both fast and slow momentum buffers before each update:

$$T_{w \to w'}(v) = v - \frac{\langle v, w' \rangle}{R^2 + \langle w, w' \rangle}(w + w')$$

Parallel transport turns out to be decisive specifically for the slow momentum. With $\alpha_{\text{fast}} = 0.05$ (half-life $\approx 14$ steps), the fast momentum spans only a small arc where tangent spaces barely rotate, so omitting transport has negligible effect. In contrast, with $\alpha_{\text{slow}} = 0.001$ (half-life $\approx 700$ steps), the slow buffer aggregates hundreds of steps over substantial tangent-space rotation, making parallel transport indispensable to keep accumulated history aligned with the current geometry.

**3. Online Flat-Direction Subspace Projection: Separating Sharp and Flat Subspaces at Negligible Cost**

Computing exact Hessian eigenspaces per block is prohibitive. Building on empirical evidence that the top eigenspaces of $G^\top G$ and $GG^\top$ align closely with per-row and per-column Hessian sharp subspaces for a matrix $W \in \mathbb{R}^{m \times n}$, the method uses the stabilized Nesterov fast momentum $\widetilde{M}_k^{\text{fast}}$ as a proxy for the gradient. It maintains a low-rank right projection matrix $P_k^{\text{right}} \in \mathbb{R}^{n \times d}$ ($d = 0.1n$, treating the top 10% as sharp) updated via one-step online power iteration, using `msign` instead of expensive QR decomposition for orthogonalization:

$$P_k^{\text{right}} = \operatorname{msign}\!\left((\widetilde{M}_k^{\text{fast}})^\top \widetilde{M}_k^{\text{fast}} P_{k-1}^{\text{right}}\right), \qquad P_k^{\text{left}} = \operatorname{msign}\!\left(\widetilde{M}_k^{\text{fast}} P_k^{\text{right}}\right)$$

The flat-direction operator projects onto the two-sided orthogonal complement and into the tangent space: $Q_k(U) = P_{T_{W_k} S_R}\!\big((I_m - P_k^{\text{left}}(P_k^{\text{left}})^\top)\, U\, (I_n - P_k^{\text{right}}(P_k^{\text{right}})^\top)\big)$. Because Newton-Schulz FLOPs scale quadratically with the smaller matrix dimension, running `msign` on $n \times d$ and $m \times d$ matrices costs only $\approx (d/n)^2 = 1\%$ of the full-matrix `msign`. For embedding and output layers, the top 10% sharpest token rows are identified directly by their Adam second-moment norms, leaving the remaining rows as flat directions.

**4. Curvature-Conditioned Multiscale Fusion: Variance Reduction in Flat Directions without Losing Sharp-Direction Stability**

Even with online subspace tracking, projection errors and rotating Hessian eigenspaces can leak sharp-direction bursts into a purely anisotropic slow momentum, where slow forgetting would sustain oscillations. Instead, `MuonM` runs both fast and slow buffers in parallel: sharp directions rely solely on the `msign`-preconditioned Nesterov fast momentum to adapt rapidly and maintain Edge-of-Stability behavior, while flat directions additionally receive a $\chi$-weighted, row-normalized slow momentum before sphere retraction:

$$U_k = \operatorname{Norm}_R\!\left(P_{T_{W_k} S_R}\operatorname{msign}(\widetilde{M}_k^{\text{fast}})\right) + \chi\, Q_k\!\left(\operatorname{RowScale}_{R/\sqrt{m}}(M_k^{\text{slow}})\right)$$

Using row-wise scaling rather than a bespoke second-order preconditioner for the slow momentum aligns its norm scale with the `msign` update while leveraging the near-block-diagonal inter-row Hessian structure observed in Transformers.

### Loss & Training
- **Parameter-type routing**: 2D Transformer weight matrices use `MuonM` (Algorithm 1); biases, RMSNorm vectors, and grouped radius vectors use sphere-constrained Adam; embedding and output matrices use row-wise sphere-constrained Adam augmented with flat-row slow momentum; standalone scalars (and merged interchangeable scalar radii) use standard Adam without weight decay, sharing the same peak learning rate across all parameter groups.
- **Default hyperparameters**: Unless noted otherwise, $\alpha_{\text{fast}} = 0.05$ (momentum 0.95), $\alpha_{\text{slow}} = 0.001$ (momentum 0.999), $\chi = 0.2$, and a 10% sharp subspace ratio; `msign` uses 6 Newton-Schulz iterations with Polar Express coefficients.
- **Slow-momentum decay warmup**: Because gradients vary rapidly early in training, $\alpha_{\text{slow}, t}$ is warmed up in two stages: held at $\alpha_{\text{fast}}$ during $t \le T_{\text{warmup}}$, smoothly annealed via a reciprocal linear schedule over $(T_{\text{warmup}}, 2T_{\text{warmup}}]$ to $\alpha_{\text{slow}}$, and kept constant thereafter.
- **Peak learning-rate heuristic**: Across model scales and token horizons, `MuonM` requires no separate learning-rate grid search—setting its peak learning rate to approximately $2/3$ of the tuned `MuonS` peak learning rate works reliably out of the box.

## Key Experimental Results

### Main Results
All models are pretrained on a 350B-token corpus covering dense LLaMA architectures (0.12B–1.4B, ~100 tokens per parameter [TPP], ~0.5M token batch size) and MoE models with Multi-head Latent Attention and a shared expert (0.64B/A0.13B and 2.3B/A0.36B, ~500 tokens per activated parameter, 4M token batch size), under both cosine and WSD schedules. Since most training trajectories are reported as loss curves, the table below consolidates the exact quantitative results and scaling-law fits reported in the paper:

| Setting / Model | Metric | MuonM (Ours) | MuonS (Sphere Baseline) | Muon (WD Baseline) | Gain / Summary |
|---|---|---|---|---|---|
| Dense 0.12B (100 TPP, Cosine) | Relative terminal val. loss | **Lowest** | +0.019 higher than MuonM | +0.028 higher than MuonM | -0.028 vs. Muon, -0.019 vs. MuonS; clearly outperforms AdEMAMix & EMA-Nesterov |
| Dense 0.12B–1.4B (0.12B/0.25B/0.6B/1.4B) | Terminal val. loss across scales | **Lowest** | ~+0.02 higher than MuonM | ~+0.03 higher than MuonM | Consistent advantage across all four dense model sizes |
| Dense 0.12B Extended Horizon (100–1000 TPP) | Fitted asymptotic loss $L_\infty$ ($L(N)=L_\infty+AN^{-\gamma}$) | **2.8884** | 2.9100 | 2.9157 | Performance gap widens as training token budget grows |
| Dense 0.12B (20k → 200k steps) | Optimal peak LR shift | 7e-3 → 4.5e-3 ($\approx 2/3$ of MuonS) | 1e-2 → 7e-3 | 5e-3 → 1e-3 | Sphere-constrained methods exhibit mild LR drift and stronger horizon transferability |
| MoE 0.64B (A0.13B) & 2.3B (A0.36B) | Terminal val. loss (Cosine & WSD) | **Lowest** | Second lowest | Highest | Gains transfer robustly from dense to MoE models and to WSD schedules |

### Ablation Study
The table summarizes component ablations and baselines on Dense-0.12B (Sections 4, 6.1, 6.2 and Figures 3, 5, 6):

| Config | Relative Loss / Outcome | Note |
|---|---|---|
| MuonM (full model) | **Baseline (-0.028 vs. Muon, -0.019 vs. MuonS)** | Sphere constraint + flat-direction slow momentum + parallel transport |
| Naive multiscale momentum + WD (Alg. 3, $\lambda=0.1$) | Only -0.008 vs. Muon (< 0.01) | Slow momentum inflates weight norm and collapses effective LR |
| Naive multiscale momentum + higher WD ($\lambda=0.2$) | Worse terminal loss than Muon | Restores weight norm to baseline level but harms optimization quality |
| Sphere-only MuonS ($\chi=0$) | -0.009 vs. Muon; beats MuonH & SSO | Learnable scalar radius adapts to block heterogeneity, without multiscale speedup |
| MuonM Sharp (replace $Q_k$ with sharp projection) | Notable loss increase over MuonM (> +0.01 in Fig. 5) | Slow momentum along sharp directions injects bias and destabilizes training |
| Remove fast-momentum parallel transport (`no T: mfast`) | Negligible change vs. MuonM | Fast momentum half-life is ~14 steps; tangent space barely changes |
| Remove slow-momentum parallel transport (`no T: mslow`) | Significant loss increase vs. MuonM | Slow momentum half-life is ~700 steps; skipping transport accumulates geometric error |
| Remove both parallel transports (`no T: mfast, slow`) | Similar degradation to `no T: mslow` | Confirms parallel transport is specifically required for the slow buffer |

### Key Findings
- **Sphere constraints unlock multiscale momentum rather than merely adding an independent gain**: Adding flat-direction slow momentum to weight-decayed Muon yields only a -0.008 improvement, whereas adding it on top of sphere-constrained `MuonS` yields a -0.019 net drop (-0.028 total over Muon), confirming that preventing effective learning-rate collapse is essential.
- **Both curvature selectivity and slow-momentum parallel transport are critical**: Redirecting slow momentum to sharp directions degrades performance sharply, and dropping parallel transport hurts only when removed from the slow momentum—matching the ~50x gap in decay half-lives (14 vs. 700 steps).
- **Strong scaling over extended horizons and mild LR drift**: Across 100–1000 TPP on Dense-0.12B, `MuonM` attains the lowest fitted asymptotic loss ($L_\infty = 2.8884$ vs. $2.9100$ for `MuonS` and $2.9157$ for `Muon`) with a widening margin, while its optimal peak learning rate shifts gently (`7e-3` to `4.5e-3`) compared with `Muon` (`5e-3` to `1e-3`).
- **Theory aligns with empirical acceleration**: Under a power-law feature-space linear regression proxy (Theorem 7.2 and Corollary 7.5), flat-direction slow momentum allows a smaller step size that simultaneously suppresses noise accumulation and accelerates signal learning, yielding an optimal excess-risk ratio of $\Gamma_\chi^{-s/(s+1)}$ and an iteration-complexity speedup of $\Gamma_\chi^{-1}$ that grow with $\chi/\alpha_{\text{slow}}$.

## Highlights & Insights
- **Pinpointing why naive multiscale momentum stalls in LLM pretraining**: Rather than stopping at empirical tuning, the authors pair norm-evolution curves with a stochastic random-walk analysis to expose slow-momentum-induced norm inflation and effective learning-rate collapse, explaining why raising weight decay backfires and motivating sphere constraints.
- **Lightweight online curvature tracking**: Combining Nesterov fast momentum with one-step power iteration and `msign` orthogonalization reduces flat-direction projection cost to ~1% of a full `msign` call, while FSDP sharding keeps the extra slow-momentum state memory and communication overhead marginal.
- **Unified continuous-time ODE lens**: Appendix D casts `MuonM`, AdEMAMix, GPA, EMA-Nesterov, and SODA into a single polynomial differential-operator framework $A(\frac{d}{dt})w_t + B(\frac{d}{dt})\nabla f(w_t)=0$ (third-order ODE for two timescales), offering a principled blueprint for higher-order momentum designs.
- **Transferable optimizer building block**: The combination of learnable-radius sphere constraints, parallel transport for slow states, and low-rank flat subspace filtering is already demonstrated on row-wise Adam for embeddings and can naturally extend to AdamW or SOAP.

## Limitations & Future Work
- **Author-acknowledged open questions**: First, optimal learning-rate schedules tailored to sphere-constrained optimizers remain unexplored beyond standard cosine and WSD schedules. Second, the slow momentum currently uses simple row-wise scaling rather than a dedicated preconditioner, leaving potential further speedups on the table.
- **Evaluation scope and systems metrics**: While experiments span 0.12B–2.3B dense and MoE models and up to 1000 TPP at small scale, the paper does not report downstream benchmark evaluations (e.g., reasoning or coding tasks), 7B+ runs, or wall-clock throughput (tokens/s) overhead measurements.
- **Static-subspace theoretical assumptions and fixed sharp ratio**: The quadratic proxy analysis assumes a fixed flat-direction projector $Q$ and ignores manifold curvature coupling; similarly, the 10% sharp subspace ratio is fixed globally rather than adapted across layers or training stages.

## Related Work & Insights
- **vs AdEMAMix / EMA-Nesterov / GPA / SODA**: Prior enhanced-momentum methods also combine multiple timescales or primal/look-ahead averaging, but apply slow momentum across the full parameter space under standard weight decay. By restricting slow momentum to flat directions and switching to sphere constraints, `MuonM` outperforms both AdEMAMix and EMA-Nesterov by a clear margin on Dense-0.12B.
- **vs MuonH / SSO**: Recent sphere-constrained optimizers eliminate weight decay via fixed Frobenius or spectral spheres without multiscale momentum. `MuonS` already surpasses MuonH and SSO thanks to its learnable scalar radius, and `MuonM` widens the gap further by injecting flat-direction slow momentum with parallel transport.
- **vs Flat-Direction LR Amplification (Sharpness Disparity / BSFA / Flat-Direction Enhancement)**: Prior flat-direction accelerators scale up step sizes along flat subspaces, which also amplifies stochastic noise. This work retains the subspace-separation insight but accelerates via slow-momentum variance reduction instead of step-size amplification, yielding steadier gains.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly synthesizes curvature-conditioned multiscale momentum, learnable-radius sphere constraints, and parallel transport to resolve norm inflation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across dense/MoE models (0.12B–2.3B), extended 100–1000 TPP scaling, and targeted ablations, though missing downstream evals and wall-clock throughput tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative linking toy diagnostics, failure analysis, manifold algorithm design, and power-law quadratic theory.
- Value: ⭐⭐⭐⭐⭐ Practically compelling drop-in upgrade over Muon with minimal compute overhead and stable learning-rate transfer across horizons.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)
- [\[ICLR 2027\] Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy](bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc.md)
- [\[ICML 2026\] AdaGC: Enhancing LLM Pretraining Stability via Adaptive Gradient Clipping](../../ICML2026/optimization/adagc_enhancing_llm_pretraining_stability_via_adaptive_gradient_clipping.md)
- [\[ICLR 2027\] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design](search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri.md)
- [\[ICML 2026\] Memory-Efficient LLM Pretraining via Minimalist Optimizer Design](../../ICML2026/optimization/memory-efficient_llm_pretraining_via_minimalist_optimizer_design.md)

</div>

<!-- RELATED:END -->
