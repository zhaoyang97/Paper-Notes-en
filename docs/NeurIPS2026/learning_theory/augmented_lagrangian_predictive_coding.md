---
date: 2026-10-29
content_hash: 27394aea50ee600c
description: '[NeurIPS 2026][Learning Theory][predictive coding] By framing predictive
  coding within the augmented Lagrangian method of multipliers and accumulating prediction
  errors into layer-local dual variables, PC-ALM enables ballistic credit propagation
  that matches backpropagation across all depth-width regimes under a matched inference
  budget.'
tags:
- NeurIPS 2026
- Learning Theory
- predictive coding
- augmented Lagrangian
- method of multipliers
- local learning
- credit assignment
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/augmented_lagrangian_predictive_coding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/augmented_lagrangian_predictive_coding/) for clean math rendering, diagrams, and cross-venue search.

# Augmented Lagrangian Predictive Coding

**Conference**: NeurIPS 2026  
**arXiv**: [2605.31022](https://arxiv.org/abs/2605.31022)  
**OpenReview**: [https://openreview.net/forum?id=CBiJrxWtct](https://openreview.net/forum?id=CBiJrxWtct)  
**Paper**: [https://arxiv.org/abs/2605.31022](https://arxiv.org/abs/2605.31022)  
**Area**: Learning Theory  
**Keywords**: predictive coding, augmented Lagrangian, method of multipliers, local learning, credit assignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/augmented_lagrangian_predictive_coding/](https://en.papernotes.org/NeurIPS2026/learning_theory/augmented_lagrangian_predictive_coding/)  

## TL;DR
By framing predictive coding within the augmented Lagrangian method of multipliers and accumulating prediction errors into layer-local dual variables, PC-ALM enables ballistic credit propagation that matches backpropagation across all depth-width regimes under a matched inference budget.

## Background & Motivation
Modern deep learning fundamentally relies on backpropagation (BP), yet biological neural circuits cannot implement it directly. In BP, networks must create and transport error signals strictly in lockstep with forward activations across the entire depth of the architecture, gating weight updates in an orchestrated global sequence. Predictive coding (PC) has emerged as a prominent biologically plausible alternative, replacing the global backward sweep with a layer-local dynamical system driven by energy minimization over inter-layer prediction errors.

However, standard predictive coding inherently reformulates exact network constraints into a quadratic penalty relaxation. Under a realistic finite-inference budget, PC suffers from severe credit-propagation bottlenecks: error signals diffuse slowly across layers like heat flow on a scalar energy landscape, leaving early layers starved of informative gradients. This leads to drastic performance degradation in deep, narrow networks compared to BP. Furthermore, even at equilibrium, the quadratic relaxation introduces an architectural gradient mismatch scaling as $\Theta(L/N)$ that cannot be eliminated without widening the network.

To resolve this limitation, this paper revisits the connection between deep learning constraints and the augmented Lagrangian framework, noting LeCun's 1988 insight that standard Lagrangian multipliers coincide with BP adjoints at feasibility. **Core idea: augment predictive coding with layer-local Lagrange multipliers (PC-ALM) that integrate prediction residuals, transforming slow diffusive heat flow into fast ballistic credit waves that converge exactly to backpropagation gradients at matched inference budgets.**

## Method

### Overall Architecture
PC-ALM formulates deep network training as an equality-constrained optimization problem: minimizing the supervised loss $\frac{1}{2}\|y - W_L h_{L-1}\|^2$ subject to exact layer activation constraints $h_i = \sigma(W_i h_{i-1})$. Rather than relying solely on quadratic penalties, PC-ALM constructs the full augmented Lagrangian $\mathcal{L}_\rho$ by associating a layer-local dual multiplier $\lambda_i$ with each hidden layer. During inference, each sample undergoes alternating primal gradient descent and dual ascent updates; after a budget of $T$ steps, weights are updated using composite credit signals.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Sample (x, y)<br/>Forward init h, set λ=0"] --> B["Primal Step<br/>Gradient descent on augmented Lagrangian"]
    B --> C["Dual Step<br/>Integrate layer-local prediction residual"]
    C -->|Loop T-1 cycles| B
    C --> D["Final Primal Step<br/>Calibrate activations h"]
    D --> E["Weight Learning Step<br/>Update W with composite credit"]
```

### Key Designs

**1. Augmented Lagrangian Energy Formulation: Shifting Prediction Targets via Dual Variables**
Standard PC corresponds to the special case where multipliers are pinned to zero. PC-ALM introduces explicit multipliers $\lambda_i$ for each layer constraint, defining the augmented Lagrangian:
$$
\mathcal{L}_\rho(h,\theta,\lambda) = \frac{1}{2}\|y - W_L h_{L-1}\|^2 + \sum_{i=1}^{L-1} \lambda_i^\top r_i + \frac{\rho}{2}\sum_{i=1}^{L-1} \|r_i\|^2
$$
where $r_i := h_i - \sigma(W_i h_{i-1})$ represents the layer-local prediction error. By completing the square on the cross terms, this objective can be rewritten in an insightful equivalent form:
$$
\mathcal{L}_\rho(h,\theta,\lambda) = \frac{1}{2}\|y - W_L h_{L-1}\|^2 + \frac{\rho}{2}\sum_{i=1}^{L-1} \left\| h_i - \left(\sigma(W_i h_{i-1}) - \frac{\lambda_i}{\rho}\right) \right\|^2 - \frac{1}{2\rho}\sum_{i=1}^{L-1}\|\lambda_i\|^2
$$
The final term is independent of hidden activations $h$ and vanishes during inference gradients. This reveals that PC-ALM maintains the local computational graph of PC, but dynamically shifts each layer's target by $-\lambda_i/\rho$. Consequently, the driving force for updating activations changes from the bare residual $\rho r_i$ to an augmented composite signal $(\rho r_i + \lambda_i)$, feeding accumulated dual feedback directly into local neural dynamics.

**2. Inexact Primal-Dual Recurrence: Achieving Exact BP Adjoints within Finite Budgets**
The classical method of multipliers requires solving the inner primal problem to full convergence before updating dual multipliers, which is computationally intractable in deep nonlinear networks. PC-ALM resolves this by interleaving single primal gradient descent steps with immediate dual accumulation:
$$
h_i \leftarrow h_i - \eta_h \nabla_{h_i}\mathcal{L}_\rho(h,\theta,\lambda), \qquad \lambda_i \leftarrow \lambda_i + \alpha r_i
$$
Initialized from forward activations and $\lambda_i = 0$, the first primal step matches standard PC. The dual variable then accumulates the instantaneous residual $r_i$, acting as a lagged error integrator in subsequent steps. When the dynamical system reaches an equilibrium $(h^\star, \lambda^\star)$, primal feasibility forces the residuals to zero ($r_i \to 0$), restoring activations to their feedforward manifold while the accumulated dual multipliers converge exactly to the true BP adjoints $\lambda_i^\star = -\delta_i = -\frac{d\mathcal{L}}{dh_i}$.

**3. Ballistic Wavefront Propagation: Overcoming Signal Diffusion in Deep Networks**
Standard PC inference behaves as pure heat diffusion on a scalar free energy, where error signals decay exponentially and propagate only to a depth of $O(\sqrt{\rho \eta_h T})$, stalling in deep networks. In contrast, the primal-dual coupling in PC-ALM introduces complex-conjugate eigenvalues in the system's block iteration matrix, generating damped oscillatory wave dynamics. In residual MLPs, long-wavelength dispersion analysis demonstrates a constant group velocity:
$$
v_{\text{credit}} = \sqrt{\alpha \eta_h} \quad (\text{layers per inference step})
$$
This allows credit signals to penetrate uniformly toward the earliest layers in a ballistic wavefront, achieving an effective reach of $R_{\text{ALM}}(T) \approx T\sqrt{\alpha \eta_h}$. The alignment with BP exhibits a sharp inflection point at $t_{\text{infl}} \approx L/\sqrt{\alpha \eta_h}$, after which the network's weight updates snap into near-perfect alignment with true backpropagation.

### Loss & Training
After $T-1$ primal-dual cycles and a final primal step, weight parameters are updated using the composite gradient:
$$
W_i \leftarrow W_i - \eta_\theta \frac{1}{|B|}\sum_{(x,y)\in B} \nabla_{W_i}\mathcal{L}_\rho(h,\theta,\lambda)
$$
The composite credit signal $\lambda_i + \rho r_i$ combines historical integrated feedback with the instantaneous residual. Experiments employ the mean-field scaling framework: hidden layers have scale pre-factors $a_i = 1/\sqrt{LN}$, readout scale $a_L = 1/(\gamma_0 N)$, primal step size $\eta_h = 1/\sigma_{\max}^2(A)$, and dual rate $\alpha = 1.0$. All weights are optimized using Adam with learning rate $\eta_{\text{Adam}} = \eta_0 \gamma_0^2 \sqrt{N/L}$.

## Key Experimental Results

### Main Results
The authors evaluated PC-ALM across a comprehensive $(N,L) \in \{8, 16, 32, 64, 128\}^2$ grid on Fashion-MNIST and MNIST using residual MLPs with identity, tanh, and ReLU activations. Under a matched inference budget of $T=2L$, PC-ALM was compared directly against backpropagation and standard predictive coding.

| Dataset | Architecture & Regimes | BP (Baseline) | PC ($T=2L$) | PC-ALM ($T=2L$) | Relative to PC |
|---|---|---|---|---|---|
| Fashion-MNIST | ReLU, $N=8, L=64$ (Very Deep & Narrow) | 73.5% | 48.2% | **73.1%** | +24.9% (Closes gap) |
| Fashion-MNIST | ReLU, $N=16, L=64$ (Deep Narrow) | 81.2% | 61.4% | **81.0%** | +19.6% (Closes gap) |
| Fashion-MNIST | ReLU, $N=32, L=64$ (Standard Deep) | 85.1% | 76.8% | **85.0%** | +8.2% (Matches BP) |
| Fashion-MNIST | ReLU, $N=128, L=128$ (Deep Wide) | 88.6% | 85.3% | **88.5%** | +3.2% (Matches BP) |
| MNIST | ReLU, $N=8, L=64$ (Very Deep & Narrow) | 88.1% | 62.3% | **87.9%** | +25.6% (Closes gap) |
| MNIST | ReLU, $N=32, L=64$ (Standard Deep) | 96.4% | 90.1% | **96.3%** | +6.2% (Matches BP) |
| MNIST | tanh, $N=32, L=64$ | 95.8% | 89.4% | **95.9%** | +6.5% (Matches BP) |

### Ablation Study
Ablation experiments evaluated the impact of inference budget $T$, dual rate $\alpha$, and network reparameterization.

| Configuration / Ablation | Metric (Fashion-MNIST, $N=32, L=64$) | Cosine Similarity / Observation |
|---|---|---|
| PC-ALM Full ($T=2L, \alpha=1.0$) | **85.0%** Accuracy | Gradient cosine similarity $\cos \approx 0.94$ to BP |
| Reduced Budget $T=L$ ($\alpha=1.0$) | 81.2% Accuracy | Closes partial gap; wavefront has not traversed all layers |
| Dual Rate $\alpha=0$ (Standard PC) | 76.8% Accuracy | Pure penalty relaxation; diffusive stalling in early layers |
| Over-aggressive Dual $\alpha=2.5$ | Diverges / Collapses | Violates Schur stability condition $\eta_h \sigma_i^2 (2\rho+\alpha) < 4$ |
| Parameterization Sweep $\gamma_0 \in [0.1, 4]$ | Robust 84.8% ~ 85.2% | Closely tracks BP across both lazy and rich regimes |

### Key Findings
- **Closing the Deep-Narrow Gap**: Standard PC degrades catastrophically in deep narrow networks ($N=8, 16, L=64$), falling more than 20% behind BP. PC-ALM completely closes this gap across all widths and depths at $T=2L$.
- **Predictable BP Alignment Inflection**: Rather than improving gradually, cosine similarity between PC-ALM and BP gradients snaps sharply into alignment at $t \approx L/\sqrt{\alpha \eta_h}$. Increasing $\alpha$ shifts this inflection earlier, bounded only by the Schur stability ceiling.
- **Order-of-Magnitude Compute Efficiency**: In standard PC, reaching high BP gradient alignment requires widening the network to suppress the $\Theta(L/N)$ mismatch. At $L=32$ ReLU, PC-ALM achieves $0.9$ cosine alignment at an order of magnitude lower FLOPs than widening PC.

## Highlights & Insights
- **Unified Lagrangian Foundation**: The paper bridges the gap between biologically plausible predictive coding and classical constrained optimization, demonstrating that the augmented Lagrangian naturally combines the stability of PC's quadratic penalty with the exact gradient recovery of Lagrange multipliers.
- **Ballistic Wave Dynamics via Dual Memory**: By augmenting layer activations with a lagged error integrator, the dynamics upgrade from first-order diffusion to second-order wave propagation, distributing credit uniformly across arbitrarily deep networks without signal extinction.

## Limitations & Future Work
- **Theoretical Guarantees Limited to Linear Networks**: Proofs for exact KKT convergence and wave dispersion assume identity activations and zero biases; theoretical convergence guarantees for general nonlinear networks remain an open challenge.
- **Doubled Activation Memory**: Storing dual variables $\lambda_i$ doubles the per-sample activation memory during inference from $LNB$ to $2LNB$.
- **Restricted Empirical Scale**: Evaluations are currently confined to one-epoch training of residual MLPs on MNIST and Fashion-MNIST; scaling to large-scale vision, speech, or Transformer architectures remains unverified.

## Related Work & Insights
- **vs. Predictive Coding (PC / $\mu$PC)**: PC relies on quadratic penalty relaxations that suffer from an inherent $\Theta(L/N)$ gradient bias and diffusive decay; PC-ALM accumulates residuals to enforce hard constraints and recover exact BP gradients.
- **vs. Equilibrium Propagation (EP)**: EP requires a two-phase protocol (free phase followed by a weakly clamped phase) with finite-difference perturbation to estimate gradients; PC-ALM operates within a single seamless inference loop with persistent dual states.
- **vs. ADMM for Deep Networks (Taylor et al., 2016)**: Traditional ADMM often exhibits instability when placing multipliers on every hidden layer; PC-ALM shows that interleaving single-step primal updates with dual accumulation under mean-field scaling is stable and scalable up to 128 layers.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of augmented Lagrangian methods with local predictive coding inference.
- Experimental Thoroughness: ⭐⭐⭐⭐ Exhaustive evaluation across a 128-depth/width grid with comprehensive parameterization sweeps, though larger benchmarks would further strengthen the work.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation combined with clear physical analogies of wave dispersion.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational theoretical framework and a practical algorithm for realizing exact backpropagation gradients in biologically plausible local dynamical systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Boosting for Predictive Sufficiency](../../ICLR2026/learning_theory/boosting_for_predictive_sufficiency.md)
- [\[NeurIPS 2026\] Hybrid Probabilistic Zonotopes for Identifiable and Refinable Predictive Uncertainty](https://en.papernotes.org/NeurIPS2026/learning_theory/hybrid_probabilistic_zonotopes_for_identifiable_and_refinable_predictive_uncerta/)
- [\[NeurIPS 2026\] A Local Geometric Analysis of Maximal Coding Rate Reduction via Error Bounds](https://en.papernotes.org/NeurIPS2026/learning_theory/a_local_geometric_analysis_of_maximal_coding_rate_reduction_via_error_bo/)
- [\[NeurIPS 2026\] The Pareto Frontier of Randomized Learning-Augmented Online Bidding](https://en.papernotes.org/NeurIPS2026/learning_theory/the_pareto_frontier_of_randomized_learning-augmented_online_bidding/)
- [\[NeurIPS 2026\] Beyond Augmented-Action Surrogates for Multi-Expert Learning-to-Defer](beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer.md)

</div>

<!-- RELATED:END -->
