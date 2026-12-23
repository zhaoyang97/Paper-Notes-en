---
title: >-
  [Paper Note] Why Muon Outperforms Adam: A Curvature Perspective
description: >-
  [NeurIPS 2026][optimization][Muon optimizer] Decouples one-step loss decrease into first-order gain and second-order curvature penalty, proving Muon outperforms Adam through lower normalized directional sharpness.
tags:
  - NeurIPS 2026
  - optimization
  - Muon optimizer
  - Adam
  - curvature perspective
date: 2026-10-30
content_hash: 7d8f2a1b9e0c345a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/why_muon_outperforms_adam_a_curvature_perspective/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/why_muon_outperforms_adam_a_curvature_perspective/) for clean math rendering, diagrams, and cross-venue search.

# Why Muon Outperforms Adam: A Curvature Perspective

**Conference**: NeurIPS 2026  
**arXiv**: [2606.04662](https://arxiv.org/abs/2606.04662)  
**OpenReview**: [https://openreview.net/forum?id=KWe4ab5CCr](https://openreview.net/forum?id=KWe4ab5CCr)  
**Paper**: [https://arxiv.org/abs/2606.04662](https://arxiv.org/abs/2606.04662)  
**Code**: [https://github.com/KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)  
**Area**: Optimization  
**Keywords**: Muon optimizer, Adam, curvature perspective, normalized directional sharpness, Hessian spectrum  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/why_muon_outperforms_adam_a_curvature_perspective/](https://en.papernotes.org/NeurIPS2026/optimization/why_muon_outperforms_adam_a_curvature_perspective/)  

## TL;DR
This paper takes a first step toward demystifying Muon's training superiority over Adam from a local curvature perspective, proving that while both optimizers share comparable step sizes and first-order gains, Muon achieves significantly smaller normalized directional sharpness (NDS), which substantially mitigates the second-order curvature penalty and balances update energy across curvature modes.

## Background & Motivation
In recent large language model pretraining, Muon (Momentum Orthogonalized by Newton-Schulz), an optimizer explicitly tailored for matrix parameters, has demonstrated extraordinary empirical training efficiency, achieving roughly a $2\times$ wall-clock speedup over standard Adam across diverse model scales. By spectrally normalizing the gradient momentum matrix—effectively equalizing its nonzero singular values to a common scale—Muon exploits the matrix geometric structure inherent to Transformer weight matrices. Nonetheless, the precise local geometric mechanism underpinning Muon's decisive empirical edge over Adam has remained poorly understood. While several recent studies have sought to explain Muon from the macroscopic vantage points of associative memory capacity and heavy-tailed data distributions, how the microscopic optimization landscape interacts with Muon and Adam updates remains an open question.

The core challenge in answering this question stems from the immense dimensionality and non-convexity of the Transformer training landscape, making full Hessian matrix computation across dynamic pretraining trajectories computationally prohibitive. Prior research on adaptive optimizers has largely focused on coordinate-wise preconditioning or global flatness metrics, failing to disentangle the separate contributions of update magnitude versus update geometric direction to the realized one-step loss decrease. Furthermore, a systematic local curvature framework has been lacking to quantify how the heavy-tailed token distribution and the multi-layer cascaded architecture of Transformers modulate optimizer update trajectories.

This paper tackles the problem by returning to the local second-order Taylor expansion of the training loss, rigorously evaluating optimizer progress at matched validation loss levels to isolate the first-order gradient alignment from the second-order curvature cost. **Core idea: by decomposing the curvature penalty into the squared update norm and Normalized Directional Sharpness (NDS), the paper reveals that Muon's advantage does not arise from larger step sizes or superior first-order gains, but from updates that naturally encounter significantly lower directional curvature; through a Kronecker-structured quadratic model, it theoretically proves that Muon evenly distributes update energy across high- and low-curvature modes, avoiding the severe overshoot and oscillations that plague Adam and gradient descent.**

## Method

### Overall Architecture
The paper establishes an integrated analytical framework that bridges empirical local geometry decomposition and theoretical structured quadratic optimization. In real LLM pretraining trajectories (124M NanoGPT on FineWeb-10B), the framework first uses a second-order Taylor approximation to cleanly factor the realized one-step loss decrease into a first-order gain and a second-order curvature penalty. It then decouples the curvature penalty into update norm and Normalized Directional Sharpness (NDS) to isolate the pure directional geometry from step scale. Next, it analyzes how data imbalance (via controlled Zipf-PCFG corpora) and model depth (via within-layer vs. cross-layer Hessian blocks) shape the NDS advantage. Finally, it constructs a structured quadratic problem reflective of real attention weight Hessians to provide rigorous finite-horizon convergence and sharpness theorems.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Parameter Matrix & Mini-Batch Gradient"] --> B["One-Step Second-Order Taylor Expansion<br/>Decouple first-order gain & curvature penalty"]
    B --> C["NDS & Update Norm Factorization<br/>Separate update magnitude from directional sharpness"]
    C --> D["Within- & Cross-Layer Curvature Decomposition<br/>Localize within-layer dominance & boundary concentration"]
    D --> E["Structured Quadratic Model Proof<br/>Spectral normalization balances curvature modes"]
    E --> F["Theoretical Guarantee & Convergence Insights"]
```

### Key Designs

**1. One-Step Second-Order Taylor Expansion: Decoupling First-Order Gain from Curvature Penalty**
To isolate the local geometric origin of Muon's advantage over Adam, this design expands the mini-batch training loss $\mathcal{L}_D$ around the current weight matrix $W$, rigorously decomposing the realized one-step loss decrease $\Delta_D(W, Z) = \mathcal{L}_D(W) - \mathcal{L}_D(W - Z)$ into a first-order linear reduction and a second-order curvature penalty:
$$\Delta_D(W, Z) \approx \langle G, Z \rangle - \frac{1}{2} \langle Z, \mathcal{H}[Z] \rangle = I_D^{(1)}(W, Z) - I_D^{(2)}(W, Z)$$
where $G = \nabla_W \mathcal{L}_D(W)$ is the mini-batch stochastic gradient, $\mathcal{H} = \nabla_W^2 \mathcal{L}_D(W)$ is the Hessian operator, $I_D^{(1)}$ quantifies the linear decrease along the update direction $Z$, and $I_D^{(2)}$ captures the quadratic loss increase incurred by moving across curved terrain. Across the 124M NanoGPT training trajectory, this second-order approximation exhibits remarkably high predictive accuracy. Empirical measurements at matched validation loss levels demonstrate that Adam and Muon achieve virtually identical first-order gains $I_D^{(1)}$; however, Adam's curvature penalty curve $I_D^{(2)}$ consistently sits well above that of Muon. This establishes that Muon's superior one-step progress is driven almost entirely by a substantially smaller second-order curvature cost.

**2. NDS and Update Norm Factorization: Isolating Directional Sharpness from Step Magnitude**
The curvature penalty $I_D^{(2)}(W, Z) = \frac{1}{2} \langle Z, \mathcal{H}[Z] \rangle$ conflates the absolute scale of the update $\|Z\|_F^2$ with the curvature along its direction. To eliminate any confound arising from differing step sizes, this design introduces the scale-invariant Normalized Directional Sharpness (NDS):
$$\mathcal{S}_F(W; Z) = \frac{\langle Z, \mathcal{H}[Z] \rangle}{\|Z\|_F^2}$$
yielding the clean factorization $I_D^{(2)}(W, Z) = \frac{1}{2} \|Z\|_F^2 \cdot \mathcal{S}_F(W; Z)$. Across pretraining, the ratio of squared Frobenius update norms between Adam and Muon remains tightly anchored around 1.0, confirming that both optimizers take comparable effective step sizes. In contrast, the Adam-to-Muon ratio of curvature penalties tracks the NDS ratio almost perfectly (averaging 1.76 at matched validation loss, and 2.94 at matched training steps). This proves that Muon's reduced curvature cost stems fundamentally from its update direction encountering dramatically lower NDS, navigating through much flatter local basins.

**3. Within- and Cross-Layer Curvature Decomposition: Tracking Sharpness Dynamics across Deep Architectures**
To understand how different layers in the Transformer interact to form the full-model NDS advantage, this design decomposes the overall update $Z = (Z_1, \dots, Z_L)$ and Hessian operator into block-diagonal terms (within-layer curvature $\mathcal{H}_{\ell\ell}$) and off-diagonal blocks (cross-layer interaction curvature $\mathcal{H}_{\ell\ell'}$):
$$\mathcal{S}_F(W_t; Z_t) = \mathcal{S}_F^{\text{within}}(W_t; Z_t) + \mathcal{S}_F^{\text{cross}}(W_t; Z_t) = \sum_{\ell=1}^L \frac{\langle Z_{t,\ell}, \mathcal{H}_{\ell\ell}[Z_{t,\ell}] \rangle}{\|Z_t\|_F^2} + \sum_{\ell \neq \ell'} \frac{\langle Z_{t,\ell}, \mathcal{H}_{\ell\ell'}[Z_{t,\ell'}] \rangle}{\|Z_t\|_F^2}$$
Tracking this decomposition reveals two vital phenomena: first, as pretraining progresses, Muon's cross-layer curvature drops far faster than its within-layer counterpart, causing its within-layer share $\rho_t^{\text{within}} = \mathcal{S}_F^{\text{within}} / \mathcal{S}_F$ to surge from approximately 14% early in training to over 44% in middle and late stages (nearly tripling), whereas Adam's share remains relatively flat around 30%. Second, spatially across depth, approximately 70% of the within-layer Adam–Muon NDS gap is concentrated in the first (L1) and deepest (L12) layers, while middle layers (L2–L7) account for only ~2%. Thus, Muon's mid-to-late curvature advantage is predominantly governed by the internal spectral geometry of individual weight blocks at the input/output boundaries.

**4. Structured Quadratic Model Proof: Spectral Normalization Balances Mode Energies**
Grounding the theory on three empirical facts observed in real Transformer attention Hessians—low Kronecker rank (rank 4 accounts for >85% energy), joint orthogonal approximate diagonalizability (JADE scores >0.84), and heavy-tailed positive curvature spectra ($w_1 / w_{88} \approx 2.59 \times 10^6$)—this design analyzes the canonical quadratic model $\mathcal{Q}(Y) = \mathcal{L}(W_0) - \langle G, Y \rangle + \frac{1}{2} \langle Y, \mathcal{H}[Y] \rangle$. Under intrinsic gradient alignment where the gradient predominantly projects onto high-curvature modes ($\sigma_H > \sigma_L$), gradient descent (GD) and Adam scale updates proportional to residual magnitude, concentrating excessive update energy onto high-curvature directions and suffering from overshoot. In contrast, Muon's spectrally normalized update $Z_t^{\text{Muon}} = \sum_i \text{sgn}(r_{i,t}) M_i$ equalizes the singular values across all active modes, maintaining a strictly uniform NDS $\mathcal{S}_F(Z_t^{\text{Muon}}) = \alpha w_H + (1-\alpha) w_L$. When curvature heterogeneity is sufficiently pronounced such that $\rho + 1 > 1/\alpha > 1 + \sigma_H / \sigma_L$, Muon achieves a strictly smaller average NDS and lower quadratic loss than GD across any finite horizon $T \ge 1$.

## Key Experimental Results

### Main Results
The main experiments compare Muon against Adam and GD on the 124M NanoGPT model (FineWeb-10B corpus) and on structured quadratic optimization benchmarks.

| Experiment Setting / Problem | Metric | Muon | Adam / GD Baseline | Relative Gain / Difference |
|-----------------------------|--------|------|-------------------|----------------------------|
| NanoGPT 124M (Matched Val Loss) | First-order gain $I_D^{(1)}$ | $\approx 1.4 \times 10^{-2}$ | $\approx 1.4 \times 10^{-2}$ (Adam) | Comparable (<3% difference) |
| NanoGPT 124M (Matched Val Loss) | Curvature penalty $I_D^{(2)}$ | $\approx 0.4 \times 10^{-2}$ | $\approx 0.7 \times 10^{-2}$ (Adam) | Muon penalty is ~42.8% lower |
| NanoGPT 124M (Matched Val Loss) | Squared update norm $\|Z_t\|_F^2$ | Baseline 1.00 | 1.01 (Adam/Muon ratio) | Step scales virtually identical |
| NanoGPT 124M (Matched Val Loss) | Normalized Directional Sharpness (NDS) | Baseline 1.00 | 1.76 (Adam/Muon ratio) | Muon NDS is 43.2% lower |
| NanoGPT 124M (Matched Step) | Normalized Directional Sharpness (NDS) | Baseline 1.00 | 2.94 (Adam/Muon ratio) | Muon NDS is 66.0% lower |
| Structured Quadratic Model (Synthetic) | NDS ratio (vs GD) | 0.09 | 0.50 (Adam vs GD) | Muon NDS is 11x smaller than GD |
| Structured Quadratic Model (Synthetic) | Loss decrease ratio (vs GD) | 5.60 | 1.22 (Adam vs GD) | Muon loss drop is 5.6x larger than GD |

### Ablation Study
The ablation investigates: (1) how data imbalance exponent $s \in \{0, 0.5, 1.0\}$ in Zipf-PCFG corpus affects trajectory-averaged NDS; and (2) layer-wise decomposition of within-layer vs. cross-layer NDS contributions across 12 Transformer layers.

| Ablation Dimension | Configuration / State | Metric Value (Muon) | Metric Value (Adam) | Note / Implication |
|-------------------|----------------------|-------------------|-------------------|--------------------|
| Zipf-PCFG Data Imbalance | $s = 0.0$ (Balanced) | Normalized NDS = 1.00 | Normalized NDS = 1.63 | Sharpness gap $\Delta(0) = 0.63$ |
| Zipf-PCFG Data Imbalance | $s = 0.5$ (Moderate) | Normalized NDS = 1.12 | Normalized NDS = 1.95 | Sharpness gap $\Delta(0.5) = 0.83$ |
| Zipf-PCFG Data Imbalance | $s = 1.0$ (Heavy-tailed) | Normalized NDS = 1.25 | Normalized NDS = 2.38 | Gap widens to $\Delta(1) = 1.13$ (1.8x growth) |
| Layerwise: Within-layer share $\rho^{\text{within}}$ | Early training stage | $\approx 14\%$ | $\approx 27\%$ | Cross-layer coupling dominates early |
| Layerwise: Within-layer share $\rho^{\text{within}}$ | Mid-to-late stage | $\approx 44\%$ | $\approx 34\%$ | Muon within-layer share nearly triples |
| Depth Distribution: Gap Share | Boundary layers (L1, L12) | Share $\approx 70\%$ | - | Direct coupling with token embeddings & logits |
| Depth Distribution: Gap Share | Middle layers (L2–L7) | Share $\approx 2\%$ | - | Minimal difference in intermediate representations |

### Key Findings
- Data imbalance actively widens the optimizer curvature gap: as the Zipf parameter $s$ increases from 0 to 1, Adam's NDS surges by 46% (from 1.63 to 2.38), while Muon's NDS grows by only 25% (1.00 to 1.25), expanding the gap by $1.8\times$. This explains why Muon's advantage is particularly pronounced on heavy-tailed natural language corpora.
- Curvature evolution exhibits distinct temporal and spatial localization: Muon's cross-layer interactions diminish rapidly, concentrating its mid-to-late advantage inside single-layer weight matrices, with the boundary layers L1 and L12 accounting for over 70% of the entire within-layer sharpness disparity.
- Empirical verification validates the theoretical assumptions: attention block Hessians have low Kronecker ranks (rank 4 captures >85% energy), orthogonal factors share eigenbases (JADE score >0.84), positive curvatures exhibit extreme power-law decay ($w_1/w_{88} \approx 2.59 \times 10^6$), and gradients align strongly with the top positive-curvature subspace ($\zeta(q) = 87.1\%$).

## Highlights & Insights
- Reframes the understanding of optimizer speedups: challenges the conventional intuition that optimization algorithms accelerate via larger effective step sizes or higher SNR, demonstrating that Muon's core strength lies in choosing update directions that incur minimal Normalized Directional Sharpness (NDS).
- Elucidates the implicit smoothing mechanism of spectral normalization (Newton-Schulz iterations): by constraining all singular values to 1, Muon prevents the gradient from over-allocating update energy into sharp eigenmodes, maintaining an unbiased balance between fast-progress flat directions and stiff high-curvature directions.
- Provides a theoretical foundation for recent Muon variants: explains why methods that deliberately shift update energy toward flatter Hessian subspaces (such as flat-direction enhancement) yield further acceleration, as they directly reduce NDS and lower second-order curvature penalties.

## Limitations & Future Work
- The empirical and theoretical analyses focus primarily on causal autoregressive Transformers; verifying whether these curvature insights generalize to diffusion models, convolutional backbones, or vision-language models remains open for future research.
- The theoretical convergence proof adopts a simplified two-level curvature grouping with zero momentum ($\mu = 0$); extending the analysis to continuous power-law eigenvalue distributions and non-zero momentum accumulators will provide even tighter characterizations.
- Exact Hessian computation is too costly for online training; developing lightweight, streaming NDS estimators could enable adaptive hyperparameter tuning or dynamic momentum mixing rules.

## Related Work & Insights
- **vs Adam (Kingma & Ba, 2014)**: Adam normalizes updates coordinate-wise via second-moment moving averages, ignoring the 2D singular value geometry of weight matrices and overshooting along sharp curvature axes; Muon enforces spectral orthogonality on matrix manifolds, achieving a 43% lower NDS and avoiding excessive curvature penalties.
- **vs Associative Memory Explanations (Wang et al., 2025b)**: While associative memory perspectives interpret Muon's benefits through balanced capacity in learning tail tokens, this work provides a complementary microscopic geometric explanation by showing that heavier data tails directly widen the local NDS gap between Adam and Muon.
- **vs K-FAC & Second-Order Preconditioners (Martens & Grosse, 2015)**: K-FAC explicitly approximates and inverts the Kronecker-factored Fisher matrix with immense compute and memory overhead; Muon achieves a comparable balancing of update energy across orthogonal curvature eigenmodes via efficient Newton-Schulz polynomial iterations without ever computing a matrix inverse.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering local curvature and second-order Taylor perspective to explain Muon's empirical dominance over Adam.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous alignment across 124M LLM pretraining, synthetic Zipf-PCFG controlled imbalance, and detailed block-Hessian spectral diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Flawless narrative structure, consistent mathematical formulation, and tight coupling between empirical findings and theoretical proofs.
- Value: ⭐⭐⭐⭐⭐ Delivers vital theoretical foundations and geometric diagnostics for the design and analysis of next-generation LLM optimizers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] When and How to Canonize: a Generalization Perspective](https://en.papernotes.org/NeurIPS2026/learning_theory/when_and_how_to_canonize_a_generalization_perspective/)
- [\[NeurIPS 2026\] The Sharp Directions Are Against You: Curvature Analysis of Activation Steering](https://en.papernotes.org/NeurIPS2026/interpretability/the_sharp_directions_are_against_you_curvature_analysis_of_activation_steering/)
- [\[NeurIPS 2026\] Why Latent Actions Fail, and How to Prevent It](../robotics/why_latent_actions_fail_and_how_to_prevent_it.md)
- [\[NeurIPS 2026\] Deep Ensembles for Epistemic Uncertainty: A Frequentist Perspective](https://en.papernotes.org/NeurIPS2026/learning_theory/deep_ensembles_for_epistemic_uncertainty_a_frequentist_perspective/)
- [\[NeurIPS 2026\] Mitigating Over-squashing without Rewiring: A Sheaf Effective Resistance Perspective](https://en.papernotes.org/NeurIPS2026/graph_learning/mitigating_over-squashing_without_rewiring_a_sheaf_effective_resistance_perspect/)

</div>

<!-- RELATED:END -->
