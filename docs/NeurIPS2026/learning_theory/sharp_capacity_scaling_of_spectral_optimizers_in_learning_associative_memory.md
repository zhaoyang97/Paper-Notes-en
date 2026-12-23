---
title: >-
  [Paper Note] Sharp Capacity Scaling of Spectral Optimizers in Learning Associative Memory
description: >-
  [NeurIPS 2026][Spectral Optimizers] This paper rigorously establishes sharp capacity scaling laws for the spectral optimizer Muon on linear associative memory under non-orthogonal Gaussian embeddings and power-law frequencies, proving that one step of Muon recovers $\widetilde{\Theta}(d^{1+\frac{1}{2\alpha}})$ items—matching second-order Newton's method using only first-order information—while saturating at a substantially larger critical batch size.
tags:
  - "NeurIPS 2026"
  - "Spectral Optimizers"
  - "Muon"
  - "Associative Memory"
  - "Scaling Laws"
  - "Critical Batch Size"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/sharp_capacity_scaling_of_spectral_optimizers_in_learning_associative_memory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/sharp_capacity_scaling_of_spectral_optimizers_in_learning_associative_memory/) for clean math rendering, diagrams, and cross-venue search.

# Sharp Capacity Scaling of Spectral Optimizers in Learning Associative Memory

**Conference**: NeurIPS 2026  
**arXiv**: [2603.26554](https://arxiv.org/abs/2603.26554)  
**OpenReview**: [https://openreview.net/forum?id=oNlQTzdbf5](https://openreview.net/forum?id=oNlQTzdbf5)  
**Paper**: [https://arxiv.org/abs/2603.26554](https://arxiv.org/abs/2603.26554)  
**Area**: Learning Theory  
**Keywords**: Spectral Optimizers, Muon, Associative Memory, Scaling Laws, Critical Batch Size  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/sharp_capacity_scaling_of_spectral_optimizers_in_learning_associative_memory/](https://en.papernotes.org/NeurIPS2026/learning_theory/sharp_capacity_scaling_of_spectral_optimizers_in_learning_associative_memory/)  

## TL;DR
This paper rigorously establishes sharp capacity scaling laws for the spectral optimizer Muon on linear associative memory under non-orthogonal Gaussian embeddings and power-law frequencies, proving that one step of Muon recovers $\widetilde{\Theta}(d^{1+\frac{1}{2\alpha}})$ items—matching second-order Newton's method using only first-order information—while saturating at a substantially larger critical batch size.

## Background & Motivation
In large language model (LLM) pretraining with billions of parameters, adaptive first-order algorithms such as Adam and its variants have long served as the standard workhorses. Recently, however, there has been surging interest in matrix-based or spectral optimizers—most notably Muon—which explicitly leverage the 2D geometric structure of weight matrices and deliver striking empirical gains over traditional first-order optimizers, particularly at large batch sizes. By updating weight matrices along the polar factor (spectral orthogonalization) of the negative gradient, Muon corresponds to steepest descent with respect to the spectral norm. Yet, despite its remarkable practical efficacy, a rigorous theoretical explanation of why and when this spectral update outperforms standard gradient updates has remained elusive.

Existing theoretical investigations of spectral optimizers in associative memory tasks have largely relied on the simplifying assumption that token embeddings are mutually orthogonal. While orthogonality makes the polar map tractable, it imposes a fundamental bottleneck: the total number of stored facts $N$ cannot exceed the embedding dimension $d$. In real transformers, however, knowledge representation relies heavily on feature superposition, where a weight matrix of size $d \times d$ can store up to $\widetilde{\Theta}(d^2)$ associations in an information-theoretic sense. Furthermore, word frequencies in natural language adhere to Zipf's law—a heavy-tailed power-law distribution—inducing severe gradient anisotropy that standard isotropic analyses fail to capture.

Bridging this gap requires analyzing optimization dynamics in the non-orthogonal, heavy-tailed regime where features reside in dense superposition. **The core idea is to formalize linear associative memory under non-orthogonal Gaussian superposition and power-law item frequencies, showing that Muon's spectral preconditioning acts as a resolution-based amplifier for tail singular modes, enabling single-step Muon to match the recovery capacity and loss decay of second-order Newton's method using only first-order gradients.**

## Method

### Overall Architecture
The task considers a vocabulary of size $N$ where atomic factual associations are modeled by pairs of input embeddings $v_i \sim \mathcal{N}(0, \frac{1}{d}\mathbf{I}_d)$ and unembedding vectors $u_i \sim \mathcal{N}(0, \frac{1}{d}\mathbf{I}_d)$. The objective is to store associations $u_i \approx \mathbf{W}v_i$ via a parameter matrix $\mathbf{W} \in \mathbb{R}^{d \times d}$. The model is trained via multi-class logistic regression where item frequencies follow a power law $p_i \propto i^{-\alpha}$ with exponent $\alpha > 1$.

At each training iteration with batch size $B$, the empirical negative gradient $\mathbf{G} = -\nabla_{\mathbf{W}} L(\mathbf{W}; \mathcal{B})$ is computed. Rather than taking standard gradient steps, Muon computes the singular value decomposition $\mathbf{G} = \mathbf{U}\mathbf{S}\mathbf{V}^\top$ and applies a stabilized filter $h_\lambda(z) = \frac{z}{\sqrt{z^2 + \lambda^2}}$, yielding the update $\mathbf{W}_{t+1} = \mathbf{W}_t + \eta_t h_\lambda(\mathbf{G}_t)$. This spectral transformation dynamically boosts the bulk singular directions corresponding to low-frequency tail associations, enabling rapid recovery of items stored in superposition.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Gaussian Embeddings & Unembeddings<br/>u_i, v_i ~ N(0, I/d), Power-Law p_i ~ i^(-α)"] --> B["Empirical Minibatch Gradient<br/>Negative gradient G = ∑ q_i(u_i - u_bar)v_i^T"]
    B --> C["Spectral Smoothing & Polar Mapping<br/>h_λ(G) = U h_λ(S) V^T, λ ~ d^(-α)"]
    C --> D["Weight Matrix Updates<br/>W_{t+1} = W_t + η h_λ(G_t)"]
    D --> E["Capacity & Critical Batch Size Evaluation<br/>Single-step d^(1+1/(2α)), multi-step d^2"]
```

### Key Designs

**1. Stabilized spectral preconditioning: balancing singular value amplification and operator Lipschitz regularity**
The exact polar map $\text{polar}(\mathbf{G}) = \mathbf{G}(\mathbf{G}^\top \mathbf{G})^{-1/2}$ can become unstable when encountering tiny or degenerate singular values. The paper introduces a smoothed spectral mapping $h_\lambda(z) = \frac{z}{\sqrt{z^2 + \lambda^2}}$, where $\lambda$ serves as an explicit spectral resolution scale: for singular values $s \gg \lambda$, the update approximates orthogonalization $h_\lambda(s) \approx 1$; for $s \ll \lambda$, it preserves linear scaling $h_\lambda(s) \approx s/\lambda$. By setting $\lambda \asymp \max\left\{\frac{(\log d)^{2\alpha+2}}{d^{\alpha}}, \frac{(\log d)^2}{B}\right\}$, the optimizer amplifies bulk singular modes by a factor of $\lambda^{-1} \sim d^\alpha$, while guaranteeing operator $\lambda^{-1}$-Lipschitz continuity to control noise propagation.

**2. Leave-one-out perturbation analysis: controlling non-orthogonal superposition interference**
Without orthogonality, signal logits $u_i^\top \mathbf{W} v_i$ and off-diagonal cross-interaction logits $u_j^\top \mathbf{W} v_i$ exhibit complex dependencies. The authors construct a leave-one-out decomposition $\mathbf{G}_{-i} = \mathbf{G} - q_i u_i v_i^\top$ and define the scalar growth function $\phi(q) = u_i^\top h_\lambda(\mathbf{G}_{-i} + q u_i v_i^\top) v_i$. Utilizing the Daleckii-Krein formula for matrix Fréchet derivatives, they prove that the initial signal slope satisfies $\phi'(0) \gtrsim \frac{h_\lambda(s_{d/2})}{s_{d/2}} \gtrsim \lambda^{-1} \sim d^\alpha$, yielding the signal logit lower bound:
$$\gamma_{ii} \gtrsim \min\left\{\frac{q_i}{\lambda}, 1\right\} - \sqrt{\frac{\log d}{d}}$$
Simultaneously, for interaction terms $j \neq i$, combining block resolvent Cauchy contour integrals with random matrix moment bounds establishes that $|\gamma_{ij}| \lesssim \frac{(\log d)^3}{\sqrt{d}}$ with high probability. Comparing signal against noise yields the exact sharp threshold for item recovery.

**3. Implicit curvature whitening equivalence: how first-order Muon matches second-order Newton**
At initialization, the full loss Hessian factorizes as a Kronecker product $\mathcal{H} = \mathbf{M}_v \otimes \mathbf{\Sigma}_u$. The Newton update executes two-sided preconditioning: $\mathbf{W}_1^{\text{Newton}} \propto \mathbf{\Sigma}_u^{-1} \mathbf{G}_0 \mathbf{M}_v^{-1}$. In contrast, Muon preconditions solely on the right via $\mathbf{G}_0(\mathbf{G}_0^\top \mathbf{G}_0)^{-1/2}$. When embeddings and unembeddings are drawn from isotropic Gaussians, the unembedding sample covariance $\mathbf{\Sigma}_u$ concentrates near the identity, rendering left whitening redundant. Meanwhile, right spectral normalization dynamically whitens the input empirical covariance. Consequently, first-order Muon matches the Newton recovery capacity $\widetilde{\Theta}(d^{1+\frac{1}{2\alpha}})$ without computing or inverting a second-order Hessian.

### Loss & Training
The model optimizes empirical multi-class cross-entropy loss over a minibatch $\mathcal{B} = \{i_1, \dots, i_B\}$:
$$\mathcal{L}(\mathbf{W}; \mathcal{B}) = -\sum_{i \in [N]} q_i \left( u_i^\top \mathbf{W} v_i - \log \sum_{j \in [N]} \exp(u_j^\top \mathbf{W} v_i) \right)$$
where $q_i$ denotes the empirical sample frequency in $\mathcal{B}$. Setting the learning rate to $\eta \asymp (\log d)^{-4}\sqrt{d}$ guarantees both item recovery and an overall loss bound $\mathcal{L}(\mathbf{W}_1^{\text{Muon}}) \le \widetilde{O}(\max\{d^{\frac{1}{2\alpha}+\frac{1}{2}-\alpha}, B^{\frac{1}{\alpha}-1}\})$. Under a thresholded gradient approximation for multi-step trajectories, deflating already-recovered high-frequency items and using a constant step size $\eta \asymp \sqrt{d}$ drives the storage capacity exponentially towards the information-theoretic limit $\widetilde{\Theta}(d^2)$.

## Key Experimental Results

### Main Results
The theoretical scaling exponents and critical thresholds were evaluated on synthetic associative memory tasks as well as on a two-layer transformer performing in-context recall via induction heads. The first table compares the theoretical capacity exponents and critical batch sizes across optimizers. The second table reports out-of-distribution (OOD) accuracy for in-context recall with vocabulary size $N=256$, sequence length $T=24$, and batch size $B=256$ across dimensions.

| Optimizer | 1-Step Capacity Scaling $C(d)$ | vs. 1-Step SGD Ratio | Critical Batch Size $B^\star$ | Multi-Step Early Acceleration Recursion | Asymptotic Capacity Limit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SGD** | $\widetilde{\Theta}(d^{\frac{1}{2\alpha}})$ | Baseline ($1\times$) | $\widetilde{\Theta}(\sqrt{d})$ | $d_{t+1} \approx d^{\frac{1}{2\alpha}} d_t$ (slow linear) | $\widetilde{\Theta}(d^2)$ |
| **Newton** | $\widetilde{\Theta}(d^{1+\frac{1}{2\alpha}})$ | $\sim d \times$ gain | $\widetilde{\Omega}(d^\alpha)$ | Requires explicit full Hessian inversion | $\widetilde{\Theta}(d^2)$ |
| **Muon (Ours)** | $\widetilde{\Theta}(d^{1+\frac{1}{2\alpha}})$ | **$\sim d \times$ gain (matches Newton)** | $\widetilde{\Theta}(d^{\alpha+\frac{1}{2}})$ | $d_{t+1} \approx d^{2-(1-\frac{1}{2\alpha})^t}$ (single-step jump) | $\widetilde{\Theta}(d^2)$ |

### Ablation Study

The following table reports the ablation on the output token power-law exponent $\alpha_o$ (controlling tail heaviness and task difficulty) for a 2-layer transformer at dimension 64 after 512 training iterations:

| Output Distribution Exponent | Muon (OOD Accuracy) | AdamW (OOD Accuracy) | SGD (OOD Accuracy) | Note |
| :--- | :--- | :--- | :--- | :--- |
| $\alpha_o = 0.0$ (Uniform) | ~98.5% | ~97.8% | ~84.2% | Muon and AdamW perform comparably without heavy tails |
| $\alpha_o = 0.5$ (Mild heavy tail) | ~97.2% | ~91.5% | ~68.0% | AdamW starts to exhibit noticeable degradation |
| $\alpha_o = 1.0$ (Standard Zipf law) | ~94.8% | ~76.4% | ~42.3% | AdamW degrades substantially while Muon maintains >90% |
| $\alpha_o = 1.5$ (Severe heavy tail) | **~90.3%** | **~52.1%** | **~18.5%** | **Muon demonstrates strong robustness, outperforming AdamW by 38.2%** |
| $\alpha_o = 2.0$ (Extreme heavy tail) | ~82.6% | ~31.0% | ~5.2% | SGD collapses completely while Muon retains steady recall |

### Key Findings
- **Origins of the large critical batch size**: The experiments confirm that SGD saturates at small batch sizes ($B \approx 100$), whereas Muon continues to harvest near-linear capacity scaling up to $B \asymp d^{\alpha + 1/2}$, explaining why Muon's empirical advantage shines in large-batch training regimes.
- **Early-stage training acceleration**: In multi-step optimization, SGD requires $\lceil 2\alpha \rceil$ steps before stored capacity surpasses the ambient dimension $d$, whereas Muon achieves this in a single step, explaining the rapid early loss drop observed in practice.
- **Anisotropy breakdown**: Ablating the covariance decay exponent $\kappa$ reveals that under strong unembedding anisotropy ($\kappa > 0$), Newton's method remains invariant due to two-sided preconditioning, whereas Muon's performance degrades due to its one-sided spectral orthogonalization.

## Highlights & Insights
- **First-order spectral orthogonalization emulates second-order Newton curvature**: Under isotropic Gaussian superposition, Muon achieves the exact recovery rate of full Newton optimization without requiring any second-order Hessian computation.
- **Mathematical explanation of large-batch scalability**: Provides a theoretical justification for empirical observations that Muon primarily outperforms Adam at massive batch sizes, rigorously quantifying the information-theoretic throughput of spectral preconditioners.
- **Robust analytical framework for non-orthogonal representations**: Integrates random matrix theory, Daleckii-Krein Fréchet calculus, and spectral concentration, establishing a rigorous template for studying optimizers under realistic feature superposition.

## Limitations & Future Work
- **Isotropic Gaussian assumption diverges from real embeddings**: The theoretical equivalence holds under isotropic Gaussian features; when unembeddings exhibit severe anisotropy, Muon lags behind Newton's method, indicating the need for two-sided preconditioning (e.g., SOAP or Shampoo).
- **Multi-step analysis relies on a thresholded gradient heuristic**: The multi-step recursion assumes deflated gradients where learned items are dropped, leaving the rigorous proof for intermediate probabilities $0 < \hat{p}(i \mid i) < 1$ as an open conjecture.
- **Omission of momentum and deeper transformer circuits**: The core theory covers single-matrix memory without momentum; incorporating momentum and extending the analysis to multi-hop reasoning circuits remain promising open directions.

## Related Work & Insights
- **vs. Orthogonal Associative Memory (Wang et al., 2025; Li et al., 2025)**: Prior work assumed orthogonal features, locking capacity at $N \le d$; this work breaks orthogonality to establish the super-dimensional $\widetilde{\Theta}(d^{1+\frac{1}{2\alpha}})$ and multi-step $\widetilde{\Theta}(d^2)$ scaling laws.
- **vs. Empirical Spectral Optimizers (Bernstein et al., 2024; Vyas et al., 2024)**: Bridges the gap between empirical observations of Muon's speedup and formal statistical optimization theory under Zipfian data.
- **vs. Second-Order K-FAC / Shampoo (Martens & Grosse, 2015; Gupta et al., 2018)**: Demonstrates that one-sided spectral orthogonalization suffices when input features are isotropic, suggesting that lightweight Newton-Schulz iterations can effectively replace expensive two-sided matrix inversions in transformer projection layers.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First rigorous derivation of sharp capacity scaling for Muon under non-orthogonal feature superposition and heavy-tailed power laws.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous simulations confirm both scaling exponents and critical batch sizes on synthetic linear memory and 2-layer transformers.
- Writing Quality: ⭐⭐⭐⭐⭐ Flawless narrative structure, deep mathematical exposition, and crystal-clear geometric intuition.
- Value: ⭐⭐⭐⭐⭐ Provides foundational mathematical insights into modern spectral optimization for foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Modern Methods in Associative Memory](../../ICML2025/others/modern_methods_in_associative_memory.md)
- [\[NeurIPS 2026\] Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity](../llm_efficiency/sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity.md)
- [\[NeurIPS 2025\] Dense Associative Memory with Epanechnikov Energy](../../NeurIPS2025/others/dense_associative_memory_with_epanechnikov_energy.md)
- [\[NeurIPS 2026\] Spectral Transformer Neural Processes](https://en.papernotes.org/NeurIPS2026/generative_models/spectral_transformer_neural_processes/)
- [\[NeurIPS 2026\] The Sharp Directions Are Against You: Curvature Analysis of Activation Steering](https://en.papernotes.org/NeurIPS2026/interpretability/the_sharp_directions_are_against_you_curvature_analysis_of_activation_steering/)

</div>

<!-- RELATED:END -->
