---
title: >-
  [Paper Note] Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology
description: >-
  [NeurIPS 2026][reinforcement_learning][Transformer Dynamics] Full Jacobian eigendecomposition and activation-graph community analysis across production LLMs reveal a learned non-normality gradient, a cumulative low-rank bottleneck, and operator-type-governed boundary node amplification.
tags:
  - Interpretability
  - reinforcement_learning
  - Transformer Dynamics
  - Jacobian Spectral Geometry
  - Non-Normality Gradient
  - Network Topology
date: 2026-10-27
content_hash: 6266a4672279cf7c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ/) for clean math rendering, diagrams, and cross-venue search.

# Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14258](https://arxiv.org/abs/2605.14258)  
**Area**: Interpretability
**Keywords**: Transformer Dynamics, Jacobian Spectral Geometry, Non-Normality Gradient, Dimensional Collapse, Activation-Graph Topology  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ/](https://en.papernotes.org/NeurIPS2026/interpretability/dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ/)  

## TL;DR
By performing exact per-layer Jacobian eigendecomposition and activation-graph community detection across three production-scale LLMs, the authors uncover a learned non-normality rotation gradient and a cumulative low-rank bottleneck funneled by structured upper-triangular feedforward dynamics, showing that topological boundary units are amplified or suppressed depending on local operator symmetry.

## Background & Motivation
A foundational goal in mechanistic interpretability is to understand how computation propagates through deep neural networks. While circuit analysis, sparse autoencoders (SAEs), and linear probing have made significant strides in isolating what individual attention heads or MLP features represent, how perturbations are amplified, compressed, or redirected across intermediate layers remains an open challenge. Formalizing network depth as discrete time within a dynamical systems framework offers a principled approach to residual stream evolution, yet prior efforts have largely relied on scalar summaries or coarse regression approximations, leaving the full spectral geometry of trained production LLMs uncharacterized.

The core tension stems from the limitations of conventional singular value decomposition (SVD) and the absence of architectural null controls. Because SVD collapses transformation modes into non-negative scale factors and discards phase, it fundamentally obscures rotational dynamics driven by complex conjugate eigenvalue pairs. Furthermore, without comparisons against an untrained step-0 random initialization sharing identical architecture, it is impossible to disentangle whether observed dimensional bottlenecks reflect inherent inductive biases or learned features of gradient-based optimization. Lastly, how the mesoscale community topology of activation correlations interacts with local linear Jacobian transformations has never been established at scale.

This work addresses these gaps by computing exact, per-sample input-space Jacobians across Llama 3.1 8B, OLMo 3 7B, and Gemma 4 E4B, coupled with complex Schur decomposition interventions and signed Leiden community detection. **Core idea: by performing full spectral decomposition on transformer residual Jacobians across training checkpoints, the study uncovers a learned non-normality rotation gradient and a low-rank dimensional bottleneck driven by structured upper-triangular feedforward modes, establishing that local operator symmetry governs the amplification or suppression of topological boundary units.**

## Method

### Overall Architecture
The residual update across a transformer block follows $\mathbf{h}_{\ell+1} = \mathbf{h}_{\ell} + f_{\ell}(\mathbf{h}_{\ell})$, whose local first-order dynamics is given by the per-layer Jacobian $J_{\ell} = \frac{\partial \mathbf{h}_{\ell+1}}{\partial \mathbf{h}_{\ell}} = I + \frac{\partial f_{\ell}}{\partial \mathbf{h}_{\ell}}$. The investigation analyzes both local transformations $J_{\ell}$ and the end-to-end cumulative sensitivity product $P_{\ell} = J_{L-1} \cdots J_{\ell}$. Via complex Schur factorization $J_{\ell} = Q_{\ell}(\Lambda_{\ell} + N_{\ell})Q_{\ell}^*$, the operator is disentangled into diagonal spectrum modes $\Lambda_{\ell}$ and strictly upper-triangular non-normal feedforward structures $N_{\ell}$, enabling controlled dose-response ablations alongside signed activation graph community partitioning.

The complete analytical pipeline is illustrated below:

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '12px', 'lineColor': '#2B6CB0'}}}%%
flowchart TD
    A["Residual Stream Sampling<br/>Last-token activations across 1,000 WikiText samples"] --> B["Exact Per-Layer Jacobian<br/>J = I + df/dh via torch.autograd"]
    B --> C["Spectral Geometry & Non-Normality<br/>Complex eigenvalue pairs and self-alignment"]
    C --> D["Cumulative Jacobian Operator<br/>P_ell = J_L-1 ... J_ell dimensional funneling"]
    D --> E["Schur Surgery Intervention<br/>Scaling non-normal feedforward N_ell"]
    C --> F["Signed Activation Correlation Graph<br/>Top-k=20 absolute correlations retained"]
    F --> G["Signed Leiden CPM Detection<br/>Boundary units identified via participation coefficient p_i"]
    E --> H["Dynamics-Topology Coupling Validation<br/>Operator symmetry predicts boundary amplification sign"]
    G --> H
```

### Key Designs

**1. Full Spectral Eigendecomposition and Three-Regime Non-Normality Gradient**
To capture rotational dynamics invisible to standard SVD, the authors compute exact input-space Jacobians ($4,096 \times 4,096$ for Llama/OLMo, $2,560 \times 2,560$ for Gemma) and perform full eigendecomposition on sample-averaged Jacobians. Across all models, approximately 98% of eigenvalues appear as complex conjugate pairs, indicating that residual updates operate via coupled 2D spiral rotation and stretching. To characterize operator geometry, the authors evaluate the self-alignment of leading singular vectors $\|V_{k}^\top U_{k}\|_F^2 / k$ ($k=64$) alongside the Henrici departure from normality $\delta(J) = \sqrt{\|J\|_F^2 - \sum |\lambda_i|^2} / \|J\|_F$. Depth-wise profiles reveal three distinct regimes: early layers (0–4) act as highly anisotropic, non-normal near-pure rotators (self-alignment $\approx 0.04$); mid layers (5–19) contract the condition number; late layers (20–31) shift toward symmetry (self-alignment rising to 0.55–0.70). By isolating the residual operator $R_{\ell} = J_{\ell} - I$, whose self-alignment remains below 0.20 throughout, the authors prove that late-layer symmetry is driven by the residual identity progressively dominating block computation.

**2. Schur Surgery Disentangling Non-Normality from the Cumulative Low-Rank Bottleneck**
End-to-end perturbation propagation is governed by the cumulative Jacobian $P_{\ell} = J_{L-1} \cdots J_{\ell}$, whose effective rank is defined as:
$$\text{erank}(P_{\ell}) = \exp\left(-\sum_i p_i \log p_i\right), \quad p_i = \frac{\sigma_i^2}{\sum_j \sigma_j^2}$$
Effective rank collapses from hundreds of dimensions down to $\sim 4 - 40$ at full composition ($6.7$ in Llama 3.1, $5.9$ in Gemma). To determine whether this funneling stems from the eigenvalue spectrum or from non-normal feedforward interactions, the authors introduce Schur surgery: holding the spectrum $\Lambda_{\ell}$ and Schur basis $Q_{\ell}$ fixed, the strictly upper-triangular component $N_{\ell}$ is modulated by dose $c \in [0, 2]$ such that $J_{\ell}(c) = Q_{\ell}(\Lambda_{\ell} + c N_{\ell})Q_{\ell}^*$. Zeroing non-normality ($c=0$) largely dissolves the bottleneck, causing effective rank to recover by $6.4\times$ in Llama (to $45.4$) and $5.7\times$ in OLMo (to $314.0$). Replacing $N_{\ell}$ with Frobenius-matched random noise (Control A) inflates effective rank to $215.9$, demonstrating that dimensional funneling is fundamentally driven by learned, structured upper-triangular non-normality rather than eigenvalue magnitudes.

**3. Operator-Type-Governed Coupling Between Community Boundaries and Jacobian Amplification**
To bridge network topology with local dynamics, sparse signed correlation graphs are constructed from residual activations across 64 sub-layer snapshots, partitioned into 66–87 communities via signed Leiden CPM ($\gamma=0.001$). For each unit, bridging characteristics are quantified via the participation coefficient:
$$p_i = 1 - \sum_c \left(\frac{k_{ic}}{k_i}\right)^2$$
Boundary units (top-10% participation) are evaluated against non-boundary units (bottom-10%) for Jacobian column-norm amplification $\|J_{:, i}\|$ using Cohen's $d$ with FDR correction. The results establish that local operator self-alignment predicts both the presence and the sign of boundary-node coupling: in near-symmetric late layers (self-alignment $> 0.5$), boundary units are significantly amplified ($d > 0$), whereas in strongly non-normal early/mid layers (self-alignment $< 0.1$, evident in Gemma), boundary units are preferentially suppressed ($d < 0$). This coupling is entirely absent at step-0 random initialization and emerges monotonically across pretraining (expanding from 0/32 to 24/32 FDR-significant layers in OLMo).

### Theoretical Analysis & Trade-offs
The analysis separates architectural inductive bias from training-installed dynamics:
1. **Architectural Null vs. Learned Properties**: Comparison with the untrained OLMo step-0 baseline proves that adjacent-layer singular subspace decoupling (forward alignment remaining near the random baseline $k/d \approx 0.016$) and mesoscale community variance capture are built into the transformer wiring. Conversely, the non-normality gradient, the cumulative low-rank bottleneck, and the boundary-node amplification coupling are learned phenomena installed by gradient descent.
2. **Transient Amplification and Low-Rank Funneling**: Strongly non-normal operators facilitate transient amplification even when all eigenvalues indicate contraction. In early layers, this non-normal structure rotates and funnels input representations into a tightly bounded task manifold, enabling feature compression while preserving downstream expressivity.

## Key Experimental Results

### Main Results
Table 1 reports the mean Jacobian self-alignment across early, mid, and late depth regimes for all five model configurations:

| Model / Checkpoint | Early Regime | Mid Regime | Late Regime | Min Layer Self-Alignment |
|---|---|---|---|---|
| OLMo 3 7B (Step 0, Untrained) | 0.635 | 0.951 | 0.979 | Layer 0 (0.016) |
| OLMo 3 7B (Step 1.41M, Trained) | 0.428 | 0.653 | 0.859 | Layer 1 (0.281) |
| Llama 3.1 8B (Final) | 0.073 | 0.299 | 0.556 | Layer 2 (0.040) |
| Gemma 4 E4B (Final) | 0.005 | 0.061 | 0.660 | Layer 9 (0.0003) |

### Ablation Study
Table 2 displays the cumulative effective rank response of $P_{0:L-1}$ under Schur surgery dose scaling, comparing Mode J and Mode R (residual operator surgery):

| Model Configuration | Dose $c=0$ (Normal) | Dose $c=1$ (Trained) | Dose $c=2$ (Amplified) | $c=0 / c=1$ Ratio (Mode J) | Mode R Ratio |
|---|---|---|---|---|---|
| Llama 3.1 8B | 45.4 | 7.12 | 2.53 | $6.4\times$ | $7.7\times$ |
| OLMo 3 7B (Step 1.41M) | 314.0 | 55.50 | 12.40 | $5.7\times$ | $5.6\times$ |
| Gemma 4 E4B | 39.3 | 5.92 | 1.60 | $6.6\times$ | $6.7\times$ |

Table 3 details the training trajectory of boundary-node amplification and detection methods in OLMo and Llama:

| Model & Checkpoint | Detection Method | Frac. FDR Sig. (++) | Median Cohen's $d$ | Mean Cohen's $d$ |
|---|---|---|---|---|
| OLMo Step 0 (Untrained) | Signed Leiden CPM ($\gamma=0.001$) | 0.000 (0/32) | 0.007 | 0.003 |
| OLMo Step 471k | Signed Leiden CPM ($\gamma=0.001$) | 0.438 (14/32) | 0.124 | 0.160 |
| OLMo Step 1.41M | Signed Leiden CPM ($\gamma=0.001$) | 0.750 (24/32) | 0.248 | 0.254 |
| Llama 3.1 8B | Signed Leiden CPM ($\gamma=0.001$) | 0.500 (16/32) | 0.131 | 0.116 |

### Key Findings
- **Complex Conjugate Rotational Modes**: Approximately 98% of eigenvalues in trained LLM Jacobians form complex conjugate pairs, demonstrating that transformer residual updates are fundamentally governed by 2D spiral rotations rather than simple scaling.
- **Learned Upper-Triangular Funneling**: When non-normality is eliminated at fixed eigenvalues ($c=0$), cumulative effective rank recovers by $5.7\times$ to $6.6\times$. Replacing the trained non-normal structure with Frobenius-matched random noise (Control A) inflates effective rank to $215.9$ in Llama, demonstrating that dimensionality reduction relies on learned structured feedforward geometry.
- **Monotonic Predictor of Boundary Coupling**: Self-alignment exhibits a strong monotonic Spearman correlation with Cohen's $d$ across all models ($p < 0.01$). Strongly non-normal layers suppress cross-community boundary units, while near-symmetric layers amplify them.

## Highlights & Insights
- **Full Eigendecomposition Closes the SVD Phase Blindspot**: Capturing the $\sim 98\%$ complex conjugate pairs reveals internal rotational coordinate mixing that cannot be detected by singular value spectra alone.
- **Architectural Null Model Clarifies Causality**: Comparing against OLMo step-0 checkpoints establishes that mesoscale community priors and subspace decoupling are architectural, whereas the non-normality gradient and low-rank bottlenecks are strictly learned.
- **Schur Surgery Enables Non-Invasive Dynamical Interventions**: Decoupling diagonal eigenvalues from strictly upper-triangular feedforward interactions isolates the precise mathematical driver of representation funneling.

## Limitations & Future Work
- **Domain Specialization Scope**: Activations and Jacobians are evaluated on last-token representations from WikiText-2; distributional shifts across multi-turn dialogue or complex reasoning domains warrant further validation.
- **Context Constraints**: The computation leverages single-token context evaluations without full KV-cache cross-token interaction sequences.
- **Future Directions**: Extending full Jacobian spectral tracking into post-training RLHF alignment regimes and exploring whether the low-rank Schur bottleneck can inform parameter-efficient architectures.

## Related Work & Insights
- **vs Fu et al. (CAST, 2025)**: While CAST uses linear regression on activations to observe compression cycles (accounting for $\sim 62\%$ of deep variance), this work computes exact input-space differential Jacobians capturing true nonlinear local dynamics.
- **vs Golden (Detached Jacobians, 2025)**: While detached Jacobians with frozen nonlinearities show stable rank collapse to $\sim 1 - 3$, this paper applies full eigendecomposition to expose rotational phases invisible to SVD.
- **vs Jacobs et al. (Dynamical Interpretability, 2026)**: While Jacobs et al. fit DMD to group-averaged states in ViTs, this work analyzes production-scale autoregressive LLMs, providing exact per-sample Jacobians, null model baselines, and bridges to network topology.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering full input-space Jacobian eigendecomposition and Schur causal surgery on production LLMs]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive cross-model analysis across Llama, OLMo, and Gemma with step-0 null comparisons]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptional conceptual clarity bridging dynamical systems theory and complex network analysis]
- Value: ⭐⭐⭐⭐⭐ [Provides foundational empirical benchmarks for transformer interpretability and architectural understanding]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] On The Geometry and Topology of Representations: the Manifolds of Modular Addition](../../ICLR2026/interpretability/on_the_geometry_and_topology_of_representations_the_manifolds_of_modular_additio.md)
- [\[NeurIPS 2026\] Spectral-Spatial Interpretation](https://en.papernotes.org/NeurIPS2026/interpretability/spectral-spatial_interpretation/)
- [\[ICLR 2026\] Temporal Geometry of Deep Networks: Hyperbolic Representations of Training Dynamics for Intrinsic Explainability](../../ICLR2026/interpretability/temporal_geometry_of_deep_networks_hyperbolic_representations_of_training_dynami.md)
- [\[NeurIPS 2026\] Positional versus Symbolic Attention Heads: Learning Dynamics, RoPE Geometry, and Length Generalization](https://en.papernotes.org/NeurIPS2026/interpretability/positional_versus_symbolic_attention_heads_learning_dynamics_rope_geometry_and_l/)
- [\[NeurIPS 2026\] The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network](https://en.papernotes.org/NeurIPS2026/interpretability/the_algorithm_is_not_the_behavior_learned_priors_override_look-ahead_in_a_chess-/)

</div>

<!-- RELATED:END -->
