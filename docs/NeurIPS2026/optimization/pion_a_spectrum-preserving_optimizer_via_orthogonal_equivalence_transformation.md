---
title: >-
  [Paper Note] Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation
description: >-
  [NeurIPS 2026][Optimization & Theory][Pion] A spectrum-preserving optimizer that updates LLM weight matrices via left-right orthogonal Lie group rotations, strictly maintaining singular values and minimal hyperspherical energy.
tags:
  - NeurIPS 2026
  - Optimization & Theory
  - Pion
  - Spectrum Preserving
  - LLM Pretraining
date: 2026-10-30
content_hash: 7d8f3192a0e41b85
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/pion_a_spectrum-preserving_optimizer_via_orthogonal_equivalence_transformation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/pion_a_spectrum-preserving_optimizer_via_orthogonal_equivalence_transformation/) for clean math rendering, diagrams, and cross-venue search.

# Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12492](https://arxiv.org/abs/2605.12492)  
**OpenReview**: [https://openreview.net/forum?id=xFbqlwBtwM](https://openreview.net/forum?id=xFbqlwBtwM)  
**Code**: [https://spherelab.ai/pion](https://spherelab.ai/pion)  
**Area**: Optimization & Theory  
**Keywords**: spectrum-preserving optimizer, orthogonal equivalence transformation, training stability, Lie algebra momentum, LLM pretraining  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/pion_a_spectrum-preserving_optimizer_via_orthogonal_equivalence_transformation/](https://en.papernotes.org/NeurIPS2026/optimization/pion_a_spectrum-preserving_optimizer_via_orthogonal_equivalence_transformation/)  

## TL;DR
To resolve weight spectrum drift and activation explosion in large language model training, this paper proposes Pion, an optimizer derived from orthogonal equivalence transformations that modulates weight geometry via left and right orthogonal Lie group rotations while strictly preserving singular values, achieving stable and efficient training even in normalization-free and 200-layer ultra-deep networks.

## Background & Motivation
As large language models continue to scale in both parameter counts and training horizon, designing optimizers that achieve high convergence efficiency while maintaining numerical stability remains a pressing challenge. The Maximal Update Parameterization ($\mu$P) framework establishes that bounding the spectral norms of both weight matrices and their updates is essential to maintain constant-scale activations across varying widths and prevent catastrophic loss divergence. Recently, optimizers such as Muon have emerged as compelling alternatives to AdamW by performing steepest descent under the spectral norm via update orthogonalization. However, because Muon fundamentally operates as an additive update, the singular value spectra of the weight matrices themselves inevitably drift over extended optimization trajectories, requiring ad-hoc normalizations or explicit spectral retraction heuristics.

The fundamental tension stems from the fact that conventional additive optimizers (such as AdamW and Muon) tightly couple directional rotation with magnitude scaling, causing deep Transformers to suffer from unchecked growth in attention logits, explosive feed-forward activation norms, and layer-wise representational degradation. Prior work POET attempted to fix the weight spectrum by explicitly reparameterizing each weight matrix as the product of two trainable orthogonal matrices and a fixed random base weight $\bm{W} = \bm{R}\bm{W}_0\bm{P}$. Although this construction ensures spectrum preservation by design, optimizing over auxiliary orthogonal parameters severely distorts optimization dynamics, giving rise to persistent loss spikes and intricate gradient momentum mismatches.

This paper breaks free from explicit reparameterization by internalizing the orthogonal equivalence transformation directly into continuous Lie group dynamics on the model's actual parameters. **Core idea: formulate weight matrix optimization as Lie group mappings acting on identity rotation factors, using skew-symmetric projection gradients to drive bilateral orthogonal updates $\bm{W}_{t+1} = \exp(-\eta \bm{G}^{\text{out}}_t) \bm{W}_t \exp(-\eta \bm{G}^{\text{in}}_t)$, directly updating weights while provably preserving the full singular-value spectrum and minimum hyperspherical energy configuration.**

## Method

### Overall Architecture
Pion's optimization mechanism is grounded on the iso-spectral manifold. For any weight matrix $\bm{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, its state at iteration $t$ can be trivially written as $\bm{W}_t = \bm{I}_{d_{\text{out}}} \bm{W}_t \bm{I}_{d_{\text{in}}}$. Rather than introducing auxiliary parameter matrices, Pion updates the two identity factors directly on the orthogonal Lie group, generating coupled left and right orthogonal equivalence transformations that rotate only the row and column subspaces of $\bm{W}_t$ while holding all singular values strictly invariant.

The end-to-end pipeline first constructs Lie algebra skew-symmetric gradients on both the input and output tangent spaces from the backpropagated Euclidean gradients. First-order momentum and second-moment statistics are then accumulated intrinsically within the Lie algebra. Next, a first-order approximated RMS scale-consistent scaling factor modulates the rotation velocity according to matrix dimensions. Finally, a second-order truncated Taylor series approximation maps the Lie algebra updates back onto the orthogonal group, with optional alternating step execution to drastically reduce computational overhead.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Backprop Gradient G_t & Weight W_t"] --> B["Lie Algebra Skew-Symmetric Projection<br/>Construct G_in & G_out"]
    B --> C["Lie Algebra Momentum Accumulation<br/>First-order m & Second-moment v"]
    C --> D["Adaptive Direction Vector A_in, A_out"]
    D --> E["RMS Scale-Consistent Scaling<br/>Compute Scalar Factor alpha_t"]
    E --> F["Second-Order Exponential Map<br/>Single or Bilateral Orthogonal Rotation"]
    F --> G["Updated Weight W_t+1<br/>Preserved Singular Value Spectrum"]
```

### Key Designs

**1. Lie algebra skew-symmetric projection: decoupling rotation from magnitude drift**

Standard Euclidean gradient descent entangles directional updates with vector norm scaling, inducing activation variance drift in deep networks. Pion differentiates with respect to the two identity operators and enforces skew-symmetry to project them onto the Lie algebra $\mathfrak{so}(d)$:
$$\bm{G}^{\text{in}}_{t} = \bm{W}_{t}^{\top} \bm{G}_{t} - (\bm{W}_{t}^{\top} \bm{G}_{t})^{\top}, \quad \bm{G}^{\text{out}}_{t} = \bm{G}_{t} \bm{W}_{t}^{\top} - (\bm{G}_{t} \bm{W}_{t}^{\top})^{\top}$$
Using the matrix exponential maps $\bm{R}_t = \exp(-\eta \bm{G}^{\text{out}}_t)$ and $\bm{P}_t = \exp(-\eta \bm{G}^{\text{in}}_t)$, given the singular value decomposition $\bm{W}_t = \bm{U}_t \bm{\Sigma}_0 \bm{V}_t^{\top}$, the updated matrix satisfies $\bm{W}_{t+1} = (\bm{R}_t \bm{U}_t) \bm{\Sigma}_0 (\bm{P}_t^{\top} \bm{V}_t)^{\top}$, exactly preserving the initial singular spectrum $\bm{\Sigma}_0$. Geometrically, $\bm{G}^{\text{in}}_t$ and $\bm{G}^{\text{out}}_t$ decompose into independent planar rotations on 2D invariant subspaces; their Frobenius norms reflect average rotational magnitudes while their spectral norms govern the maximum rotation angles, ensuring that the update norm $\|\Delta \bm{W}\|_F$ strictly captures angular deviation rather than norm rescaling.

**2. RMS scale-consistent scaling: dimension-aware rotation velocity alignment**

A naive Lie group update exhibits two critical scaling anomalies: update magnitudes $\|\frac{1}{\eta}\Delta \bm{W}\|_F$ vary widely across identically sized weight matrices within the same layer, and the bilateral rotation angles between input and output subspaces show pronounced imbalance, leading to early training divergence under large learning rates. Pion introduces a per-weight scalar $\alpha_t$ to enforce proportional update scaling ($\mathrm{RMS}(\Delta \bm{W}/\eta) \approx \text{const}$). To avoid the double-FLOP penalty of evaluating exact exponential maps, it employs a first-order approximation $\Delta \bm{W}/\eta \approx - \bm{G}^{\text{out}}_t \bm{W}_t - \bm{W}_t \bm{G}^{\text{in}}_t$ to compute:
$$\alpha_{t} \approx \frac{c \sqrt{d_{\text{out}} d_{\text{in}}}}{\|\bm{A}^{\text{out}}_t \bm{W}_{t-1} + \bm{W}_{t-1} \bm{A}^{\text{in}}_t\|_F + \epsilon}$$
This dynamic scaling normalizes the effective angular displacement across diverse parameter shapes, enabling Pion to leverage large learning rates (e.g., $1\times 10^{-3}$) for accelerated and stable convergence.

**3. Intrinsic Lie algebra momentum: geometrically consistent curvature tracking**

Because the iso-spectral manifold has non-zero Riemannian curvature, averaging historical gradients in the Euclidean ambient space introduces directional errors across mismatched tangent spaces. Pion resolves this by tracking first-order momentum $\bm{m}^{\text{in}}_t, \bm{m}^{\text{out}}_t$ and second-moment statistics $\bm{v}^{\text{in}}_t, \bm{v}^{\text{out}}_t$ directly within the Lie algebra:
$$\bm{m}_t^{\text{in}} = \beta_1 \bm{m}_{t-1}^{\text{in}} + (1-\beta_1) \bm{G}_t^{\text{in}}, \quad \bm{v}_t^{\text{in}} = \beta_2 \bm{v}_{t-1}^{\text{in}} + (1-\beta_2) (\bm{G}_t^{\text{in}} \odot \bm{G}_t^{\text{in}})$$
The resulting adaptive direction matrices are given by $\bm{A}^{\text{in}}_t = - \bm{m}^{\text{in}}_t / (\sqrt{\bm{v}^{\text{in}}_t} + \epsilon)$ and $\bm{A}^{\text{out}}_t = - \bm{m}^{\text{out}}_t / (\sqrt{\bm{v}^{\text{out}}_t} + \epsilon)$. Because every iteration evaluates variations relative to the fixed identity element, accumulating statistics within the Lie algebra yields unbiased, geometrically consistent trajectory tracking that consistently surpasses ambient-space momentum formulations.

**4. Second-order exponential approximation and alternate updates: balancing FLOPs and memory**

Computing exact matrix exponentials is computationally prohibitive, while the Cayley transform requires costly matrix inversions. Pion proves that since every optimization step initiates rotation from the group identity, errors do not compound across iterations; therefore, a second-order truncated series $\mathcal{E}_2(\bm{A}, \alpha) = \bm{I} + \eta \alpha \bm{A} + \frac{1}{2}(\eta \alpha \bm{A})^2$ preserves singular values and convergence fidelity. Furthermore, Pion designs an alternating update scheme: odd steps update only the input-side transformation while even steps update only the output-side. While keeping momentum accumulated continuously on both sides, this alternating scheme cuts update-side computation by roughly 50% with an almost negligible loss penalty (+0.23%), delivering superior throughput efficiency.

### Loss & Training
Pion optimizes standard empirical loss objectives $\min_{\bm{W}} f(\bm{W})$. For both pretraining and post-training, it utilizes a cosine learning rate decay schedule down to 1% of the peak value, default momentum coefficients $\beta_1=0.9, \beta_2=0.95$, and an RMS scaling constant $c=0.2$. In multi-head self-attention, Pion applies updates per attention head or separately to query, key, value, and projection matrices. In memory-constrained settings, omitting the second-order momentum buffer (Pion w/o 2nd Moment) lowers per-GPU memory usage by 24.3%, dropping below both AdamW and Muon with minimal impact on accuracy.

## Key Experimental Results

### Main Results
On LLaMA-1.3B pretraining (54B tokens on the C4 dataset, ~400K optimizer iterations) and standard downstream zero-shot reasoning benchmarks, Pion achieves superior generalization over AdamW and Muon:

| Model / Benchmark | Metric | Pion | Muon | AdamW | Gain / Note |
|---|---|---|---|---|---|
| LLaMA-1.3B (Pretraining) | Val Loss (C4) | 2.7350 | **2.7225** | 2.7700 | Comparable to Muon, significantly lower than AdamW |
| ARC-Challenge | Acc (%) | **26.79** | 25.34 | 25.94 | +0.85% vs AdamW, +1.45% vs Muon |
| ARC-Easy | Acc (%) | **49.41** | 47.94 | 45.96 | +3.45% vs AdamW, +1.47% vs Muon |
| BoolQ | Acc (%) | **57.58** | 51.56 | 46.30 | +11.28% vs AdamW, +6.02% vs Muon |
| HellaSwag | Acc (%) | **47.34** | 46.70 | 45.10 | +2.24% vs AdamW, +0.64% vs Muon |
| PIQA | Acc (%) | 71.27 | **72.20** | 71.27 | Matches AdamW |
| SciQ | Acc (%) | **73.40** | 71.60 | 70.80 | +2.60% vs AdamW, +1.80% vs Muon |
| TriviaQA | Acc (%) | **2.17** | 1.64 | 1.06 | +1.11% vs AdamW, +0.53% vs Muon |
| WinoGrande | Acc (%) | 53.59 | **53.75** | 51.46 | +2.13% vs AdamW |
| 8-Task Average (Avg) | Mean Acc (%) | **47.69** | 46.34 | 44.74 | **+2.95% over AdamW, +1.35% over Muon** |

In reinforcement learning with verifiable reward (RLVR) using GRPO on mathematical reasoning tasks, Pion consistently outperforms baselines:

| Base Model | Benchmark (avg@K) | Pion | Muon | AdamW | Base Model |
|---|---|---|---|---|---|
| Qwen3-1.7B | AIME24 (avg@32) | **25.42** | 20.42 | 22.71 | 4.06 |
| Qwen3-1.7B | AIME25 (avg@32) | **21.98** | 19.27 | 20.94 | 10.10 |
| Qwen3-1.7B | AMC23 (avg@8) | **59.94** | 54.22 | 58.43 | 30.27 |
| Qwen3-1.7B | 5-Benchmark Avg | **36.12** | 32.08 | 34.82 | 16.87 |
| DeepSeek-R1-Distill-1.5B | AIME24 (avg@32) | **30.00** | 29.06 | 25.42 | 20.52 |
| DeepSeek-R1-Distill-1.5B | 5-Benchmark Avg | **38.32** | 37.32 | 35.97 | 30.20 |

### Ablation Study
On a 60M LLaMA model (9.6B tokens, C4 corpus), ablation experiments evaluating consistent scaling, momentum schemes, and matrix exponential approximations reveal:

| Config | Validation Loss | Training Dynamics & Note |
|---|---|---|
| Full model (Lie+Lie momentum + RMS scaling + bilateral) | **3.3575** | Fastest convergence; parameter scales strictly balanced |
| Alternate Update | 3.3654 | Loss only +0.23% higher; reduces update FLOPs by ~50% |
| Naive Update (w/o RMS scaling) | Diverges / Poor | Diverges under large learning rates; requires very small lr |
| Bilateral Norm (w/o RMS scaling) | 3.3820 | Fails to resolve cross-matrix variance; cannot handle large lr |
| Transported Ambient + Ambient momentum | 3.3760 | Slightly slower than Lie+Lie; avoids persistent Lie state |
| 1st-order series approximation | 3.4210 | Substantial singular value drift; violates spectrum preservation |
| 2nd-order series approximation | **3.3575** | Matches Cayley transform and higher-order series without matrix inversion |
| Cayley transform | 3.3580 | Comparable loss but requires $O(d^3)$ linear system solve |

Stress-testing under extreme training regimes:
1. **Normalization-free Pretraining**: Removing all RMSNorm/LayerNorm layers causes AdamW and Muon to encounter gradient overflow and NaN immediately; Pion completes the full 9.6B-token training smoothly to convergence.
2. **Ultra-deep Architectures (200-layer DeepNet)**: Scaling depth to 200 layers yields massive loss spikes for AdamW (std 0.0931) and decaying layer Jacobian norms in Muon (std 0.0927); Pion achieves the lowest loss variance (std 0.0892) and maintains a uniform, non-degraded Jacobian norm profile across all 200 layers.
3. **Measured Hardware Efficiency (8×H100 NVLink)**: Full Pion consumes 59,839 MB per GPU (+16.0% vs AdamW) and 0.5679 s/step (only 3.2% slower than Muon's 0.5505 s); omitting second-moment states reduces memory to 45,289 MB (-12.2% vs AdamW, -4.2% vs Muon).

### Key Findings
- **Inherent scale regulation replaces explicit normalization**: Operating on the iso-spectral manifold locks the singular value spectrum, naturally bounding layer signal magnification and preventing activation explosion even without LayerNorm.
- **Lie algebra momentum outperforms ambient formulations**: Because the iso-spectral manifold is curved, accumulating gradients and variance within the inner Lie algebra tangent space prevents directional bias and accelerates convergence.
- **Preserved expressivity under extreme depth**: Vanishing gradients and representational collapse in deep networks are exacerbated by additive magnitude distortion; orthogonal equivalence transformations safeguard layer-wise expressivity throughout deep iterative processing.

## Highlights & Insights
- **Reparameterization-free geometric optimization**: Unlike POET which relies on explicit matrix factorization $\bm{R}\bm{W}_0\bm{P}$ and suffers from loss spikes, Pion uses the identity factor perspective $\bm{W} = \bm{I}\bm{W}\bm{I}$ to translate spectral constraints directly into Lie algebra dynamics on the model weights.
- **Native compatibility with $\mu$P**: While Muon requires post-hoc fixes to satisfy forward spectral bounds, Pion satisfies the forward spectral condition $\|\bm{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ by construction, enabling zero-shot hyperparameter transfer across model widths simply by normalizing Lie algebra updates.
- **Practical and scalable systems engineering**: Second-order Taylor series expansions combined with alternating updates and per-head partitioning debunk the belief that manifold optimization is too slow or memory-intensive for large foundation models.

## Limitations & Future Work
- **Aspect-ratio memory sensitivity**: For highly rectangular parameter matrices (such as vocabulary embedding projections where $d_{\text{out}} \gg d_{\text{in}}$), storing $d_{\text{out}} \times d_{\text{out}}$ Lie algebra buffers increases memory, necessitating hybrid fallbacks to AdamW or block-diagonal factorization.
- **Scaling frontier validation**: Current evaluations span up to 1.3B-3B models on tens of billions of tokens; empirical validation on 70B+ scales and multi-trillion token budgets remains an open engineering frontier.
- **Fixed singular value capacity**: While freezing the singular values provides structural stability, it prevents the model from adaptively altering its effective matrix rank during training, which might theoretically bound parameter efficiency if initialization is suboptimal.

## Related Work & Insights
- **vs AdamW**: AdamW applies coordinate-wise learning rates that cannot perceive matrix spectral geometry, resulting in unconstrained activation growth and attention logit explosion over long training horizons; Pion eliminates spectrum drift entirely.
- **vs Muon / NorMuon**: Muon computes orthogonalized update steps to satisfy update spectral constraints, but its weight matrices still suffer from spectral drift and require explicit retraction; Pion operates natively on the iso-spectral manifold.
- **vs POET**: POET freezes the base weight and optimizes auxiliary orthogonal factors, which complicates training dynamics and causes training instabilities; Pion eliminates auxiliary factors, yielding smooth convergence while retaining the identical geometric inductive bias.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating spectrum preservation as Lie algebra updates on identity rotation factors without reparameterization is theoretically elegant.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across pretraining, normalization-free stress tests, 200-layer depth scaling, RLVR reasoning, and real H100 GPU profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear geometric intuition, well-structured mathematical derivations, and logical ablation justifications.
- Value: ⭐⭐⭐⭐⭐ Offers a principled, non-Euclidean alternative to additive optimizers that advances the frontier of stable foundation model training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Greedy Alignment Principle for Optimizer Selection](https://en.papernotes.org/NeurIPS2026/optimization/greedy_alignment_principle_for_optimizer_selection/)
- [\[NeurIPS 2026\] Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning Dynamics and Edge of Stability](https://en.papernotes.org/NeurIPS2026/optimization/mildly_overparameterized_relu_networks_on_orthogonal_data_incremental_learn/)
- [\[NeurIPS 2026\] Tensorion: A Tensor-Aware Generalization of the Muon Optimizer](https://en.papernotes.org/NeurIPS2026/optimization/tensorion_a_tensor-aware_generalization_of_the_muon_optimizer/)
- [\[NeurIPS 2026\] From Generic to Dedicated: A Novel Optimizer for Online Continual Learning](https://en.papernotes.org/NeurIPS2026/optimization/from_generic_to_dedicated_a_novel_optimizer_for_online_continual_learning/)
- [\[NeurIPS 2026\] Towards Understanding the Power and Limits of the Muon Optimizer: A River-Valley Perspective](https://en.papernotes.org/NeurIPS2026/optimization/towards_understanding_the_power_and_limits_of_the_muon_optimizer_a_river-valley_/)

</div>

<!-- RELATED:END -->
