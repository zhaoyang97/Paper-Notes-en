---
title: >-
  [Paper Note] Equivariance Breaks the Learning Rate
description: >-
  [ICLR 2027][Optimization & Theory][Equivariant Networks] Diagnoses width-dependent effective step-size mismatch across irrep blocks in O(3)-equivariant layers under Adam, and introduces hyperparameter-free spectral and RMS block normalization that consistently improves Adam and narrows the gap to Muon.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Equivariant Networks
  - Block Normalization
  - Spectral Norm
  - Matrix Optimizers
date: 2026-12-19
content_hash: efeefe7385f2975f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/equivariance_breaks_the_learning_rate/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/equivariance_breaks_the_learning_rate/) for clean math rendering, diagrams, and cross-venue search.

# Equivariance Breaks the Learning Rate

**Conference**: ICLR 2027  
**arXiv**: [2609.08381](https://arxiv.org/abs/2609.08381)  
**OpenReview**: [https://openreview.net/forum?id=nWCmIrlhFN](https://openreview.net/forum?id=nWCmIrlhFN)  
**Area**: Optimization  
**Keywords**: equivariant neural networks, block normalization, spectral norm, step-size mismatch, matrix optimizers  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/equivariance_breaks_the_learning_rate/](https://en.papernotes.org/ICLR2027/optimization/equivariance_breaks_the_learning_rate/)  

## TL;DR
This paper identifies a width-growing effective step-size mismatch across irreducible representation (irrep) blocks inside $O(3)$-equivariant layers under Adam, and proposes hyperparameter-free spectral and RMS block normalization that substantially improves Adam on molecular force fields, QM9, and particle dynamics without relaxing exact equivariance.

## Background & Motivation
Equivariant neural networks embed known geometric symmetries—such as the 3D rotation and reflection group $O(3)$—directly into their layers, providing a strong inductive bias for molecular property prediction, learned interatomic potentials, and physical simulations. Yet hard equivariance constraints frequently induce difficult loss landscapes and slow optimization, sometimes causing strictly equivariant models to lag behind less constrained architectures at scale. Most prior work treats this bottleneck as an intrinsic flaw of exact symmetry and responds by relaxing the architecture via soft priors, approximate equivariance, or progressive constraint relaxation, while leaving the optimizer untouched.

Recent empirical studies have shown that matrix-structured optimizers such as Muon can outperform the standard Adam baseline on equivariant and geometric models, though the mechanism behind these gains remained unclear. Dissecting the parameter-sharing structure of $O(3)$-equivariant linear layers reveals two distinct optimization effects. First, each degree-$l$ channel-mixing matrix $W_l$ is shared across $2l+1$ irrep components, causing backpropagation to sum component gradients and scale SGD updates by up to $2l+1$. Second, even though Adam's entrywise second-moment normalization largely cancels this scalar gradient magnification, Adam ignores irrep-block boundaries and never controls the matrix norm of each block. A single learning rate therefore induces markedly different effective step sizes across irrep blocks within the same layer, and in controlled experiments this mismatch grows with model width.

Rather than weakening symmetry constraints, this paper tackles the issue at the optimizer level by asking whether letting the learning rate directly govern each block's effective step size improves training. **Core idea: keep the base optimizer's moment updates and update directions intact, split each equivariant layer's flattened parameter update back into its constituent irrep-block matrices, and normalize each nonzero block by a single scalar (its spectral norm, a fast Schatten-16 upper bound, or its RMS norm) so that the learning rate directly sets every block's effective step size.**

## Method

### Overall Architecture
Block Normalization operates as a drop-in post-processing wrapper around a base optimizer (Adam or SGD) without altering forward equivariance or moment-estimation rules. At every optimization step, the base optimizer computes its standard parameter update, which is then partitioned along the equivariant layer's irrep-block boundaries into separate matrices $U_l^{(t)}$; each nonzero block is rescaled by its own matrix norm (exact/approximate spectral norm or RMS norm) and multiplied by the global learning rate $\eta_t$ before being written back to the weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Equivariant Layer Gradients & Optimizer State"] --> B["Base Optimizer Update<br/>Adam Entrywise Moments / SGD"]
    B --> C["Split Update into Irrep Blocks<br/>Partition by Degree & Parity"]
    C --> D["Block Update Normalization<br/>Spectral / Schatten-16 / RMS"]
    D --> E["Rescale by Global LR & Write Back<br/>Align Effective Step Size per Block"]
```

### Key Designs

**1. Split Update into Irrep Blocks: Separating gradient accumulation from matrix-level step-size mismatch**

In $O(3)$-equivariant networks (such as e3nn), features are organized into irreducible representations indexed by degree $l$ and parity, each having $2l+1$ components that transform jointly. By Schur's lemma, an equivariant linear layer only mixes channels of identical degree and parity using one channel-mixing matrix $W_l \in \mathbb{R}^{m_l^{\mathrm{out}} \times m_l^{\mathrm{in}}}$ per irrep type, shared across all $2l+1$ components so that the expanded operator is block-diagonal $\bigoplus_l (W_l \otimes I_{2l+1})$. Implementations typically pack these blocks into a single flat parameter vector, hiding block boundaries from standard optimizers.

Because $W_l$ acts on all $2l+1$ components, backpropagation sums their rank-1 outer-product gradients. When component contributions have comparable scale, SGD updates grow by a factor of $2l+1$; in Adam, the first moment scales by $2l+1$ and the second moment by $(2l+1)^2$, so the factor approximately cancels when $\varepsilon$ is negligible. However, for any matrix norm $\lVert\cdot\rVert_\star$, the block step size is $\lVert \Delta W_l^{(t)} \rVert_\star = \eta_t \lVert U_l^{(t)} \rVert_\star$. Because Adam normalizes entries independently without controlling matrix norms, different irrep blocks receive disparate effective step sizes under the same $\eta_t$: lowering $\eta_t$ to stabilize the largest block slows the others, whereas raising $\eta_t$ destabilizes the largest block. Recovering each block matrix $U_l^{(t)}$ from layer `instructions` and `path_shape` metadata makes per-block step-size control possible.

**2. Block Update Normalization: Spectral norm, Schatten-16 approximation, and RMS variant**

Given each nonzero proposed block update $U_l^{(t)}$, the method rescales the block by a single scalar so its norm equals the current learning rate $\eta_t$, leaving both the update direction and singular value ratios unchanged:

$$
\Delta W_l^{(t)} = -\eta_t \frac{U_l^{(t)}}{\lVert U_l^{(t)} \rVert_\star}, \qquad \star \in \{2, \mathrm{RMS}\}
$$

The first choice is **spectral normalization** ($\lVert U \rVert_2 = \sigma_{\max}(U)$), which sets every nonzero block update's largest singular value to $\eta_t$ and directly bounds the resulting feature perturbation ($\lVert \Delta W_l X_l \rVert_{\mathrm{F}} \le \lVert \Delta W_l \rVert_2 \lVert X_l \rVert_{\mathrm{F}}$). While exact float64 SVD is feasible for small blocks (e.g., NequIP), it costs 470.2 ms per step on GotenNet's wider matrices. For larger blocks, the authors form the smaller Gram matrix $B = U^\top U$ (or $U U^\top$) and square it twice to compute the Schatten-16 norm as an upper-bound proxy:

$$
\widehat{\sigma}(U) = \lVert B^4 \rVert_{\mathrm{F}}^{1/8} = \left(\sum_i \sigma_i(U)^{16}\right)^{1/16}
$$

For a rank-$r$ matrix, $\lVert U \rVert_2 \le \widehat{\sigma}(U) \le r^{1/16}\lVert U \rVert_2$, cutting GotenNet's step time from 470.2 ms to 12.8 ms—comparable to Muon's five Newton-Schulz iterations (11.8 ms).

The second choice is **RMS normalization** ($\lVert U \rVert_{\mathrm{RMS}} = \lVert U \rVert_{\mathrm{F}} / \sqrt{mn}$), which sets the root-mean-square entry scale of an $m \times n$ block to $\eta_t$ without singular value computation, taking only 3.3 ms per step on GotenNet. Crucially, unlike Muon—which applies a polar transform to equalize all singular values to $\eta_t$ and thereby rotates the update direction—both block normalizations are pure scalar rescalings that preserve Adam's update direction and singular value ratios. Even though RMS normalization does not strictly equalize spectral norms across blocks, it substantially compresses inter-block magnitude disparities at minimal overhead.

### Loss & Training
Block normalization introduces no extra hyperparameters or auxiliary losses. All runs use cosine learning rate decay to zero, no warmup, and no weight decay, with learning rates, moment coefficients, and checkpoints selected by validation error. MSE is used for the synthetic regression task, 12-target joint QM9 prediction, and charged particle dynamics; rMD17 and MD22 interatomic potentials use $\mathrm{MSE}(E) + 10\,\mathrm{MSE}(F)$, with forces obtained as negative energy gradients with respect to atomic coordinates.

## Key Experimental Results

### Main Results
In the controlled $SO(3)$-invariant synthetic regression task, the authors track the ratio between the largest and smallest hidden-layer update spectral norms at Adam's first step, $R = \max_b \lVert \Delta W_b^{(t)} \rVert_2 / \min_b \lVert \Delta W_b^{(t)} \rVert_2$. As width increases from 16 to 256, $R$ grows steadily in the equivariant model while staying nearly flat in a hidden-dimension-matched dense MLP. Table 1 shows that spectral normalization yields growing gains with width, surpassing Muon from width 128 onward; combined with tuned moment coefficients, it cuts width-256 test loss to 0.121 versus 0.230 for Adam and 0.224 for Muon.

| Width ($m$) | Adam | + Spectral | + Transferred Mom. | + Both | Muon |
|-------------|------|------------|--------------------|--------|------|
| 16 | $0.675 \pm 0.021$ | $\underline{0.654 \pm 0.031}$ | $0.705 \pm 0.028$ | $0.674 \pm 0.017$ | $\mathbf{0.634 \pm 0.022}$ |
| 32 | $0.557 \pm 0.022$ | $0.564 \pm 0.031$ | $0.554 \pm 0.019$ | $\underline{0.537 \pm 0.022}$ | $\mathbf{0.513 \pm 0.017}$ |
| 64 | $0.449 \pm 0.014$ | $0.419 \pm 0.019$ | $0.479 \pm 0.031$ | $\mathbf{0.376 \pm 0.017}$ | $\underline{0.394 \pm 0.022}$ |
| 128 | $0.330 \pm 0.017$ | $\underline{0.279 \pm 0.014}$ | $0.399 \pm 0.021$ | $\mathbf{0.225 \pm 0.006}$ | $0.300 \pm 0.018$ |
| 192 | $0.265 \pm 0.019$ | $\underline{0.220 \pm 0.017}$ | $0.257 \pm 0.015$ | $\mathbf{0.156 \pm 0.008}$ | $0.249 \pm 0.009$ |
| 256 | $0.230 \pm 0.008$ | $\underline{0.178 \pm 0.014}$ | $0.220 \pm 0.008$ | $\mathbf{0.121 \pm 0.004}$ | $0.224 \pm 0.010$ |

On molecular force prediction (rMD17 and MD22; test force MAE in kcal/mol/Å over 3 seeds, lower is better), block normalization consistently improves Adam on both NequIP and GotenNet, though the preferred norm reverses across architectures: RMS dominates Spectral on NequIP and beats Muon on MD22, whereas Spectral generally outperforms RMS on GotenNet while Muon stays ahead overall. Representative benchmarks are summarized below:

| Model / Dataset | Metric | Adam | Spectral | RMS | Muon |
|-----------------|--------|------|----------|-----|------|
| NequIP / rMD17 ethanol | Force MAE ($\downarrow$) | $0.366 \pm 0.006$ | $0.375 \pm 0.002$ | $\underline{0.319 \pm 0.009}$ | $\mathbf{0.262 \pm 0.001}$ |
| NequIP / rMD17 benzene | Force MAE ($\downarrow$) | $0.159 \pm 0.006$ | $0.135 \pm 0.004$ | $\underline{0.118 \pm 0.002}$ | $\mathbf{0.094 \pm 0.003}$ |
| NequIP / rMD17 aspirin | Force MAE ($\downarrow$) | $0.817 \pm 0.034$ | $0.824 \pm 0.002$ | $\underline{0.735 \pm 0.005}$ | $\mathbf{0.679 \pm 0.005}$ |
| NequIP / MD22 Ac-Ala3-NHMe | Force MAE ($\downarrow$) | $1.008 \pm 0.090$ | $0.962 \pm 0.005$ | $\mathbf{0.867 \pm 0.019}$ | $\underline{0.878 \pm 0.003}$ |
| NequIP / MD22 stachyose | Force MAE ($\downarrow$) | $1.782 \pm 0.055$ | $1.478 \pm 0.009$ | $\mathbf{1.386 \pm 0.016}$ | $\underline{1.419 \pm 0.020}$ |
| GotenNet / rMD17 ethanol | Force MAE ($\downarrow$) | $0.194 \pm 0.001$ | $\underline{0.152 \pm 0.005}$ | $0.165 \pm 0.004$ | $\mathbf{0.092 \pm 0.001}$ |
| GotenNet / rMD17 aspirin | Force MAE ($\downarrow$) | $0.432 \pm 0.025$ | $\underline{0.365 \pm 0.012}$ | $0.376 \pm 0.002$ | $\mathbf{0.280 \pm 0.004}$ |
| GotenNet / MD22 Ac-Ala3-NHMe | Force MAE ($\downarrow$) | $0.753 \pm 0.018$ | $0.598 \pm 0.020$ | $\underline{0.596 \pm 0.012}$ | $\mathbf{0.398 \pm 0.005}$ |
| GotenNet / MD22 stachyose | Force MAE ($\downarrow$) | $1.589 \pm 0.033$ | $\underline{1.245 \pm 0.012}$ | $1.266 \pm 0.025$ | $\mathbf{0.960 \pm 0.013}$ |
| GotenNet / QM9 (12-target avg) | Norm. MAE $\times 100$ ($\downarrow$) | $1.704 \pm 0.044$ | $\underline{1.633 \pm 0.021}$ | $\mathbf{1.619 \pm 0.023}$ | - |

### Ablation Study
The authors evaluate base-optimizer substitution (SGD vs. Adam) on NequIP (rMD17 aspirin), profile per-step runtime on an RTX 5090 (batch size 32, float32), and run parameter-freezing and $(\beta_1, \beta_2)$ sensitivity ablations on GotenNet (rMD17 aspirin):

| Config | rMD17 aspirin Force MAE ($\downarrow$) | NequIP Step Time (ms) | GotenNet Step Time (ms) | Note |
|--------|----------------------------------------|-----------------------|-------------------------|------|
| Adam (unnormalized) | $0.817 \pm 0.034$ | 0.2 | 0.6 | baseline; inter-block spectral ratio stays high throughout training |
| Adam + Spectral | $0.824 \pm 0.002$ | 31.4 (SVD) / 2.9 (squaring) | 470.2 (SVD) / 12.8 (squaring) | exact SVD is costly; Schatten-16 matches Muon's runtime |
| Adam + RMS | $0.735 \pm 0.005$ | 0.9 | 3.3 | cheapest variant; clearly beats Adam and Spectral on NequIP |
| SGD (unnormalized) | $1.534 \pm 0.019$ | - | - | severely degraded by $2l+1$ gradient accumulation scaling |
| SGD + Spectral | $0.800 \pm 0.008$ | - | - | nearly halves error, matching or slightly beating plain Adam |
| SGD + RMS | $0.761 \pm 0.008$ | - | - | halves error, approaching Adam + RMS |
| Muon | $0.679 \pm 0.005$ | 2.3 | 11.8 | 5-step Newton-Schulz closely matches exact SVD polar update (0.684) |

### Key Findings
- **Gradient accumulation and matrix step-size mismatch are distinct**: Adding block normalization to SGD cuts rMD17 aspirin force MAE from 1.534 to 0.800 (Spectral) and 0.761 (RMS), closing the gap to Adam by removing $2l+1$ sharing-induced gradient scaling; Adam already cancels that factor implicitly, yet still loses to block normalization and Muon due to matrix-level step-size mismatch.
- **Broader stable hyperparameter region**: Across $(\beta_1, \beta_2)$ and learning-rate sweeps on GotenNet (rMD17 aspirin), both normalizations beat Adam at every tested moment pair and remain trainable at several moment settings where Adam diverges across all learning rates.
- **Parameter-freezing ablations localize Muon's remaining edge**: Freezing GotenNet's ordinary scalar matrices (attention projections and readout) leaves optimizer rankings largely unchanged, whereas freezing everything except irrep blocks and readout brings RMS block normalization to roughly match Muon's mean error—suggesting Muon's remaining advantage in the full model arises from joint optimization dynamics between irrep blocks and auxiliary components such as gating/scaling networks.
- **Cross-task generalization and convergence trade-offs**: On QM9, block normalization achieves the lowest error on all 12 targets (RMS leads on most, though on $\langle R^2 \rangle$ Spectral lowers error to 0.462 while RMS worsens it to 0.563). On 5-body charged particle dynamics, RMS converges faster early on, whereas Spectral reaches the best final validation and test MSE.

## Highlights & Insights
- **Reframing "hard-to-train equivariance" as an architecture-optimizer mismatch**: Instead of weakening exact symmetry to ease optimization, simply respecting irrep-block boundaries inside the optimizer yields substantial gains while preserving strict $O(3)$ equivariance. This makes a strong case for co-designing optimizers alongside geometric architectures.
- **Clean ablation of Muon's mechanism**: Muon simultaneously standardizes update scale and orthogonalizes the update by equalizing all singular values. Scalar spectral block normalization isolates the first effect while preserving singular value ratios, demonstrating that per-block step-size control accounts for a major fraction of Muon's advantage over Adam.
- **Practical, bounded SVD-free spectral estimation**: Computing $\lVert B^4 \rVert_{\mathrm{F}}^{1/8}$ via two Gram-matrix squarings provides a tight $r^{1/16}$ upper bound while slashing wide-matrix overhead from 470.2 ms to 12.8 ms per step. This lightweight estimator transfers naturally to other block-structured parameterizations such as grouped convolutions, MoE experts, or LoRA adapters.

## Limitations & Future Work
- **Scope limited to $O(3)$ and uniform target step sizes**: Experiments cover only $O(3)/SO(3)$-equivariant architectures and enforce the same target norm $\eta_t$ across all irrep degrees. Because scalar and higher-order tensor channels may exhibit different sensitivities, degree- or width-dependent target step sizes remain an open direction.
- **Architecture-dependent norm preference and Muon's residual gap**: RMS consistently beats Spectral on NequIP while Spectral generally beats RMS on GotenNet, and no theoretical criterion is yet given to predict which norm fits a new architecture. Likewise, the exact mechanism behind Muon's remaining advantage in full GotenNet training is left for future investigation.
- **Integration with polar updates and broader symmetry groups**: Combining block normalization with polar-transform optimizers such as PolarAdamW, and extending the analysis to other symmetry groups (e.g., permutation or space groups) and general weight-sharing schemes, is a natural next step.

## Related Work & Insights
- **vs Relaxed/Approximate Equivariance (Wang et al., 2022; Pertigkiozoglou et al., 2024; Manolache et al., 2025)**: Those methods alter the architecture or objective to relax symmetry constraints and smooth optimization, sacrificing exact invariance/equivariance; this work preserves exact $O(3)$ equivariance and fixes the optimizer's step-size disparity instead.
- **vs Muon & PolarAdamW (Jordan et al., 2024; Harari et al., 2026; Zhang, 2026)**: Muon applies a polar transform that flattens singular values and rotates update directions; block normalization isolates scalar step-size alignment with zero added hyperparameters, explaining part of Muon's gains while offering a simple drop-in upgrade for Adam pipelines.
- **vs LARS / LAMB / Modular Norm (You et al., 2017, 2020; Yang et al., 2024; Large et al., 2024)**: Prior update-norm control methods operate at the layer or whole-network level without accounting for equivariant layers packing multiple irrep blocks into one tensor; this paper refines norm control to the individual irrep-block granularity.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp diagnosis separating gradient-accumulation scaling from matrix-level irrep step-size mismatch, paired with a clean hyperparameter-free fix.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans controlled width scaling, two interatomic potential backbones (NequIP and GotenNet), rMD17/MD22/QM9, particle dynamics, SGD comparisons, hyperparameter grids, and freezing ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, restrained and lucid math, and experiments tightly organized around four well-defined research questions.
- Value: ⭐⭐⭐⭐☆ Immediately practical for training equivariant scientific models and conceptually valuable for challenging the assumption that exact equivariance itself causes poor optimization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Convex Dominance in Deep Learning I: A Scaling Law of Loss and Learning Rate](../../ICLR2026/optimization/convex_dominance_in_deep_learning_i_a_scaling_law_of_loss_and_learning_rate.md)
- [\[ICLR 2027\] Efficient Long-Horizon Learning for Learned Optimization](efficient_long-horizon_learning_for_learned_optimization.md)
- [\[NeurIPS 2025\] From Information to Generative Exponent: Learning Rate Induces Phase Transitions in SGD](../../NeurIPS2025/optimization/from_information_to_generative_exponent_learning_rate_induces_phase_transitions_.md)
- [\[ICLR 2026\] Seesaw: Accelerating Training by Balancing Learning Rate and Batch Size Scheduling](../../ICLR2026/optimization/seesaw_accelerating_training_by_balancing_batch_size_and_learning_rate_schedulin.md)
- [\[ICLR 2027\] Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy](bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc.md)

</div>

<!-- RELATED:END -->
