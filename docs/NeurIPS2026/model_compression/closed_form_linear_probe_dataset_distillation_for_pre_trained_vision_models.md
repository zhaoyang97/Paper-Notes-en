---
title: >-
  [Paper Note] Closed-Form Linear-Probe Dataset Distillation for Pre-Trained Vision Models
description: >-
  [NeurIPS 2026][Model Compression][Dataset Distillation] Focusing on the frozen-backbone linear-probing transfer paradigm, this paper presents Closed-Form Linear-Probe Dataset Distillation (CLP-DD), which computes the exact linear probe induced by synthetic data via a sample-space kernel ridge solver and optimizes synthetic pixels with a discriminative class-anchor cross-entropy loss, matching or surpassing trajectory-matching methods while accelerating distillation by ~14x an…
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "Dataset Distillation"
  - "Linear Probing"
  - "Closed-Form Solver"
  - "Class-Anchor Cross-Entropy"
  - "Pre-Trained Vision Models"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/closed_form_linear_probe_dataset_distillation_for_pre_trained_vision_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/closed_form_linear_probe_dataset_distillation_for_pre_trained_vision_models/) for clean math rendering, diagrams, and cross-venue search.

# Closed-Form Linear-Probe Dataset Distillation for Pre-Trained Vision Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07194](https://arxiv.org/abs/2605.07194)  
**Area**: Model Compression  
**Keywords**: Dataset Distillation, Linear Probing, Closed-Form Solver, Class-Anchor Cross-Entropy, Pre-Trained Vision Models  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/closed_form_linear_probe_dataset_distillation_for_pre_trained_vision_models/](https://en.papernotes.org/NeurIPS2026/model_compression/closed_form_linear_probe_dataset_distillation_for_pre_trained_vision_models/)  

## TL;DR
Focusing on the frozen-backbone linear-probing transfer paradigm, this paper presents Closed-Form Linear-Probe Dataset Distillation (CLP-DD), which computes the exact linear probe induced by synthetic data via a sample-space kernel ridge solver and optimizes synthetic pixels with a discriminative class-anchor cross-entropy loss, matching or surpassing trajectory-matching methods while accelerating distillation by ~14x and reducing GPU memory to less than one-eighth.

## Background & Motivation
With large-scale pre-trained vision models (e.g., CLIP, DINOv2, MoCo-v3, and EVA-02) dominating visual transfer learning, freezing pre-trained backbones and training lightweight linear classification heads has become the predominant adaptation paradigm. However, as foundation models rapidly scale up, conventional dataset distillation (DD) methods designed for training neural networks from scratch incur prohibitive computational overhead due to repeated inner-loop optimization and unrolled backpropagation through deep architectures. Distilling extensive training datasets into extremely compact synthetic sets (e.g., 1 image per class, IPC=1) directly in the frozen-feature linear-probing regime has therefore emerged as an essential pathway for scalable dataset distillation.

Existing distillation techniques applicable to this frozen-backbone setting exhibit severe structural redundancies. Trajectory-matching approaches, such as Linear Gradient Matching (LGM), differentiate through unrolled sequences of iterative linear-probe updates and heavily rely on Differentiable Siamese Augmentation (DSA) to stabilize meta-gradients, resulting in extensive training time and massive memory consumption. Conversely, kernel-based closed-form distillation methods (e.g., KIP, FRePo) eliminate unrolled trajectories but are inherently tailored for from-scratch training, depending on neural tangent kernel (NTK) linearizations to approximate infinite-width optimization dynamics. In reality, once the pre-trained feature extractor is frozen, the inner linear adaptation reduces to a strictly convex ridge-regularized quadratic problem whose closed-form solution is analytically determined by the fixed features and their empirical covariance, requiring neither unrolled iterations nor NTK assumptions.

The key insight of this paper is to exploit the algebraic tractability of frozen-feature linear probing: in low-IPC regimes where synthetic samples $N$ are far fewer than feature dimensions $d$, solving the primal high-dimensional feature covariance can be converted into an equivalent low-dimensional sample Gram matrix inversion via the push-through identity. However, pairing this closed-form inner solver with a conventional mean-squared-error (MSE) outer objective leaves a substantial accuracy gap compared to trajectory-matching approaches, because MSE uniformly penalizes squared deviations against one-hot targets and fails to reflect relative class separability. **Core idea: formulate frozen-feature linear probing as an exact sample-space kernel ridge closed-form solver, and treat its columns as differentiable class anchors evaluated with a temperature-scaled softmax cross-entropy outer loss, achieving unrolled-free, DSA-free, discriminative dataset distillation.**

## Method

### Overall Architecture
CLP-DD decouples dataset distillation into a bilevel optimization framework consisting of an analytical closed-form inner solver and a discriminative outer objective. In the inner adaptation step, a ridge-regularized linear-probe objective is defined over synthetic frozen features and solved globally in closed form via sample-space kernel ridge regression, eliminating classifier initialization, learning rate tuning, and inner iteration horizons. In the outer optimization step, columns of the resulting closed-form classifier matrix act as dynamic class anchors in feature space, against which real frozen feature batches are scored via a temperature-scaled softmax cross-entropy loss. Automatic differentiation then backpropagates through the closed-form solver and the frozen feature extractor to update the synthetic image pixels directly.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Synthetic Set S_syn and Real Batch S_real"] --> B["Frozen Backbone Feature Extraction<br/>X_syn = ϕ(S_syn), X_real = ϕ(S_real)"]
    B --> C["Sample-Space Kernel Ridge Regression Solver<br/>Compute K_syn and Solve W* = X_syn^T (K_syn + λ I_N)^(-1) Y_syn"]
    C --> D["Outer Class-Anchor Discriminative Objective<br/>Evaluate Temperature-Scaled Cross-Entropy L_meta on Real Features"]
    D --> E["Closed-Form Gradient Flow Through Solver<br/>Analytic Inverse Differentiation d(A^(-1)) with Frozen Backbone Jacobian"]
    E --> F["Output: Optimized Distilled Images S_syn"]
```

### Key Designs

**1. Sample-Space Kernel Ridge Regression Solver: Bypassing High-Dimensional Inversion and Trajectory Unrolling**
In standard linear probing over frozen features, ridge regression yields the primal closed-form solution $W^* = (X_{\mathrm{syn}}^\top X_{\mathrm{syn}} + \lambda I_d)^{-1} X_{\mathrm{syn}}^\top Y_{\mathrm{syn}}$, which requires inverting a $d \times d$ feature covariance matrix (e.g., $d=768$ for ViT-B). In the low-IPC regime, the total number of synthetic images $N = C \times \mathrm{IPC}$ is substantially smaller than feature dimension $d$ (e.g., $N=100 \ll 768$ on ImageNet-100 at IPC=1). To avoid inner multi-step gradient descent unrolling, CLP-DD invokes the push-through matrix identity to cast the inner solve into its equivalent sample-space kernel form:
$$W^* = X_{\mathrm{syn}}^\top (X_{\mathrm{syn}} X_{\mathrm{syn}}^\top + \lambda I_N)^{-1} Y_{\mathrm{syn}} = X_{\mathrm{syn}}^\top (K_{\mathrm{syn}} + \lambda I_N)^{-1} Y_{\mathrm{syn}}$$
where $K_{\mathrm{syn}} = X_{\mathrm{syn}} X_{\mathrm{syn}}^\top \in \mathbb{R}^{N \times N}$ is the empirical Gram matrix of synthetic features. This reformulates the computational bottleneck from feature dimension $d$ to sample size $N$, guaranteeing an exact analytical minimum that matches the asymptotic steady state of unrolled gradient descent while removing truncation errors and inner-loop state storage.

**2. Outer Class-Anchor Discriminative Objective: Bridging the Semantic Gap Between MSE and Downstream Probing**
Pairing the closed-form inner solver with an ordinary mean squared error (MSE) outer objective, analogous to KIP in from-scratch distillation, leads to suboptimal performance. MSE enforces rigid fitting to 0 and 1 targets, penalizing correctly classified features with differing norms and ignoring relative margin separation across classes. To address this limitation, CLP-DD interprets the column vectors $w_j^*$ of the induced classifier $W^*$ as learned class anchors in the frozen representation space. On a sampled class-balanced batch of real features $X_{\mathrm{real}}$, an outer cross-entropy loss scaled by temperature $\tau$ is evaluated:
$$\mathcal{L}_{\mathrm{meta}} = -\frac{1}{M} \sum_{i=1}^M \log \frac{\exp(x_{\mathrm{real},i}^\top w_{y_i}^* / \tau)}{\sum_{j=1}^C \exp(x_{\mathrm{real},i}^\top w_j^* / \tau)}$$
This objective aligns real sample representations with their ground-truth synthetic class anchors while actively repelling competing class anchors, directly optimizing the softmax decision rule of downstream linear probing and driving synthetic features toward inter-class decision boundaries.

**3. Closed-Form Gradient Flow Through Solver: Stateless Algebraic Backpropagation**
Because the inner adaptation $W^*$ is expressed via explicit matrix inversion rather than recurrent optimization steps, meta-gradients can be propagated without saving multi-step forward activations. Let regularized Gram matrix $A = K_{\mathrm{syn}} + \lambda I_N$, whose differential follows $\mathrm{d}(A^{-1}) = -A^{-1} (\mathrm{d}A) A^{-1}$. Combining this with the upstream gradient from the cross-entropy loss $G = \frac{\partial \mathcal{L}_{\mathrm{meta}}}{\partial W^*} = \frac{1}{M\tau} X_{\mathrm{real}}^\top (\Pi - T)$, the gradient with respect to synthetic features $X_{\mathrm{syn}}$ is computed analytically:
$$\nabla_{X_{\mathrm{syn}}} \mathcal{L}_{\mathrm{meta}} = P G^\top - S X_{\mathrm{syn}} G P^\top X_{\mathrm{syn}} - P G^\top X_{\mathrm{syn}}^\top S X_{\mathrm{syn}}$$
where $S = A^{-1}$ and $P = A^{-1} Y_{\mathrm{syn}}$. The feature gradient is then passed through the input Jacobian $J_\phi(\mathcal{S}_{\mathrm{syn}})$ of the frozen encoder to update synthetic image pixels. The entire backward pass is executed as a single-step differentiable algebraic solve, achieving optimal time and memory efficiency.

### Loss & Training
During distillation, pre-trained backbone parameters remain strictly frozen. Synthetic images are randomly initialized at $224 \times 224$ resolution and optimized for 4,000 iterations. In each iteration, a class-balanced batch of real images is sampled with $B=4$ samples per class. Synthetic images are trained using Adam with an initial learning rate of 0.05 modulated by a cosine annealing schedule. Default hyperparameters are set to ridge penalty $\lambda = 0.1$ and temperature $\tau = 0.07$. The pipeline utilizes standard augmentations (random cropping and Gaussian noise) without Differentiable Siamese Augmentation (DSA). Distilled images are evaluated by training a fresh linear probe from scratch on top of frozen features for 500 epochs (learning rate 0.01) and reporting validation top-1 accuracy.

## Key Experimental Results

### Main Results
Quantitative performance comparison on ImageNet-100 and ImageNet-1K at IPC=1 across four representative pre-trained vision backbones (CLIP, DINOv2, MoCo-v3, and EVA-02, all ViT-B variants; mean $\pm$ standard deviation over three runs):

| Dataset | Method | DINOv2 | MoCo-v3 | CLIP | EVA-02 | Average Acc (%) |
|---|---|---|---|---|---|---|
| ImageNet-100 | Random | 74.8±2.6 | 61.3±2.6 | 57.6±1.5 | 64.4±2.5 | 64.5±2.5 |
| ImageNet-100 | Centroid | 86.9±0.3 | 77.7±0.1 | 77.1±0.1 | 80.9±0.2 | 80.6±0.2 |
| ImageNet-100 | Neighbor | 86.0±0.2 | 77.1±0.2 | 67.8±0.2 | 78.8±0.1 | 77.4±0.2 |
| ImageNet-100 | LGM (w/o DSA) | 82.6±0.2 | 59.5±0.5 | 58.4±0.3 | 73.9±0.2 | 68.6±0.4 |
| ImageNet-100 | **CLP-DD (Ours)** | **89.2±0.1** | **83.9±0.1** | **79.2±0.1** | **87.6±0.0** | **85.0±0.1** |
| ImageNet-100 | LGM w/ DSA | 91.4±0.1 | 83.3±0.1 | 84.6±0.1 | 88.6±0.1 | 87.0±0.1 |
| ImageNet-100 | Full dataset | 95.1±0.1 | 89.3±0.2 | 92.4±0.0 | 94.0±0.1 | 92.7±0.1 |
| ImageNet-1K | Random | 50.3±0.5 | 38.7±0.5 | 31.7±0.4 | 37.7±0.6 | 39.6±0.5 |
| ImageNet-1K | Centroid | 69.5±0.0 | 57.4±0.1 | 53.8±0.1 | 58.0±0.0 | 59.6±0.1 |
| ImageNet-1K | Neighbor | 67.7±0.1 | 56.3±0.1 | 38.7±0.1 | 50.0±0.1 | 53.2±0.1 |
| ImageNet-1K | LGM w/ DSA | 75.0±0.1 | 63.2±0.0 | 62.9±0.0 | 70.3±0.1 | 67.8±0.1 |
| ImageNet-1K | **CLP-DD (Ours)** | **75.6±0.1** | **63.4±0.1** | 62.4±0.1 | **71.2±0.1** | **68.3±0.1** |
| ImageNet-1K | Full dataset | 83.0±0.1 | 76.5±0.0 | 78.7±0.0 | 81.7±0.0 | 80.0±0.1 |

### Ablation Study & Efficiency Analysis

**1. Outer Objective Ablation (ImageNet-100, IPC=1)**
Evaluating class-anchor cross-entropy (CA) against standard mean squared error (MSE):

| Config / Method | DINOv2 | MoCo-v3 | CLIP | EVA-02 | Average Acc (%) | Note |
|---|---|---|---|---|---|---|
| LGM (DSA-free baseline) | 82.6±0.2 | 59.5±0.5 | 58.4±0.3 | 73.9±0.2 | 68.6±0.4 | Gradient matching baseline |
| CLP-DD w/o CA (MSE loss) | 88.3±0.0 | 82.1±0.1 | 74.1±0.1 | 84.1±0.1 | 82.1±0.1 | Closed-form solver + MSE |
| **CLP-DD full model (CA loss)** | **89.2±0.1** | **83.9±0.1** | **79.2±0.1** | **87.6±0.0** | **85.0±0.1** | Closed-form solver + Class-Anchor CE |

**2. Efficiency and Memory Comparison (ImageNet-100, DINOv2, Single RTX 5090)**

| Method | Step Time | Peak GPU Memory | Final Validation Acc (%) |
|---|---|---|---|
| LGM w/ DSA | 57.49 s | 19,320 MB | 91.4±0.1 |
| LGM (w/o DSA) | 4.25 s | 2,334 MB | 82.6±0.2 |
| **CLP-DD (Ours)** | **4.07 s** | **2,361 MB** | **89.2±0.1** |

### Key Findings
- **Closed-form inner solve decisively outperforms DSA-free trajectory matching**: In the absence of heavy DSA data augmentation, CLP-DD achieves 85.0% average accuracy on ImageNet-100, beating DSA-free LGM (68.6%) by +16.4 percentage points. On full ImageNet-1K, CLP-DD even overtakes DSA-equipped LGM on three out of four backbones (DINOv2: 75.6% vs 75.0%, MoCo-v3: 63.4% vs 63.2%, EVA-02: 71.2% vs 70.3%), setting a strong benchmark for unrolled-free distillation.
- **Class-anchor cross-entropy is the decisive performance driver**: Replacing the standard MSE outer loss with the proposed class-anchor cross-entropy yields an average gain of +2.9% across backbones, with the sharpest increase observed on CLIP (+5.1%, from 74.1% to 79.2%).
- **Superior compute and memory efficiency**: As shown in the efficiency table, CLP-DD requires only 4.07s per step and 2,361 MB of peak memory, running approximately 14x faster and using less than one-eighth of the memory needed by LGM w/ DSA (57.49s, 19,320 MB).
- **Margin-oriented geometric partitioning**: 2D PCA projections on ImageNet-Fruits indicate that distilled embeddings from CLP-DD lie predominantly along cluster margins rather than collapsing to class centroids, demonstrating that effective synthetic anchors trace inter-class decision boundaries instead of intra-class density centers.

## Highlights & Insights
- **Leveraging structural convexity to replace iterative loops**: Recognizing that frozen-backbone linear probing is strongly convex, the paper substitutes inner-loop optimization trajectories with a sample-space kernel ridge solve, eliminating inner trajectory tracking at its mathematical roots.
- **Unifying closed-form regression with discriminative anchors**: Treating closed-form classifier weights as geometric anchors in feature space bridges the historic gap between kernel-based regression and softmax decision boundaries, overcoming the accuracy bottleneck that previously held back kernel DD methods.
- **Practical scalability to 1,000-class regimes**: By maintaining a minimal memory footprint and high optimization speed, CLP-DD scales seamlessly to ImageNet-1K at IPC=1 without complex engineering heuristics, providing a generalizable algebraic framework for foundation model dataset distillation.

## Limitations & Future Work
- **Backbone-specific synthetic representations**: Distilled images are deeply conditioned on the geometric properties of the selected frozen encoder, resulting in limited transferability across disparate model architectures.
- **Scaling to large IPC regimes**: The sample-space kernel reformulation relies on $N \ll d$. For high IPC settings where $N$ exceeds feature dimension $d$, the $O(N^3)$ complexity of kernel inversion becomes a bottleneck, requiring switching back to primal formulations or adopting block-wise approximations.
- **Future directions**: Investigating cross-backbone invariant feature distillation and extending closed-form solvers to parameter-efficient fine-tuning (PEFT/LoRA) transfer regimes.

## Related Work & Insights
- **vs LGM (Linear Gradient Matching)**: Both target dataset distillation for pre-trained self-supervised vision models. However, LGM matches gradients along unrolled iterative linear-probe updates and relies on costly DSA. In contrast, CLP-DD uses an analytical sample-space kernel solve and a class-anchor loss, achieving competitive or superior accuracy at ~14x speed and under one-eighth memory.
- **vs KIP / FRePo (Kernel Ridge Distillation)**: KIP and FRePo focus on from-scratch network training using infinite-width NTK approximations and MSE objectives. CLP-DD demonstrates that frozen representations admit exact empirical Gram kernels without NTK approximations, and resolves the MSE objective gap via class-anchor cross-entropy.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an exact sample-space closed-form solver and class-anchor outer loss tailored to frozen-backbone linear probing, presenting an elegant algebraic alternative to trajectory matching.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across four prominent vision backbones on both ImageNet-100 and ImageNet-1K, supported by detailed ablations, runtime benchmarks, spurious-correlation tests, and latent PCA visualizations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations, clear narrative progression from structural observations to loss design, and insightful geometric explanations.
- Value: ⭐⭐⭐⭐⭐ Substantially reduces the computational barrier for foundation model dataset distillation, delivering an efficient, DSA-free solution with high practical utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CORP: Closed-Form One-Shot Representation-Preserving Structured Pruning for Transformers](https://en.papernotes.org/NeurIPS2026/model_compression/corp_closed_form_one_shot_representation_preserving_structured_pruning_for_trans/)
- [\[NeurIPS 2026\] C-LoRA: Continual Low-Rank Adaptation for Pre-trained Visual Models](c-lora_continual_low-rank_adaptation_for_pre-trained_visual_models.md)
- [\[NeurIPS 2026\] Rethinking Dataset Distillation for Classification: Do Distilled Sets Outperform Coresets?](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_dataset_distillation_for_classification_do_distilled_sets_outperform_/)
- [\[AAAI 2026\] Compensating Distribution Drifts in Class-incremental Learning of Pre-trained Vision Transformers](../../AAAI2026/model_compression/compensating_distribution_drifts_in_class-incremental_learning_of_pre-trained_vi.md)
- [\[AAAI 2026\] From Parameter to Representation: A Closed-Form Approach for Controllable Model Merging](../../AAAI2026/model_compression/from_parameter_to_representation_a_closed-form_approach_for_controllable_model_m.md)

</div>

<!-- RELATED:END -->
