---
title: >-
  [Paper Note] Rethinking Layer-wise Model Merging through Chain of Merges
description: >-
  [NeurIPS 2026][Model Compression][Model Merging] Addressing the Merging Covariate Shift (MCS) induced by inter-layer independence assumptions in layer-wise model merging, Chain of Merges (CoM) recursively propagates activations through merged layers and applies correlation-weighted closed-form regression, achieving state-of-the-art multi-task performance without retraining.
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "Model Merging"
  - "Merging Covariate Shift"
  - "Chain of Merges"
  - "Activation Normalization"
  - "Task Importance Weighting"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_layer-wise_model_merging_through_chain_of_merges/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_layer-wise_model_merging_through_chain_of_merges/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking Layer-wise Model Merging through Chain of Merges

**Conference**: NeurIPS 2026  
**arXiv**: [2508.21421](https://arxiv.org/abs/2508.21421)  
**Area**: Model Compression  
**Keywords**: Model Merging, Merging Covariate Shift, Chain of Merges, Activation Normalization, Task Importance Weighting  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_layer-wise_model_merging_through_chain_of_merges/](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_layer-wise_model_merging_through_chain_of_merges/)  

## TL;DR
Addressing the Merging Covariate Shift (MCS) induced by inter-layer independence assumptions in layer-wise model merging, Chain of Merges (CoM) recursively propagates activations through merged layers and applies correlation-weighted closed-form regression, achieving state-of-the-art multi-task performance without retraining.

## Background & Motivation
In the era of foundation models, fine-tuning pretrained checkpoints on specialized downstream domains has emerged as the standard paradigm for achieving state-of-the-art performance. However, this trend has caused a proliferation of task-specific models. Merging these specialized checkpoints into a single unified backbone without retraining is essential for modular knowledge reuse and resource-efficient deployment. While parameter-space methods (such as Task Arithmetic, TIES, and DARE) and activation-alignment techniques (such as RegMean and FisherAVG) have made notable strides, existing frameworks invariably rely on a strong simplification: they assume layers in deep networks can be merged independently and execute the merging of all layers simultaneously.

Deep neural networks, however, are inherently sequential computation graphs where the inputs to downstream layers are conditioned on the outputs of upstream computation. In activation-based merging techniques, the input covariance matrices are computed using activations sampled from the original, unmerged task models. Once early-layer parameters are replaced by their merged counterparts, the distribution of intermediate activations shifts abruptly. Consequently, downstream layers receive inputs that diverge significantly from the distributions on which their merging regression was optimized. This discrepancy mirrors the internal covariate shift observed during initial network training, which the authors term Merging Covariate Shift (MCS). Even minor discrepancies in early layers cascade through the network like a butterfly effect, leading to escalating representation mismatches and severe performance degradation at inference time.

To resolve this issue, tuning weights in parameter space or relying on pre-merge statistics is fundamentally insufficient. The key insight is to break the assumption of inter-layer independence and establish a bottom-up, autoregressive merging pipeline that explicitly conditions the merging of each layer on the actual activation distributions produced by preceding merged layers. **Core idea: formulate model merging as an autoregressive distillation chain (Chain of Merges, CoM) that sequentially updates activation statistics by propagating inputs through merged layers, combined with off-diagonal feature correlation weighting and activation normalization to eliminate merging covariate shift.**

## Method

### Overall Architecture
Chain of Merges (CoM) casts multi-model merging into a bottom-up recursive distillation chain operating across all linear layers of a Transformer architecture (focusing on attention projections in LoRA fine-tuning). The merging starts at the first layer using raw input calibration data. For each subsequent layer, calibration samples are propagated forward through all preceding merged layers to capture the actual activation distribution that the model will encounter during inference. Feature activations are normalized to stabilize the Gram matrix, task importance weights are computed from off-diagonal feature correlations, and a closed-form least-squares solution is derived to produce the merged weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-task Checkpoints & Calibration Data<br/>{W_i^l}, {X_i^1}"] --> B["Bottom-Up Recursive Forward Pass<br/>Generate real activations X^ through merged layers"]
    B --> C["Activation Normalization & Correlation Matrix<br/>Compute X~ and G_i^l"]
    C --> D["Correlation-Based Task Importance Weighting<br/>Sum off-diagonal absolute entries ω_i^l"]
    D --> E["Importance-Weighted Closed-Form Regression<br/>Solve merged layer weights W_M^l"]
    E -->|Iterate layer-by-layer l = 1...L| B
    E --> F["Globally Consistent Merged Model<br/>{W_M^l}"]
```

### Key Designs

**1. Bottom-Up Recursive Forward Pass: Eliminating Merging Covariate Shift**
Prior activation-matching methods like RegMean compute the closed-form solution using original pre-merge activations $X_i^l = \sigma^{l-1}(W_i^{l-1} X_i^{l-1})$. Once layer $l-1$ is merged into $W_M^{l-1}$, the actual runtime input distribution shifts, resulting in Merging Covariate Shift (MCS). CoM introduces an explicit recursive dependency by substituting pre-merge inputs with post-merge activations $\hat{X}_i^l$:
$$\hat{X}_i^l = \sigma^{l-1}(W_M^{l-1} \hat{X}_i^{l-1})$$
where the base case at the input layer is fixed to the raw calibration samples $\hat{X}_i^1 = X_i^1$. Because all preceding layers $1 \dots l-1$ are already merged and locked when solving layer $l$, the computed activation statistics exactly reflect the accumulated downstream representation, effectively arresting error propagation throughout the network.

**2. Activation Normalization: Addressing Ill-Conditioned Gram Matrices**
In Transformer models, intermediate token activations frequently occupy a low-dimensional intrinsic subspace, which becomes even more pronounced under low-rank adaptation (LoRA). As a consequence, raw activation Gram matrices are severely ill-conditioned, and inverting them introduces severe numerical instability and representation collapse. To overcome this, CoM normalizes the propagated activations by their $\ell_2$ norm prior to forming the covariance matrix:
$$\tilde{X}_i^l = \hat{X}_i^l \,/\, \|\hat{X}_i^l\|_2$$
Replacing unnormalized Gram matrices with correlation matrices $G_i^l = \tilde{X}_i^l (\tilde{X}_i^l)^\top$, supplemented by Moore-Penrose pseudoinverse and Tikhonov regularization (damping factor 0.95), dramatically improves the condition number and ensures stable matrix inversion.

**3. Correlation-Based Task Importance Weighting: Protecting Divergent Tasks**
In multi-task merging, task contributions are intrinsically asymmetrical. Tasks that lie semantically close to the pretraining distribution possess well-decorrelated representations and can easily rely on base model features. Conversely, specialized tasks that deviate significantly from pretraining concentrate their representations along a few dominant directions; these tasks suffer the highest risk of performance collapse if merged with uniform weights. CoM uses the sum of off-diagonal absolute entries of the correlation matrix as a proxy for task divergence from pretraining:
$$\omega_i^l = \sum_{p < q} |(G_i^l)_{pq}|$$
Higher off-diagonal correlation indicates strong representational collinearity and high task specificity, warranting a larger importance weight $\omega_i^l$. This weighting is calculated directly on the merged model activations without needing extra forward passes on the pretrained base model.

**4. Importance-Weighted Closed-Form Regression: Globally Optimal Layer Updates**
Integrating the recursive activations and correlation weights, the layer-wise merging problem is formulated as a weighted least-squares regression objective:
$$\arg\min_{W_M^l} \sum_{i=1}^N \omega_i^l \left\| W_M^l \tilde{X}_i^l - W_i^l \tilde{X}_i^l \right\|_2^2$$
Setting the gradient with respect to $W_M^l$ to zero yields a closed-form analytical solution:
$$W_M^l = \left( \sum_{i=1}^N \omega_i^l W_i^l G_i^l \right) \left( \sum_{i=1}^N \omega_i^l G_i^l \right)^{-1}$$
This update requires neither gradient descent backpropagation nor extensive hyperparameter grid search, producing an optimal merged weight matrix conditioned on prior layer updates in a single unified pass.

## Key Experimental Results

### Main Results
The table below reports average normalized and absolute accuracies (%) across 8 vision datasets and 6 language datasets under LoRA fine-tuning (rank $r=16$). ViT-B/32 and ViT-L/14 serve as vision backbones, and Llama-3 8B serves as the language backbone.

| Architecture / Domain | Metric | Task Arithmetic | TIES | RegMean | CoreTSV (Runner-up) | CoM (Ours) | Individual FT Upper Bound |
|---|---|---|---|---|---|---|---|
| **ViT-B/32 (Vision)** | Normalized Acc (%) | 63.78 | 63.70 | 66.02 | 76.43 | **92.40** | 100.0 |
| **ViT-B/32 (Vision)** | Absolute Acc (%) | 53.61 | 53.54 | 55.49 | 64.24 | **77.85** | 84.05 |
| **ViT-L/14 (Vision)** | Normalized Acc (%) | 74.79 | 75.51 | 69.85 | 86.21 | **91.06** | 100.0 |
| **ViT-L/14 (Vision)** | Absolute Acc (%) | 69.01 | 69.67 | 64.45 | 79.55 | **84.02** | 92.27 |
| **Llama-3 8B (Language)** | Normalized Acc (%) | 90.38 | 91.08 | 87.58 | 94.16 | **99.50** | 100.0 |
| **Llama-3 8B (Language)** | Absolute Acc (%) | 83.64 | 84.29 | 81.05 | 87.14 | **92.07** | 92.54 |

Under full fine-tuning on vision tasks, CoM also maintains state-of-the-art performance, achieving 94.8% normalized accuracy on ViT-B/32 (surpassing ISO-C at 93.2%) and 97.8% on ViT-L/14 (on par with ISO-C at 98.4%).

### Ablation Study
Systematic ablation of CoM components under LoRA fine-tuning highlights the individual contribution of mitigating Merging Covariate Shift (MCS), Activation Normalization (Norm), and Feature Correlation Weighting (FC):

| Mitigate MCS | Activation Normalization (Norm) | Feature Correlation Weighting (FC) | ViT-B/32 (%) | ViT-L/14 (%) | Llama-3 8B (%) | Note |
|:---:|:---:|:---:|:---:|:---:|:---:|---|
| ✗ | ✗ | ✗ | 66.02 | 69.85 | 87.58 | Baseline RegMean without recursive updates |
| ✓ | ✗ | ✗ | 82.53 | 83.55 | 99.35 | Recursive activation update only |
| ✓ | ✓ | ✗ | 83.51 | 86.80 | 99.48 | Improved matrix conditioning via normalization |
| ✓ | ✓ | ✓ | **92.62** | **91.06** | **99.50** | Full CoM framework |

Sample efficiency analysis shows that CoM achieves 75.35% with only 2 samples per task on ViT-B/32, reaches 83.86% with 5 samples (already outperforming all baselines except CoreTSV), reaches 90.61% with 50 samples, and plateaus near optimal performance between 100 and 500 samples (91.86% - 92.40%).

### Key Findings
- **Mitigating MCS is the primary driver of performance gains**: Resolving MCS via recursive activation updates alone improves normalized accuracy from 66.02% to 82.53% on ViT-B/32 (+16.51 points) and from 87.58% to 99.35% on Llama-3 8B, demonstrating that activation mismatch accumulation across layers is the core bottleneck of prior activation-matching methods.
- **Task heterogeneity dictates the impact of importance weighting**: Feature correlation weighting provides a major boost of over 9 points in vision benchmarks (83.51% to 92.62% on ViT-B/32), but gives modest gains on language tasks (99.48% to 99.50%). This occurs because the 6 language tasks share similar NLI/classification label spaces and semantic distributions, whereas the 8 vision datasets span drastically different domains (satellite imagery, traffic signs, textures, and digits), making non-uniform weighting essential to safeguard divergent tasks.
- **Covariate shift escalates monotonically with depth**: Using Earth Mover's Distance (Wasserstein-2 distance under multivariate Gaussian assumptions), the authors empirically show that MCS grows steadily as depth increases, confirming the compounding nature of representation errors in deep models.

## Highlights & Insights
- **Framing model merging through internal covariate shift**: The paper bridges deep learning training dynamics with post-hoc model merging, pinpointing the breakdown of layer-wise independence as Merging Covariate Shift.
- **Zero-overhead autoregressive closed-form formulation**: Although CoM operates sequentially from input to output, each layer update requires only a single forward pass per task across the network without backpropagation, maintaining comparable computational overhead and memory footprint to standard RegMean.
- **Unsupervised task importance via Gram matrix correlations**: Using off-diagonal Gram matrix elements directly correlates with the empirical accuracy gap between fine-tuned and zero-shot checkpoints, bypassing expensive Fisher Information matrices or task-specific loss optimization.

## Limitations & Future Work
- **Dependency on calibration data**: While CoM requires as few as 5 to 50 unlabelled samples per task, it still relies on input data, unlike purely parameter-space methods like Task Arithmetic that are entirely data-free.
- **Restriction to linear layers**: The closed-form analytical solution strictly covers linear projections (e.g., attention projections in LoRA). Non-linear activations and normalization layers still fall back to standard weight averaging.
- **Future directions**: Investigating synthetic data generation to remove calibration data requirements, and generalizing recursive activation tracking to MoE architectures and dynamic routing mechanisms.

## Related Work & Insights
- **vs RegMean**: RegMean proposed closed-form layer-wise least squares regression but computed all layers simultaneously on unmerged activations, suffering catastrophic failure on deep or scaled architectures (such as ViT-L/14); CoM autoregressively propagates true intermediate activations to eliminate MCS.
- **vs CoreTSV / TSV / Iso-C**: These methods mitigate interference directly in parameter weight space via SVD alignment and isotropic normalization; CoM aligns activations directly, yielding superior fidelity on LoRA checkpoints (outperforming CoreTSV by over 16 points on ViT-B/32).
- **vs AdaMerging++ / ProDistill**: These approaches optimize merging coefficients through iterative gradient descent; CoM derives an exact closed-form solution without backpropagation, providing significantly faster merging and deterministic results.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates Merging Covariate Shift and resolves it with a principled autoregressive distillation chain.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across vision and language backbones (ViT-B/L, Llama-3 8B), LoRA and full fine-tuning, accompanied by rigorous MCS quantification and ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, disciplined mathematical derivations, and tight alignment between problem formulation and empirical verification.
- Value: ⭐⭐⭐⭐⭐ Provides an efficient, near-lossless closed-form tool for multi-task model merging and modular adaptation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Differentially Private Model Merging](https://en.papernotes.org/NeurIPS2026/model_compression/differentially_private_model_merging/)
- [\[NeurIPS 2026\] LAQuant: A Simple Overhead-free Large Reasoning Model Quantization by Layer-wise Lookahead Loss](https://en.papernotes.org/NeurIPS2026/model_compression/laquant_a_simple_overhead_free_large_reasoning_model_quantization_by_layer_wise/)
- [\[CVPR 2026\] Bridging Domains through Subspace-Aware Model Merging](../../CVPR2026/model_compression/bridging_domains_through_subspace-aware_model_merging.md)
- [\[NeurIPS 2026\] Communication-Efficient Personalized Adaptation via Federated-Local Model Merging](https://en.papernotes.org/NeurIPS2026/model_compression/communication_efficient_personalized_adaptation_via_federated_local_model_mergin/)
- [\[NeurIPS 2026\] Can Model Merging Improve Aggregation in DiLoCo?](https://en.papernotes.org/NeurIPS2026/model_compression/can_model_merging_improve_aggregation_in_diloco/)

</div>

<!-- RELATED:END -->
