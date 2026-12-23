---
title: >-
  [Paper Note] Fixed-Point Masked Generative Modeling
description: >-
  [NeurIPS 2026][Image Generation][Masked Generative Models] Proposes CoFRe, a fixed-point masked generative modeling framework that replaces intermediate transformer layers with an equilibrium solver and 3-state reuse.
tags:
  - Image Generation
  - Image Generation
  - Masked Generative Models
  - Fixed-Point Solver
  - Discrete Diffusion
date: 2026-10-28
content_hash: afc88f0da64688db
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/fixed-point_masked_generative_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/fixed-point_masked_generative_modeling/) for clean math rendering, diagrams, and cross-venue search.

# Fixed-Point Masked Generative Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2605.31215](https://arxiv.org/abs/2605.31215)  
**OpenReview**: [https://openreview.net/forum?id=7Ox69QdIwT](https://openreview.net/forum?id=7Ox69QdIwT)  
**Code**: [https://github.com/andreamiele/fp-mgm/](https://github.com/andreamiele/fp-mgm/)  
**Area**: Image Generation  
**Keywords**: Masked Generative Models, Fixed-Point Solver, Cross-Step Consistency, Three-State Reuse, Discrete Diffusion  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/fixed-point_masked_generative_modeling/](https://en.papernotes.org/NeurIPS2026/image_generation/fixed-point_masked_generative_modeling/)  

## TL;DR
This paper introduces CoFRe, a fixed-point masked generative modeling framework that replaces intermediate fixed-depth transformer stacks with a parameter-shared fixed-point solver for adaptive depth, combined with cross-step consistency loss and token-aware three-state reuse to drastically cut parameter count and VRAM while substantially improving low-budget generation quality.

## Background & Motivation
Masked Generative Models (MGMs), such as discrete diffusion language models (MDLM) and masked image generative transformers (MaskGIT), generate sequences by iteratively unmasking corrupt tokens via bidirectional transformers. They enable parallel decoding and achieve impressive performance across modalities. However, conventional MGMs are computationally expensive: each iterative refinement step executes a full bidirectional transformer forward pass across the entire sequence. As a result, training incurs huge VRAM consumption and long training times. More critically, when sampling under low compute budgets—constrained by the total number of transformer-block forward passes—the fixed denoiser capacity per step leads to catastrophic degradation in generation quality.

Existing efforts to enhance MGM efficiency primarily focus on improving sampler schedules or designing compact, fixed-depth denoiser architectures. Yet, both paradigms leave the per-step compute allocation rigid and decoupled from step difficulty. While Deep Equilibrium Models (DEQs) and continuous Fixed-Point Diffusion Models (FPDMs) demonstrate that weight-shared fixed-point layers can decouple parameter scale from effective layer depth, techniques developed for continuous diffusion do not readily transfer to discrete masked generation. In masked denoising, discrete token-wise transitions are abrupt and non-uniform: some positions remain visible, others remain masked, and newly revealed tokens undergo sudden shifts in local conditioning.

Consequently, fixed-point masked generative modeling faces two primary challenges: discrete cross-step shifts induce non-smooth representation drift and lagged logit degradation, while previous fixed-point equilibrium states cannot be uniformly reused across all positions. **The core idea is to introduce CoFRe, a comprehensive training-to-inference framework that replaces intermediate denoiser layers with a weight-shared fixed-point solver, regularizes hidden representations across noise levels via a cross-step consistency loss, and warm-starts inference using a token-aware three-state reuse schedule.**

## Method

### Overall Architecture
CoFRe decomposes a standard masked generative denoiser into four modular components: an explicit preprocessing stack $P_{\theta_P}$, an input-conditioning projection $G_{\theta_G}$, an implicit fixed-point block $F_{\theta_F}$, and an explicit postprocessing stack $H_{\theta_H}$. At each denoising step $t$, the corrupted discrete sequence is first mapped to initial hidden representations, conditioned into the fixed-point block to iteratively solve for the hidden equilibrium state, and finally projected to clean token logits by the postprocessing stack.

During training, the model optimizes the fixed-point block using Stochastic Jacobian-Free Backpropagation (S-JFB) and enforces cross-step consistency across nested, correlated masks. During sampling, the fixed-point solver is warm-started using a token-aware Three-State Reuse (3SR) mechanism conditioned on whether tokens are stable visible, still-masked, or newly revealed.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Corrupted Discrete Sequence z_t and Timestep t"] --> B["Explicit Preprocessing P and Projection G<br/>Extract initial representations and conditioning signal"]
    B --> C["Implicit Fixed-Point Block F<br/>Adaptive iteration to approximate hidden equilibrium"]
    C --> D["Explicit Postprocessing Stack H<br/>Map equilibrium hidden state to output logits"]
    C -.->|"Previous Equilibrium h*_{t+1}"| E["Three-State Reuse 3SR<br/>Modulate warm-start by visible/masked/revealed state"]
    E -.->|"Solver Initialization h0_t"| C
    D --> F["Supervision: Base Masked CE + Cross-Step Consistency Loss"]
```

### Key Designs

**1. Fixed-Point Masked Denoising Backbone: Decoupling Parameter Scale from Computation Depth**
Standard MGMs parameterize deep transformer stacks where parameter count scales linearly with depth, preventing adaptive computation across sampling steps. CoFRe replaces the redundant intermediate layers with a weight-shared fixed-point block, formulating the denoising mapping as:
$$
\mathbf{h}_{\mathrm{pre},t}=P_{\theta_{P}}(\mathbf{z}_{t},t),\;\tilde{\mathbf{h}}_{t}=G_{\theta_{G}}(\mathbf{h}_{\mathrm{pre},t}),\;\mathbf{h}_{t}^{\star}=\operatorname{Fix}\!\left(F_{\theta_{F}}(\cdot;\tilde{\mathbf{h}}_{t},t)\right),\;\boldsymbol{\ell}_{\theta}(\mathbf{z}_{t},t)=H_{\theta_{H}}(\mathbf{h}_{t}^{\star},t)
$$
Given $K_{\mathrm{pre}}$, $K_{\mathrm{fp}}$, and $K_{\mathrm{post}}$ transformer blocks in the respective stages, the network only parameterizes $K_{\mathrm{pre}}+K_{\mathrm{fp}}+K_{\mathrm{post}}$ distinct layers while enabling an effective depth of $K_{\mathrm{pre}}+NK_{\mathrm{fp}}+K_{\mathrm{post}}$ across $N$ solver iterations. During training, Stochastic Jacobian-Free Backpropagation (S-JFB) samples $N_{\mathrm{ng}} \sim \mathcal{U}\{0,\dots,4\}$ no-gradient iterations to approach equilibrium without saving intermediate activations, followed by $N_{\mathrm{g}} \sim \mathcal{U}\{3,\dots,6\}$ gradient-tracked iterations, thereby drastically cutting VRAM usage while exposing the model to diverse solver depths.

**2. Cross-Step Consistency Regularization: Temporal Representation Alignment as Self-Distillation**
In the low-budget sampling regime, discrete step jumps trigger severe representation shifts and lagged logit drift. Because standard cross-entropy provides supervision only at the final output of masked tokens, intermediate fixed-point trajectories drift across timesteps. CoFRe introduces a cross-step consistency loss $\mathcal{L}_{\mathrm{CONS}}$ on correlated masks. Given a clean sample $\mathbf{x}$, student and teacher timesteps $t_c < t_s$ are generated using shared uniform noise draws to produce nested masks where the teacher context is strictly cleaner. The model minimizes the mean squared error between student and teacher hidden states:
$$
\mathcal{L}_{\mathrm{CONS}}=\left\|\mathbf{h}_{s}-\mathrm{sg}(\mathbf{h}_{c})\right\|_{2}^{2}
$$
where $\mathrm{sg}(\cdot)$ denotes the stop-gradient operator. This term acts as representation-space cross-time self-distillation, encouraging the denoiser to anticipate future cleaner equilibrium states under noisy student inputs, which substantially sharpens masked token predictions.

**3. Three-State Reuse Warm-Starting: Token-Dependent Solver Initialization**
At inference time, numerical solvers require an initial state $\mathbf{h}_t^0$. While warm-starting from the previous fixed-point solution ($\mathbf{h}_t^0 = \mathbf{h}_{t+1}^\star$) is effective in continuous diffusion, it assumes uniform spatial stability. In discrete masked denoising, token transitions are non-uniform: empirical distance analysis shows that newly revealed tokens suffer large representation shifts, still-masked tokens experience moderate shifts that decay as visibility grows, and unchanged visible tokens remain highly stable. CoFRe introduces the Three-State Reuse (3SR) rule:
$$
\mathbf{h}_{t}^{0}=\boldsymbol{\gamma}_{t}\odot\mathbf{h}_{t+1}^{\star}+(1-\boldsymbol{\gamma}_{t})\odot\mathbf{h}_{\mathrm{pre},t}
$$
where the token-wise modulation coefficient $\gamma_t^i$ is defined by transition type:
$$
\gamma_{t}^{i}=\begin{cases}1.0,&\text{if position } i \text{ is an unchanged visible token} \\ \gamma_{\mathrm{mask,min}}+(\gamma_{\mathrm{mask,max}}-\gamma_{\mathrm{mask,min}})v_t,&\text{if position } i \text{ is still masked} \\ 0.2,&\text{if position } i \text{ is newly revealed}\end{cases}
$$
with $v_t = \frac{1}{d}\sum_{j=1}^d \mathbb{I}[z_t^j \neq [\textsc{mask}]]$ representing the visible token fraction. This prevents severe initialization bias on newly decoded tokens while maximizing acceleration on stable visible contexts.

**4. Pretrained MGM Checkpoint Adaptation: CKA-Guided Layer Mapping**
Rather than training from scratch, CoFRe provides a distillation recipe to convert pretrained MGMs into parameter-efficient FP-MGMs. Linear Centered Kernel Alignment (CKA) reveals a sharp boundary between layers 5 and 6 in a 12-layer MDLM: layers 1–5 form an early feature-extraction block, while layers 6–12 exhibit near-saturated similarity (mean CKA 0.998). CoFRe initializes the fixed-point block using layer 6, assigns layer 1 to preprocessing and layer 12 to postprocessing, and adapts the converted network via a temperature-scaled teacher-student KL loss. With only 40k adaptation steps (4% of pretraining compute), the adapted checkpoint surpasses the 1M-step from-scratch baseline.

### Loss & Training
During training from scratch, the total objective combines the base masked cross-entropy loss with the consistency term:
$$
\mathcal{L} = \mathcal{L}_{\mathrm{MGM}} + \lambda \mathcal{L}_{\mathrm{CONS}}
$$
where $\lambda$ is linearly warmed up from 0 to 0.1 over the first 5k steps of the post-training phase. To prevent over-sharpening and entropy collapse, early stopping is triggered when validation perplexity exceeds the pre-consistency baseline by 15%. For checkpoint adaptation, the objective optimizes cross-entropy plus temperature-scaled logits KL on student masked positions $\mathcal{M}_s$:
$$
\mathcal{L}=\mathcal{L}_{\mathrm{base}}+\lambda\tau^{2}\frac{1}{|\mathcal{M}_{s}|}\sum_{i\in\mathcal{M}_{s}}\mathrm{KL}\!\left(p_{c}^{\tau}(i)\,\|\,p_{s}^{\tau}(i)\right)
$$
with distillation temperature $\tau=1.5$, $\lambda=0.1$, and noise gap $\Delta \sim \mathcal{U}[0.05, 0.30]$.

## Key Experimental Results

### Main Results
The authors evaluate CoFRe on OpenWebText language modeling (context length 1024) and ImageNette image generation (256×256 resolution). Sampling compute budgets are strictly measured in transformer-block forward passes.

| Dataset / Modality | Forward Budget | Ours (CoFRe) | Strong Baseline (MDLM+SDTT / MaskGIT) | Gain / Description |
|---|---|---|---|---|
| OpenWebText (Text Gen.) | 96 passes | **101.791** (Gen. PPL) | 193.050 (MDLM+SDTT) | Generative PPL reduced by 47.3% |
| OpenWebText (Text Gen.) | 192 passes | **65.182** (Gen. PPL) | 89.170 (MDLM+SDTT) | Generative PPL reduced by 26.9% |
| OpenWebText (Text Gen.) | 384 passes | **48.755** (Gen. PPL) | 62.290 (MDLM+SDTT) | Generative PPL reduced by 21.7% |
| OpenWebText (Text Gen.) | 768 passes | **37.846** (Gen. PPL) | 47.040 (MDLM+SDTT) | Generative PPL reduced by 19.5% |
| ImageNette (Image Gen.) | 48 passes | **96.733** (FID) | 174.086 (MaskGIT-Large) | FID drops 77.35 pts, IS increases 9.29 → 14.41 |
| ImageNette (Image Gen.) | 96 passes | **51.008** (FID) | 117.644 (MaskGIT-Large) | FID drops 66.64 pts, IS increases 13.37 → 15.96 |
| ImageNette (Image Gen.) | 192 passes | **27.624** (FID) | 54.617 (MaskGIT-Large) | FID cut by ~50%, clearly superior visual quality |
| ImageNette (Image Gen.) | 384 passes | **22.838** (FID) | 30.020 (MaskGIT-Large) | Outperforms full-depth baseline with 2× faster training |

Training and hardware efficiency: on OpenWebText, CoFRe reduces parameter count by 38.8%, training time by 11.5% (~139h → ~123h), and per-GPU VRAM by 16.9% (112.4 GiB → 93.44 GiB). On ImageNette, CoFRe reduces training time by 48.6% (17h46m → 9h08m) and peak VRAM by 50.7% (72.45 GiB → 35.74 GiB) compared to MaskGIT-Large.

### Ablation Study
Ablation on OpenWebText demonstrates the impact of individual CoFRe components across forward budgets 96 and 768 (reporting GPT-2 Large Generative PPL and sample entropy):

| Configuration / Ablation | Budget 96 (PPL / Entropy) | Budget 768 (PPL / Entropy) | Note |
|---|---|---|---|
| MDLM Baseline | 830.82 / 5.91 | 143.88 / 5.70 | Severe degradation under low sampling budget |
| FP-MDLM (Fixed-point only) | 375.63 / 5.81 | 179.65 / 5.70 | Improves low budget by 54.8%, lags at high budget |
| FP-MDLM + Full Reuse | 516.68 / 5.82 | 269.01 / 2.21 | Unregularized reuse suffers catastrophic entropy collapse |
| FP-MDLM + 3SR | 454.10 / 5.80 | 254.26 / 5.38 | Reduces transition shock but logit drift remains |
| FP-MDLM + $\mathcal{L}_{\mathrm{CONS}}$ | 104.15 / 5.45 | 41.67 / 5.16 | Consistency regularization is the primary driver of quality |
| **Full CoFRe (FP-MDLM + $\mathcal{L}_{\mathrm{CONS}}$ + 3SR)** | **101.79 / 5.43** | **37.85 / 5.14** | Best overall trade-off across all budgets |
| Adapted Checkpoint (40k steps + 3SR) | 286.40 / 5.70 | 126.87 / 5.57 | Uses 4% compute while outperforming 1M-step baseline |

### Key Findings
- **Consistency Regularization Drives Low-Budget Gains**: Introducing $\mathcal{L}_{\mathrm{CONS}}$ drops low-budget perplexity from 375.63 to 104.15 on FP-MDLM and reduces lagged logit KL by 15.2% on average (19.0% at lag 1), confirming its function as temporal self-distillation.
- **Synergy Between 3SR and Representation Regularization**: While naive full reuse causes severe mode collapse on unregularized models (entropy dropping to 2.21 at budget 768), 3SR combined with $\mathcal{L}_{\mathrm{CONS}}$ delivers consistent gains by modulating initialization based on token transition types.
- **High Efficiency of Pretrained Checkpoint Adaptation**: Guided by CKA layer similarity showing late-layer redundancy, mapping pretrained weights allows a converted FP-MDLM to attain 126.87 PPL in 40k steps, outperforming the from-scratch 1M-step baseline (179.65 PPL).

## Highlights & Insights
- **Bridging Implicit Solvers and Discrete Token Dynamics**: Addresses the failure of continuous fixed-point methods in discrete domains by quantifying token-wise equilibrium displacement and formulating a state-aware interpolation schedule.
- **Representation-Level Temporal Self-Distillation**: Replaces costly multi-stage sample-level distillation pipelines with an elegant hidden-state MSE loss over nested correlated masks, stabilizing cross-step predictions without external teachers.
- **Geometry-Informed Model Pruning and Sharing**: Employs Linear CKA to demonstrate that deep transformer layers operate as iterative refinements in a shared representational manifold, providing empirical grounding for weight-shared fixed-point replacement.

## Limitations & Future Work
- **Evaluation Scale**: Experiments are conducted on OpenWebText and ImageNette benchmarks; validating scalability on billion-parameter LLMs and high-resolution text-to-image/video models remains future work.
- **Heuristic Hyperparameter Tuning**: Setting 3SR coefficients and the 15% validation perplexity early-stopping threshold requires empirical calibration to avoid over-sharpening.
- **Monotonic Masking Assumption**: The 3SR schedule is designed for unidirectional unmasking trajectories and may require reformulation for non-monotonic samplers involving remasking.

## Related Work & Insights
- **vs MDLM / MaskGIT**: Traditional MGMs apply full transformer passes at every step; CoFRe enables adaptive computation depth through an implicit solver, achieving superior sample quality under matched compute budgets.
- **vs SDTT**: While SDTT performs multi-stage distillation across sampling steps, CoFRe achieves strong temporal consistency through a single hidden-state MSE loss on correlated masks during post-training.
- **vs FPDM**: FPDM is limited to continuous diffusion trajectories; CoFRe introduces token-aware three-state reuse to successfully handle discrete, abrupt token transitions in masked generative modeling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of fixed-point equilibrium solvers into discrete masked generation with tailored consistency and reuse schemes.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across text and vision, extensive ablations, CKA feature geometry analysis, and hardware profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, insightful problem decomposition, and high-quality figures.
- Value: ⭐⭐⭐⭐⭐ Provides a practical and effective blueprint for training and deploying compute-adaptive masked generative models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Partition Generative Modeling: Masked Modeling Without Masks](../../ICLR2026/image_generation/partition_generative_modeling_masked_modeling_without_masks.md)
- [\[NeurIPS 2026\] Root-Selecting Fixed-Point Inversion for Rectified Flows via Trajectory Straightness](https://en.papernotes.org/NeurIPS2026/image_generation/root-selecting_fixed-point_inversion_for_rectified_flows_via_trajectory_straight/)
- [\[NeurIPS 2026\] Generative Modeling via Drifting](generative_modeling_via_drifting.md)
- [\[CVPR 2025\] Identity-preserving Distillation Sampling by Fixed-Point Iterator](https://en.papernotes.org/CVPR2025/image_generation/identity-preserving_distillation_sampling_by_fixed-point_iterator/)
- [\[NeurIPS 2025\] Towards a Golden Classifier-Free Guidance Path via Foresight Fixed Point Iterations](../../NeurIPS2025/image_generation/towards_a_golden_classifier-free_guidance_path_via_foresight_fixed_point_iterati.md)

</div>

<!-- RELATED:END -->
