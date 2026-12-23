---
title: >-
  [Paper Note] CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation
description: >-
  [NeurIPS 2026][Video Generation][diffusion distillation] Addressing the severe motion degradation and mode collapse of standard Distribution Matching Distillation (DMD) under few-step video generation budgets, this paper introduces a copula-aware perspective via Sklar's theorem and proposes CoDMD—a lightweight relational regularizer that reuses score predictions across batch elements and temporal frames to achieve 25× acceleration and state-of-the-art 4-step synthesis.
tags:
  - "NeurIPS 2026"
  - "Video Generation"
  - "diffusion distillation"
  - "distribution matching distillation"
  - "copula theory"
  - "few-step generation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/codmd_copula_aware_distribution_matching_distillation_for_fast_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/codmd_copula_aware_distribution_matching_distillation_for_fast_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2606.21982](https://arxiv.org/abs/2606.21982)  
**Code**: [https://andrew-zhang98.github.io/CoDMD_page](https://andrew-zhang98.github.io/CoDMD_page)  
**Area**: Video Generation  
**Keywords**: diffusion distillation, video generation, distribution matching distillation, copula theory, few-step generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/codmd_copula_aware_distribution_matching_distillation_for_fast_video_generation/](https://en.papernotes.org/NeurIPS2026/video_generation/codmd_copula_aware_distribution_matching_distillation_for_fast_video_generation/)  

## TL;DR
Addressing the severe motion degradation and mode collapse of standard Distribution Matching Distillation (DMD) under few-step video generation budgets, this paper introduces a copula-aware perspective via Sklar's theorem and proposes CoDMD—a lightweight relational regularizer that reuses score predictions across batch elements and temporal frames to achieve 25× acceleration and state-of-the-art 4-step synthesis.

## Background & Motivation
Spatio-temporal diffusion and flow-matching transformers represent the dominant paradigm for high-fidelity image and video synthesis. However, their interactive real-world deployment remains severely hindered by massive computational costs: generating high-resolution and multi-frame video clips necessitates 50 to 100 iterative denoising steps (NFE). To alleviate this inference bottleneck, few-step distillation techniques such as Distribution Matching Distillation (DMD) have gained prominence. Unlike trajectory-matching schemes that strictly force step-by-step alignment along the sampling path, DMD optimizes a reverse-KL divergence objective to directly align student sample distributions with the real data distribution. Nevertheless, when the inference budget is aggressively compressed to 4 steps or fewer, standard DMD exhibits severe visual degradation in video generation—including broken camera dynamics, unnaturally sluggish motion, structural layout disintegration, and heavy color oversaturation.

Through the theoretical lens of Sklar's theorem, any continuous multivariate joint distribution decomposes uniquely into its 1D marginal distributions and a copula that fully captures the inter-coordinate dependence geometry. High-quality video generation demands not only realistic per-frame or local appearance (governed by marginal distributions) but also coherent temporal coupling, multi-object interactions, and dynamic camera trajectories across frames and samples (governed by the underlying copula). Standard DMD, however, relies on an intra-sample coordinate-wise score-matching objective whose update direction optimizes each spatio-temporal coordinate independently, exerting no explicit constraint on relational geometry across temporal frames or batch elements. Furthermore, the reverse-KL objective is inherently mode-seeking: it heavily penalizes students for placing probability mass where the teacher is absent, while entirely failing to penalize students for omitting teacher-supported modes. Under strict 4-step capacity constraints, this structural omission forces the generator into degenerate, overly concentrated local optima characterized by static motion and collapsed layouts.

The angle of attack in this work is to directly regularize the under-constrained copula structure by exploiting existing training signals. Because standard DMD training already evaluates the score functions of both the frozen teacher denoiser and the online fake model at every optimization step, relational geometric information about the teacher's score field is readily available without requiring auxiliary networks, extra datasets, or multi-step sampling trajectories. **Core idea: propose Copula-aware Distribution Matching Distillation (CoDMD), which reuses teacher and fake score predictions to construct pairwise cosine similarity matrices across batch elements and temporal frames, enforcing a relational score-as-target objective that penalizes mode collapse and achieves lossless 4-step video distillation.**

## Method

### Overall Architecture
CoDMD aims to distill a 50-step pretrained video diffusion teacher into a 4-step student generator. The framework extends the classical triplet structure of DMD—comprising the student generator, an online tracking fake denoiser, and a frozen teacher denoiser. In each training iteration, the student simulates a video clip from standard Gaussian noise in 4 backward steps. The generated video is then perturbed via forward diffusion and fed into both the frozen real teacher and the online fake model to compute their respective score predictions. Alongside standard coordinate-wise DMD supervision, CoDMD pools the outputs along spatial and temporal dimensions to build pairwise cosine similarity matrices across the batch and across frames. These similarity matrices are mapped into target and student relational probability distributions via a temperature-scaled softmax, providing dual-granularity copula regularization that updates the student generator via backpropagation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Z["Gaussian Noise z"] --> STU["4-Step Student Generator G_theta<br/>Backward simulation outputs video x"]
    STU --> FD["Forward Diffusion Perturbation<br/>Sample t and add noise to obtain x_t"]
    FD --> FAKE["Online Fake Model mu_fake<br/>Tracks student distribution online"]
    FD --> REAL["Frozen Teacher Denoiser mu_real<br/>Provides ground-truth distribution score"]
    STU --> DMD_LOSS["Coordinate-wise DMD Loss<br/>Standard sample-wise reverse-KL update"]
    FAKE --> CO_MAT
    REAL --> CO_MAT
    STU --> CO_MAT
    
    subgraph CO_MAT["Copula-Aware Relational Matrix Construction"]
        direction TB
        B_MAT["Batch-Level Relational Alignment<br/>Spatio-temporal pooled inter-sample similarity"]
        F_MAT["Frame-Level Relational Alignment<br/>Spatially pooled intra-sample inter-frame similarity"]
    end
    
    DMD_LOSS --> TOTAL["Total Objective L_total<br/>Joint backpropagation into generator parameters theta"]
    B_MAT --> TOTAL
    F_MAT --> TOTAL
    TOTAL --> OUT["Fast 4-Step Video Generator"]
```

### Key Designs

**1. Diagnostic of Coordinate-wise DMD via Sklar's Theorem**  
Standard DMD minimizes the reverse-KL divergence between the student-induced distribution and the real data distribution, $D_{\mathrm{KL}}(p_{\text{fake}} \,\|\, p_{\text{real}})$, using a score-as-target reconstruction surrogate:
$$\boldsymbol{\Delta}(\mathbf{x}) \triangleq w_{t}\alpha_{t}\bigl(s_{\text{fake}}(\mathbf{x}_{t},t) - s_{\text{real}}(\mathbf{x}_{t},t)\bigr)$$
$$\mathcal{L}_{\mathrm{DMD}} = \frac{1}{2}\bigl\|\mathbf{x} - \operatorname{stopgrad}(\mathbf{x} - \boldsymbol{\Delta}(\mathbf{x}))\bigr\|_{2}^{2}$$
By Sklar's theorem, the log-density gradient decomposes into marginal score and copula score: $\nabla_{\mathbf{y}}\log p(\mathbf{y}) = s^{\text{marg}}(\mathbf{y}) + s^{\text{cop}}(\mathbf{y})$. Because standard DMD calculates $\boldsymbol{\Delta}(\mathbf{x})$ independently per coordinate, it acts exclusively on marginal density without explicitly constraining the cross-coordinate dependence $s^{\text{cop}}$. As formalized in Proposition 1, two video distributions can share identical 1D marginals across all frames while exhibiting opposite temporal correlations (e.g., $(U, U)$ vs. $(U, -U)$ for standard Gaussian $U$). Furthermore, under restricted student capacity, reverse-KL strictly minimizes to $-\log \pi_{j^{\star}}$ for the dominant mixture mode $\pi_{j^{\star}}$, inherently selecting a single dominant component while ignoring multi-modal diversity. This theoretical deficiency directly causes motion stagnation and structural breakdown in few-step video generation.

**2. Dual-Granularity Score Similarity Matrix Construction**  
To inject relational supervision without computational overhead, CoDMD exploits three tensors available at every iteration: student output $\mathbf{x} \in \mathbb{R}^{F \times C \times H \times W}$, teacher prediction $\mu_{\text{real}}$, and fake prediction $\mu_{\text{fake}}^{\phi}$. CoDMD pools these tensors across two complementary axes:
- **Batch-Level Similarity Matrices**: Each video sample is globally average-pooled across temporal and spatial dimensions $(F, H, W)$, yielding a $C$-dimensional vector per sample. Gathering across all GPUs produces $B_g$ vectors of dimension $C$. Pairwise cosine similarities along the channel dimension form $B_g \times B_g$ matrices $\mathbf{S}_{\text{stu}}^{\text{batch}}$, $\mathbf{S}_{\text{real}}^{\text{batch}}$, and $\mathbf{S}_{\text{fake}}^{\text{batch}}$. This term explicitly regularizes cross-sample diversity and semantic spread across the entire batch.
- **Frame-Level Similarity Matrices**: For each video individually, spatial dimensions $(H, W)$ are average-pooled per frame, preserving temporal length $F$ and channels $C$. Computing pairwise cosine similarities across the $F$ frames yields $F \times F$ matrices $\mathbf{S}_{\text{stu}}^{\text{frame}}$, $\mathbf{S}_{\text{real}}^{\text{frame}}$, and $\mathbf{S}_{\text{fake}}^{\text{frame}}$ per sample on local GPUs. This enforces smooth, coherent temporal transitions and realistic motion dynamics throughout the sequence.

**3. Relational Score-as-Target Surrogate and Gradient Alignment**  
In exact analogy to the coordinate-wise perturbation $\boldsymbol{\Delta}(\mathbf{x}) = s_{\text{fake}} - s_{\text{real}}$, CoDMD defines the relational perturbation as the difference between fake and real similarity matrices: $\boldsymbol{\Delta}_{\mathbf{S}} \triangleq \mathbf{S}_{\text{fake}} - \mathbf{S}_{\text{real}}$. CoDMD establishes a detached target distribution and applies row-wise KL divergence:
$$\mathbf{P}_{\text{tgt}} \triangleq \operatorname{softmax}\bigl(\tau^{-1}[\mathbf{S}_{\text{stu}} - \boldsymbol{\Delta}_{\mathbf{S}}]\bigr), \quad \mathbf{P}_{\text{stu}} \triangleq \operatorname{softmax}\bigl(\tau^{-1}\mathbf{S}_{\text{stu}}\bigr)$$
$$\mathcal{L}_{\text{rel}}^{general} \triangleq \operatorname{KL}\bigl(\mathbf{P}_{\text{tgt}} \,\|\, \mathbf{P}_{\text{stu}}\bigr)$$
where $\tau > 0$ is a temperature parameter and the target is detached from gradient tracking. A first-order Taylor expansion reveals that the gradient with respect to $\mathbf{S}_{\text{stu}}$ takes a clean closed form:
$$\nabla_{\mathbf{S}_{\text{stu}}}\mathcal{L}_{\text{rel}} = \frac{1}{N\tau^2} \mathbf{M}(\mathbf{S}_{\text{stu}}; \tau) \boldsymbol{\Delta}_{\mathbf{S}} + O(\tau^{-3})$$
Here $\mathbf{M}$ is a row-wise positive semidefinite (PSD) softmax Jacobian matrix. Thus, the gradient update direction points directly along $\mathbf{S}_{\text{real}} - \mathbf{S}_{\text{fake}}$, vanishing when critic and teacher agree relationally and driving student similarities toward teacher geometry when they disagree. The full optimization objective combines all terms:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\mathrm{DMD}} + \lambda_{\text{batch}} \mathcal{L}_{\text{rel}}^{\text{batch}} + \lambda_{\text{frame}} \mathcal{L}_{\text{rel}}^{\text{frame}}$$

### Loss & Training
During distillation, teacher parameters are strictly frozen. Student $G_\theta$ and fake denoiser $\mu_{\text{fake}}^\phi$ are both initialized from the teacher's weights. The fake denoiser tracks student outputs at every training step using standard denoising score matching: $\mathcal{L}_{\text{denoise}}^\phi = \|\mu_{\text{fake}}^\phi(\mathbf{x}_t, t) - \operatorname{stopgrad}(\mathbf{x})\|_2^2$. The student generator is updated every 5 steps via $\mathcal{L}_{\text{total}}$. Training uses AdamW ($\beta_1=0.9, \beta_2=0.999$) with batch size 128 (1.3B) and 64 (14B), student learning rate $2 \times 10^{-6}$, fake model learning rate $4 \times 10^{-7}$, and CFG scale 3.5. Relational hyper-parameters are fixed at $\tau = 0.1$ and $\lambda_{\text{batch}} = \lambda_{\text{frame}} = 0.1$. Training runs on 32 NVIDIA A100 (80GB) GPUs with BF16 precision for ~1.5 days.

## Key Experimental Results

### Main Results
Evaluation is performed on the Wan-2.1-T2V diffusion models (1.3B and 14B scales) producing 832×480, 81-frame clips (5 s at 16 fps). The 50-step teacher is distilled into a 4-step generator and evaluated on the official VBench benchmark across quality, semantic alignment, and overall total score.

| Model Scale | Method | NFE | TimeCost ↓ | Quality Score ↑ | Semantic Score ↑ | Total Score ↑ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **Wan2.1-1.3B** | Teacher (Pretrained) | 50×2 | 270s | 84.43 | 80.73 | 83.69 |
| | DMD (CVPR 2024) | 4 | 11s | 84.53 | 78.78 | 83.38 |
| | DCM (ICCV 2025) | 6 | 18s | 83.12 | 74.33 | 81.36 |
| | sCM (arXiv 2024) | 6 | 18s | 83.42 | 72.98 | 81.33 |
| | rCM (arXiv 2025) | 4 | 11s | 83.72 | 79.18 | 82.81 |
| | AVD (arXiv 2026) | 4 | 11s | 84.73 | 79.80 | 83.75 |
| | **CoDMD (Ours)** | **4** | **11s** | **85.50** | **80.27** | **84.46** |
| **Wan2.1-14B** | Teacher (Pretrained) | 50×2 | 710s | 84.71 | 81.75 | 84.12 |
| | DMD (CVPR 2024) | 4 | 27s | 84.56 | 80.84 | 83.81 |
| | sCM (arXiv 2024) | 6 | 44s | 83.48 | 74.01 | 81.52 |
| | rCM (arXiv 2025) | 4 | 27s | 84.97 | 80.35 | 84.05 |
| | AVD (arXiv 2026) | 4 | 27s | 84.19 | 82.07 | 83.89 |
| | **CoDMD (Ours)** | **4** | **27s** | **85.55** | **82.12** | **84.87** |

### Ablation Study
Ablations on Wan2.1-T2V-1.3B isolate each relational loss component, compare against direct feature-matching variants, and evaluate hyper-parameter sensitivity.

| Config | Dynamic ↑ | Quality ↑ | Semantic ↑ | Total ↑ | Note |
|:---|:---:|:---:|:---:|:---:|:---|
| DMD Baseline ($\lambda=0$) | 71.1 | 84.5 | 78.8 | 83.4 | Suffers from motion collapse and flat dynamics |
| DMD + $\mathcal{L}_{\text{rel}}^{\text{batch}}$ | 83.1 | 85.1 | 79.4 | 84.0 | Improves inter-sample diversity across all metrics |
| DMD + $\mathcal{L}_{\text{rel}}^{\text{frame}}$ | 93.3 | 85.0 | 76.8 | 83.9 | Drastically boosts motion but sacrifices prompt alignment |
| **CoDMD (Full)** | **86.1** | **85.5** | **80.3** | **84.5** | **Dual granularities complement each other optimally** |
| Direct Matching ($\mathcal{L}_{\text{rel}}^{\text{direct}}$) | 88.6 | 84.7 | 79.0 | 83.8 | Omits real-fake residual, leading to weak supervision |

Sensitivity analysis over $\lambda = \lambda_{\text{batch}} = \lambda_{\text{frame}} \in [0, 1.0]$ demonstrates stability: $\lambda=0.1$ yields the highest total score (84.46), and $\lambda=0.2$ achieves peak semantic score (80.42). Performance drops at $\lambda=1.0$ (82.70) when the relational term overpowers the coordinate-wise DMD signal.

### Key Findings
- **Granular Complementarity**: The batch-level loss maintains inter-sample variance and semantic richness, whereas the frame-level loss prevents temporal collapse. Using frame-level matching alone triggers excessive motion that deviates from prompt instructions (-2.0 on semantics), whereas combining both strikes an ideal balance.
- **Sustained Dynamics During Training**: While standard DMD undergoes severe collapse in dynamic degree during training iterations (falling to ~71), CoDMD stably maintains high dynamic scores (>86) across the entire training regime.
- **Largest Per-Attribute Gains**: In the 16-attribute VBench breakdown, CoDMD displays dramatic gains over DMD in Dynamic Degree (+15.0), Color (+2.8), and Multiple Objects (+3.7).
- **Strong Blind User Preference**: In a blind A/B user study involving 25 participants, CoDMD achieves an 81.8% win rate over DMD, a 74.4% win rate over rCM, and reaches 51.3% preference against the full 50-step teacher model.

## Highlights & Insights
- **Copula Formalism for Diffusion Distillation**: By grounding the mode collapse of score distillation in Sklar's theorem, this work cleanly identifies the root cause of motion and layout failures as missing copula supervision.
- **Zero-Parameter and Zero-Inference Overhead**: By recycling the teacher and fake denoiser score outputs that are already calculated in the backward graph of DMD, CoDMD achieves rich structural regularization without extra discriminator networks or latent trajectory storage.
- **Rigorous Gradient Equivalence**: The first-order Taylor expansion proves that the Softmax-KL surrogate produces an adaptive PSD-preconditioned projection of the relational score residual $\mathbf{S}_{\text{real}} - \mathbf{S}_{\text{fake}}$, preserving the core "update only when critic and teacher disagree" property of score distillation.

## Limitations & Future Work
- **Trade-off on High-Static Attributes**: CoDMD trades off a slight degree of background stability (94.23 vs. 96.29) and temporal flickering (98.26 vs. 99.05) compared to the slow 50-step teacher, reflecting the natural tension between dynamic richness and pixel-level steadiness in few-step regimes.
- **Absence of Local Spatial Patches**: Cosine similarity is currently computed after global spatial pooling; local spatial patches and cross-attention tokens are not explicitly matched in the copula matrices.
- **Future Directions**: Extending copula-aware relational distillation to spatial patch-level representations and autoregressive long-video generation models to prevent accumulated temporal drift.

## Related Work & Insights
- **vs. DMD / DMD2**: DMD2 stabilizes single-image distillation via auxiliary GAN losses and two-stage schedules. CoDMD demonstrates that in video generation, explicitly regularizing relational copula geometry suffices to cure mode collapse without training unstable discriminators.
- **vs. Consistency Models (rCM / sCM)**: Consistency models enforce self-consistency along ODE trajectories, frequently suffering from hand distortions or broken geometries under 4 steps. CoDMD matches terminal distributions directly with copula constraints, yielding superior motion and visual fidelity.
- **vs. Relational Knowledge Distillation (RKD)**: Traditional RKD operates on feed-forward feature representations using Euclidean distance matching. CoDMD lifts relational distillation to the dynamic triplet score field of generative diffusion models with theoretical gradient alignment.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates video diffusion distillation through Sklar's copula theorem and develops an elegant score-reusing surrogate.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated on 1.3B and 14B foundation models across 16 VBench metrics, training dynamic curves, ablations, and user studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical proofs (Propositions 1-3 and first-order softmax Jacobian derivation) paired with intuitive explanations.
- Value: ⭐⭐⭐⭐⭐ Delivers an efficient, practical, and highly robust 25× speed-up recipe for deploying state-of-the-art text-to-video models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Transition Matching Distillation for Fast Video Generation](../../CVPR2026/video_generation/transition_matching_distillation_for_fast_video_generation.md)
- [\[ECCV 2026\] Salt: Self-Consistent Distribution Matching with Cache-Aware Training for Fast Video Generation](https://en.papernotes.org/ECCV2026/video_generation/salt_self-consistent_distribution_matching_with_cache-aware_training_for_fast_vi/)
- [\[NeurIPS 2026\] Beyond Distribution Matching: Self-Supervised Representation Forcing for Few-Step Video Diffusion](https://en.papernotes.org/NeurIPS2026/video_generation/beyond_distribution_matching_self_supervised_representation_forcing_for_few_step/)
- [\[NeurIPS 2026\] Beyond Distribution Matching: Self-Supervised Representation Forcing for Few-Step Video Generation](https://en.papernotes.org/NeurIPS2026/video_generation/beyond_distribution_matching_self-supervised_representation_forcing_for_few-step/)
- [\[ICCV 2025\] Adversarial Distribution Matching for Diffusion Distillation Towards Efficient Image and Video Synthesis](../../ICCV2025/video_generation/adversarial_distribution_matching_for_diffusion_distillation_towards_efficient_image_and_video_synthesis.md)

</div>

<!-- RELATED:END -->
