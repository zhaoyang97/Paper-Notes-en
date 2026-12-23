---
title: >-
  [Paper Note] UniBioTransfer: A Unified Framework for Multiple Biometrics Transfer
description: >-
  [ICLR 2027][Image Generation][DeepFace Generation] UniBioTransfer unifies face, motion, hair, and head transfer in one diffusion model via swapping-based attribute corruption, structure-aware BioMoE, and two-stage adaptive-rank training.
tags:
  - ICLR 2027
  - Image Generation
  - DeepFace Generation
  - Biometrics Transfer
  - Mixture of Experts
date: 2026-12-19
content_hash: 3bcabdcb86ea9c28
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer/) for clean math rendering, diagrams, and cross-venue search.

# UniBioTransfer: A Unified Framework for Multiple Biometrics Transfer

**Conference**: ICLR 2027  
**arXiv**: [2603.19637](https://arxiv.org/abs/2603.19637)  
**OpenReview**: [https://openreview.net/forum?id=CSvwscsOjR](https://openreview.net/forum?id=CSvwscsOjR)  
**Paper**: [Project Page](https://scy639.github.io/UniBioTransfer.github.io/)  
**Area**: Image Generation  
**Keywords**: DeepFace generation, biometrics transfer, mixture-of-experts, diffusion model, unified multi-task generation  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer/](https://en.papernotes.org/ICLR2027/image_generation/unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer/)  

## TL;DR
UniBioTransfer is the first unified diffusion framework to handle face swapping, motion reenactment, hair transfer, and full-head transfer within a single model, combining swapping-based attribute corruption, a landmark-guided BioMoE layer, and two-stage SVD-rank training to surpass both unified and specialized baselines while adapting to fine-grained part and compositional transfers with under 20% data and 10% training cost.

## Background & Motivation
DeepFace generation transfers biometric attributes within the head region from a reference image onto a target image, spanning high-level full-head swapping, mid-level face swapping, motion transfer (face reenactment), and hair transfer, as well as low-level facial parts and accessories. Existing solutions remain fragmented across single-task models—such as CanonSwap for face swapping, StableHair and HairFusion for hair transfer, HunyuanPortrait for reenactment, and GHOST2.0 for head swapping—while multi-task frameworks like REFace still require separate retraining per task. Early unified models such as Face-Adapter and RigFace only merge face swapping and reenactment because their reliance on 3DMM priors cannot accommodate large structural deformations outside the facial contour.

Unifying these heterogeneous biometric tasks in one checkpoint hits two fundamental roadblocks at the data and optimization levels. On the data side, paired cross-identity ground truth does not exist, forcing self-reconstruction training from a single identity. Masking works for spatially static attributes like facial identity, yet for shape-varying attributes such as hair or the whole head, the mask silhouette leaks ground-truth geometry and causes the model to cheat via inpainting rather than true geometric transfer. On the modeling side, task objectives pull shared parameters in opposite directions: face transfer demands faithful identity preservation at the facial center, motion transfer alters pose and expression while keeping target appearance, and hair or head transfer requires structural adaptation along outer boundaries, creating severe gradient interference under naive parameter sharing.

The authors observe that all biometric transfers share a common extract-and-blend paradigm over the head region, and that general-purpose image editors like Qwen-Image-Edit—despite failing at multi-image reference transfer—are already capable of producing diverse single-image attribute edits. **Core idea: replace naive masking with swapping-based corruption for spatially dynamic attributes to eliminate silhouette leakage, augment a dense pretrained diffusion backbone with a landmark-guided three-expert BioMoE, and decouple multi-task optimization via task-isolated pretraining followed by residual-SVD adaptive-rank joint fine-tuning.**

## Method

### Overall Architecture
UniBioTransfer casts every biometric transfer task as extracting an attribute set $X$ from a reference image $I_{\text{ref}}$ and merging it with preserved attributes $Y$ from a target image $I_{\text{tgt}}$ to produce $I_{\text{out}} = X_{\text{ref}} \cup Y_{\text{tgt}}$. Built on Stable Diffusion v1.5, the pipeline first removes irrelevant regions from both images using SegNeXt-FaceParser semantic masks. Semantic embeddings from CLIP and identity embeddings from ArcFace (when $I_{\text{ref}}$ supplies identity) are projected by task-specific MLPs into cross-attention tokens, while MediaPipe 3D facial landmarks from the driving and identity images are blended by aligning vertical nose-to-mouth/eye proportions and inter-pupil distance before projecting to 2D motion cues. The masked target is encoded into a VAE latent concatenated with noise as input to the main UNet, whereas the masked reference passes through only the first half of a Reference-UNet (refNet) for efficiency, injecting reference tokens into the main UNet via cross-attention before iterative denoising and VAE decoding yield a 512×512 image.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Ground Truth & Paired Inputs<br/>Target Image + Reference Image"] --> B["Unified Attribute Corruption & Filtering<br/>Static Masking/Aug + Swapping Corruption"]
    B --> C["Conditioning & Feature Extraction<br/>CLIP/ArcFace + Blended Landmarks + Half refNet"]
    C --> D["Structure-Aware BioMoE Main UNet<br/>Global FFN + Routed Experts + Task LoRA"]
    D --> E["Two-Stage Adaptive-Rank Training<br/>Isolated Pretraining -> Residual SVD Joint Tuning"]
    E --> F["VAE Decoding (512x512)<br/>Fast Adaptation to Parts & Compositions"]
```

### Key Designs

**1. Unified Attribute Corruption & Filtering: breaking silhouette leakage via swapping-based corruption**

Standard self-reconstruction collapses on shape-varying tasks because masking a hairstyle leaves its exact contour visible in the target image. UniBioTransfer formulates training-pair construction from a ground-truth image $I_{\text{gt}}$ as corrupting transferred attributes to build $I'_{\text{tgt}}$ and corrupting preserved attributes to build $I'_{\text{ref}}$, splitting attributes into two categories. For relatively static attributes whose locations stay fixed, structural regions (face, eyes, nose, lips) use standard masking to strip texture and color, while non-structural attributes (skin tone) use lighting and color augmentation. For spatially dynamic attributes where geometry itself must transfer (hair, hats, glasses, full head), the authors introduce Swapping-Based Corruption.

Instead of masking out dynamic regions, an off-the-shelf generative model—either the general single-image instruction editor Qwen-Image-Edit or, for speed on hair and head tasks, StableHair—replaces the attribute in $I_{\text{gt}}$ with an arbitrary novel shape and color. Because the generator only needs to produce diverse plausible variations rather than accurate reference transfer, low-fidelity pairs where non-target regions drift are discarded using percentile thresholds on background SSIM, face identity similarity, pose L2 distance, and expression L2 distance (e.g., keeping the intersection of top 80% on face/pose/expression and top 50% on background SSIM for hair transfer). This design also enables self-evolution: once an initial unified model trained on StableHair-corrupted data outperforms StableHair itself, using the initial model to synthesize cleaner training pairs further boosts background preservation.

**2. Structure-Aware BioMoE: lightweight three-expert specialization over a dense diffusion backbone**

Naively sharing all UNet parameters across heterogeneous biometric tasks causes severe gradient clashes, whereas training an all-routed sparse MoE from scratch or duplicating full FFNs per task is memory-prohibitive on top of Stable Diffusion. BioMoE keeps the single pretrained FFN in each UNet transformer block as a Global Expert $f_{\mathrm{gl}}$ to preserve common extract-and-blend knowledge, and runs two lightweight branches in parallel: a shared pool of $E=8$ Routed Experts $f_{\mathrm{rt}}^{(i)}$ whose hidden width is shrunk by $F=16$, and a Task-Specific Expert $f_{\mathrm{sp}}^{(j)}$ implemented as a low-rank adaptation (LoRA) FFN per task. Self-attention Q, K, V, and output projections are likewise made task-specific so features are differentiated before entering BioMoE. For token $x$ under task $j$, the layer computes:

$$f(x) = f_{\mathrm{gl}}(x) + \sum_{i=1}^{E} \mathcal{G}^{(j)}_{i}(x) \cdot f_{\mathrm{rt}}^{(i)}(x) + f_{\mathrm{sp}}^{(j)}(x)$$

Rather than routing on token embeddings alone, each task uses a single-layer MLP Structure-Aware Router $R^{(j)}$ conditioned on the concatenation of the token feature $x$, the pooled sequence feature $\operatorname{pool}(X)$, and explicit spatial offsets $\mathcal{S}(x) = \operatorname{concat}(u_1 - u_x, v_1 - v_x, \dots, u_M - u_x, v_M - v_x)$ relative to $M$ facial landmarks, with Gaussian exploration noise $\epsilon$ during training and $\operatorname{top}_K$ selection. Exposing landmark-relative coordinates allows routed experts to specialize by anatomy—for example, dedicating specific experts to the forehead or neck-blending boundary—so identity-critical facial centers and geometry-heavy peripheries do not compete for the same capacity.

**3. Two-Stage Adaptive-Rank Training: isolated pretraining and residual-SVD rank allocation**

Jointly training BioMoE from step zero exposes the large shared Global Expert to immediate cross-task gradient conflicts and leaves no principled way to size each task-specific LoRA rank across layers. UniBioTransfer therefore splits optimization into two stages. In Stage I (Task-Specific Pre-training), routed experts are disabled and each of the $N=4$ core tasks trains its own standard FFN with isolated gradients for 100K steps, yielding well-converged per-task weights $\{W_j\}_{j=1}^N$ that reflect long-term task demands.

Before Stage II (Task-Unified Fine-tuning), the Global Expert is initialized by averaging the Stage-I FFNs, $W_{\mathrm{gl}} = \frac{1}{N}\sum_{j=1}^N W_j$, and each task-specific expert is initialized to capture its residual $(W_j - W_{\mathrm{gl}})$. Instead of noisy short-term gradient heuristics, Result-Based Adaptive LoRA Rank Allocation runs SVD on each residual matrix and selects the smallest rank $r_j$ whose top singular values account for a unified energy threshold $\tau = 0.2$ (20% of squared singular-value energy), initializing the LoRA factors from that rank-$r_j$ reconstruction. Tasks that diverge most from the shared consensus automatically receive larger capacity—for instance, in the first middle-block MoE-FFN, motion transfer receives rank 112 while face, hair, and head transfer each stay below 50. Randomly initialized routed experts and routers are then added for 120K steps of synchronous four-task fine-tuning. Adapting to new low-level tasks copies the parent task's specific modules for lightweight fine-tuning, while compositional tasks inherit two parent experts balanced by a new router.

### Loss & Training
The training objective combines the standard latent-space DDPM noise-prediction loss with image-space perceptual and identity losses computed on a 4-step DDIM reconstruction $\hat{I}$:

$$\mathcal{L} = \mathcal{L}_{\text{diff}} + \lambda_{\text{perceptual}}\mathcal{L}_{\text{perceptual}}(I_{\text{gt}}, \hat{I}) + \lambda_{\text{id}}\mathcal{L}_{\text{id}}(I_{\text{gt}}, \hat{I})$$

Because backpropagating through 4 DDIM steps multiplies memory and runtime, training follows a two-sub-stage schedule: $\lambda_{\text{perceptual}} = \lambda_{\text{id}} = 0$ for the vast majority of steps to converge structure quickly, followed by a few fine-tuning epochs with image-space losses enabled to sharpen textures and identity fidelity. Training runs on 4 NVIDIA A40 GPUs for roughly 8.5 days (one task per GPU, batch size 1).

## Key Experimental Results
Evaluation follows the REFace protocol on 987 FFHQ pairs (excluding 13 pairs where baseline face detectors fail), supplemented by complex-scene benchmarks of 333 pairs each from AffectNet (exaggerated expressions), EFHQ (extreme poses), and ROF (occlusions).

### Main Results
Comparison across all four mid- and high-level tasks against multi-task, unified, and task-specific SOTA baselines (UniBioTransfer solves all four tasks with a single trained checkpoint):

| Method | Category | Face ID sim ↑ | Face pose ↓ | Hair CLIP ↓ | Hair non-hair SSIM ↑ | Motion ID sim ↑ | Motion pose ↓ | Head CLIP ↓ | Head ID sim ↑ | Head pose ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| REFace (WACV 25) | Multi-Task (retrain) | 0.631 | 3.75 | - | - | - | - | 0.639 | 0.540 | 5.43 |
| Face-Adapter (ECCV 24) | Unified | 0.519 | 4.91 | - | - | 0.503 | **6.89** | - | - | - |
| RigFace (arXiv 25) | Unified | 0.357 | 5.46 | - | - | 0.413 | 9.33 | - | - | - |
| CanonSwap (ICCV 25) | Task-Specific (Face) | 0.551 | **2.92** | - | - | - | - | - | - | - |
| Stable-Hair (AAAI 25) | Task-Specific (Hair) | - | - | 0.468 | 0.87 | - | - | - | - | - |
| HairFusion (AAAI 25) | Task-Specific (Hair) | - | - | 0.478 | 0.80 | - | - | - | - | - |
| HunyuanPortrait (CVPR 25) | Task-Specific (Motion) | - | - | - | - | 0.580 | 9.22 | - | - | - |
| GHOST2.0 (arXiv 25) | Task-Specific (Head) | - | - | - | - | - | - | 0.618 | 0.461 | 5.78 |
| **UniBioTransfer (Ours)** | **Unified** | **0.637** | 3.63 | **0.421** | **0.91** | **0.602** | 7.09 | **0.460** | **0.545** | **5.28** |

On low-level facial-part swapping (fine-tuned from the unified model with <20% data and <10% training cost), UniBioTransfer outperforms both the specialized FuseAnyPart and a from-scratch baseline trained at ~2× cost:

| Method | Eye CLIP L2 ↓ | Eye expr L2 ↓ | Eye SSIM ↑ | Nose CLIP L2 ↓ | Nose expr L2 ↓ | Nose SSIM ↑ | Lip CLIP L2 ↓ | Lip expr L2 ↓ | Lip SSIM ↑ |
|---|---|---|---|---|---|---|---|---|---|
| FuseAnyPart (NeurIPS 24) | 0.449 | 0.798 | 0.898 | 0.332 | 0.802 | 0.898 | **0.372** | 0.794 | 0.902 |
| Ours (w/o Uni., ~2× cost) | 0.471 | 0.697 | 0.889 | 0.337 | 0.672 | 0.859 | 0.384 | 1.009 | 0.867 |
| **Ours (Unified Pretrained)** | **0.427** | **0.599** | **0.927** | **0.327** | **0.532** | **0.937** | 0.378 | **0.579** | **0.937** |

### Ablation Study
Ablations across model architecture, training strategy, and data corruption (reporting each task's primary metric: Face ID sim ↑, Hair CLIP dist ↓, Motion pose dist ↓, Head CLIP dist ↓):

| Config | Face ID sim ↑ | Hair CLIP ↓ | Motion pose ↓ | Head CLIP ↓ | Note |
|---|---|---|---|---|---|
| **Full model (Ours)** | **0.637** | **0.421** | **7.09** | **0.460** | BioMoE + Two-Stage Training + Swapping Corruption |
| w/o BioMoE (Naive Sharing) | 0.478 | 0.474 | 9.74 | 0.574 | severe cross-task conflict degrades all four tasks |
| w/o BioMoE (Task-Specific) | 0.622 | 0.428 | 7.14 | 0.465 | unified model slightly outperforms four separate models |
| w/o Structure-Aware Routing | 0.634 | 0.423 | 7.13 | 0.469 | token-only routing hurts head and motion accuracy |
| w/o Two-Stage Training | 0.507 | 0.443 | 8.33 | 0.491 | single-stage joint training drops face ID by 0.130 |
| w/o Result-based Rank (Grad.) | 0.634 | 0.433 | 7.35 | 0.464 | gradient-based rank allocation degrades hair and motion |
| Uniform Rank | 0.636 | 0.419 | 10.13 | 0.460 | motion pose dist spikes from 7.09 to 10.13 |
| w/o Swapping-Based Corruption | - | 0.492 | - | 0.555 | reverting to simple masking hurts hair and head CLIP dist |

### Key Findings
- **BioMoE and two-stage training are both indispensable**: Replacing BioMoE with naive parameter sharing drops face ID similarity from 0.637 to 0.478 and worsens motion pose distance from 7.09 to 9.74. Even with BioMoE intact, skipping Stage-I isolated pretraining drops face ID similarity to 0.507, confirming that consensus initialization prevents early gradient clashes inside the shared global expert.
- **Adaptive SVD rank allocation protects outlier tasks**: Under uniform LoRA ranks, face, hair, and head transfer barely move, yet motion transfer pose distance deteriorates sharply to 10.13. Because motion transfer drives pose and expression while retaining target appearance—unlike the other three appearance-transfer tasks—its weights diverge farthest from the global average; SVD energy allocation automatically grants it higher rank (112 vs. <50 in the first middle-block layer).
- **Self-evolution via bootstrapping**: Trained on StableHair-synthesized and filtered pairs, the initial model already raises hair-transfer non-hair SSIM from 0.87 (StableHair) to 0.91. Regenerating training data with this initial model produces an evolved checkpoint reaching 0.94 non-hair SSIM and 0.419 CLIP distance, validating the weak-generator-plus-filtering bootstrap loop.
- **Robustness and efficiency**: Across exaggerated expressions (AffectNet), extreme poses (EFHQ), and occlusions (ROF), UniBioTransfer maintains the best overall metrics against specialized and multi-task baselines. Peak CUDA memory is 14.5 GB with 15 s/image inference—competitive among unified models (Face-Adapter: 6.8 GB / 3 s; RigFace: 21.9 GB / 18 s) and far faster than HunyuanPortrait (103 s) or test-time-optimized StyleGAN methods like Barbershop (≥4 min).

## Highlights & Insights
- **Repurposing imperfect editors as corruption generators**: General multi-image editing with Qwen-Image-Edit fails on reference biometric transfer (0.442 face ID sim, 17.13 reenactment pose dist), yet its single-image instruction editing is more than sufficient to destroy ground-truth geometry for target corruption when paired with automatic metric filtering. This pattern transfers directly to other unpaired spatial editing tasks such as virtual try-on or object replacement.
- **Parameter-efficient MoE retrofitting for dense diffusion backbones**: Combining one preserved dense FFN with eight 1/16-width routed experts and per-task residual LoRAs avoids both from-scratch MoE pretraining and prohibitive memory growth. Conditioning the router on landmark-relative coordinates is an equally clean trick that can generalize to human-body animation or hand synthesis wherever structural keypoints exist.
- **Result-based SVD rank allocation**: Sizing LoRA ranks from the singular-value energy of Stage-I weight residuals $(W_j - W_{\mathrm{gl}})$ avoids noisy gradient heuristics and yields an analytical initialization in one pass, offering a practical blueprint for multi-task LoRA merging and continual adaptation.

## Limitations & Future Work
- **Backbone capacity and demographic bias (author-acknowledged)**: Constrained by compute, experiments are limited to Stable Diffusion v1.5 rather than newer DiT backbones such as FLUX; the authors also note suboptimal performance on certain ethnic groups, particularly Asian faces, due to training dataset skew.
- **Training budget and inference latency**: Stage-I still requires 100K isolated steps per primary task before 120K joint steps (~8.5 days on 4×A40), and 15 s per image lags real-time specialized models like CanonSwap and GHOST2.0 (<1 s), pointing toward distillation or few-step samplers as natural next steps.
- **Upstream detector reliance and temporal consistency**: Preprocessing depends on SegNeXt-FaceParser and MediaPipe landmarks, which can fail under severe occlusion or stylized portraits; extending the single-frame pipeline to temporally coherent video biometric transfer remains open.

## Related Work & Insights
- **vs REFace (WACV 25)**: Both build on SD v1.5 with self-reconstruction, but REFace relies on mask shuffling and separate retraining per task without handling hair transfer; UniBioTransfer handles all four tasks in one training cycle and reduces head-transfer CLIP distance from 0.639 to 0.460.
- **vs Face-Adapter (ECCV 24) / RigFace (arXiv 25)**: These unified baselines only cover face swapping and reenactment and are bounded by 3DMM priors that cannot deform hair or full heads; UniBioTransfer removes the 3DMM bottleneck and substantially improves face ID similarity (0.637 vs. 0.519 / 0.357) and motion ID similarity (0.602 vs. 0.503 / 0.413), trading only a slight margin in motion pose distance against Face-Adapter (7.09 vs. 6.89).
- **vs StableHair / HairFusion (AAAI 25)**: Dedicated hair-transfer methods depend on error-prone bald converters or aggressive masks that distort backgrounds; UniBioTransfer even leverages StableHair as a corruption source and surpasses both on hair CLIP distance (0.421 vs. 0.468 / 0.478) and non-hair SSIM (0.91 vs. 0.87 / 0.80).

## Rating
- Novelty: ⭐⭐⭐⭐☆ Turning single-image editors into dynamic attribute corruptors and pairing landmark-aware BioMoE with residual-SVD rank allocation address the core bottlenecks cleanly.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across high/mid/low-level and compositional tasks, three hard-case benchmarks, efficiency, self-evolution, and comprehensive ablations.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem decomposition with cohesive data and architecture narratives and transparent appendix details (minor table cross-reference typos in the main text).
- Value: ⭐⭐⭐⭐☆ First unified framework spanning shape-varying biometric transfers, with broadly transferable ideas for unpaired data bootstrapping and MoE adaptation of dense diffusion models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] A Unified Reasoning Framework for World Knowledge-Aligned Image Generation and Editing](a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e.md)
- [\[ICML 2026\] A Unified Framework for Diffusion Model Unlearning with f-Divergence](../../ICML2026/image_generation/a_unified_framework_for_diffusion_model_unlearning_with_f-divergence.md)
- [\[CVPR 2025\] SVFR: A Unified Framework for Generalized Video Face Restoration](../../CVPR2025/image_generation/svfr_a_unified_framework_for_generalized_video_face_restoration.md)
- [\[ICCV 2025\] A Unified Framework for Motion Reasoning and Generation in Human Interaction](../../ICCV2025/image_generation/a_unified_framework_for_motion_reasoning_and_generation_in_human_interaction.md)
- [\[ACL 2025\] A Unified Agentic Framework for Evaluating Conditional Image Generation](../../ACL2025/image_generation/a_unified_agentic_framework_for_evaluating_conditional_image_generation.md)

</div>

<!-- RELATED:END -->
