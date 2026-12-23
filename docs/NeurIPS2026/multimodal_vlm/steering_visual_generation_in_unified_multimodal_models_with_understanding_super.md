---
title: >-
  [Paper Note] Steering Visual Generation in Unified Multimodal Models with Understanding Supervision
description: >-
  [NeurIPS 2026][Multimodal VLM][Unified Multimodal Models] To address the decoupled representations and weak semantic supervision in unified multimodal models, Tsinghua and Kuaishou propose UNO (Understanding-Oriented Post-Training). By freezing the understanding expert and conditioning it on intermediate noised generative representations, UNO introduces non-token-aligned captioning and MetaQuery-based visual feature regression, steering generation with understanding gradients.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Unified Multimodal Models"
  - "Visual Generation Steering"
  - "Understanding Supervision"
  - "Post-Training"
date: 2026-10-30
content_hash: 994a5523ce2eb21e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super/) for clean math rendering, diagrams, and cross-venue search.

# Steering Visual Generation in Unified Multimodal Models with Understanding Supervision

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05781](https://arxiv.org/abs/2605.05781)  
**OpenReview**: [https://openreview.net/forum?id=3K0MBUbZGh](https://openreview.net/forum?id=3K0MBUbZGh)  
**Code**: [https://lzy-tony.github.io/uno](https://lzy-tony.github.io/uno)  
**Area**: Multimodal VLM  
**Keywords**: Unified Multimodal Models, Visual Generation, Understanding Supervision, Post-Training, Representation Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super/)  

## TL;DR
Tsinghua University and Kuaishou propose Understanding-Oriented Post-Training (UNO), a lightweight framework that freezes the understanding expert to provide dual supervision—via linguistic recaptioning and MetaQuery-based dense visual feature regression—over intermediate noised representations, substantially boosting image generation and editing quality with zero inference overhead.

## Background & Motivation
Unified Multimodal Models (UMMs) aim to integrate language comprehension, visual understanding, and visual generation within a unified foundation framework, enabling arbitrary any-to-any multimodal interaction and composite reasoning. However, in leading architectures (such as BAGEL, Janus, and MoT-based systems), practitioners have widely adopted decoupled representation paradigms—employing distinct visual encoders, separated FFNs, or entirely disjoint Transformer parameter pathways—to maintain strong specialized task performance and avoid optimization conflicts between high-level semantic abstraction and low-level pixel reconstruction.

While effectively mitigating negative task interference, this decoupled design introduces a fundamentally unidirectional information flow: the generation expert merely receives conditioning features encoded by the understanding expert, while its internal representation space is trained solely via low-level flow-matching or mean squared error objectives. These low-level reconstruction objectives provide relatively weak supervision for structuring the generative latent manifold, causing generation experts to struggle with complex prompt instruction following, attribute binding, and compositional spatial relationships despite the model's strong perceptual capabilities.

The rich semantic knowledge internalized within the understanding expert remains vastly under-exploited during generative training. **Core idea: introduce Understanding-Oriented Post-Training (UNO), treating understanding not merely as an isolated task or input conditioner, but as a direct supervisory signal to steer generative representations—by feeding intermediate noised latent representations from the generation expert into a frozen understanding expert, backpropagating gradients from both language recaptioning and MetaQuery-based visual feature regression.**

## Method

### Overall Architecture
UNO operates as an efficient post-training pipeline that retains the original inference architecture and parameters without any added runtime cost. During training, the generation expert receives conditional text prompts and processes noised image latents under standard flow-matching objectives. Concurrently, the intermediate noised visual representations $V_{\text{gen}}$ at various diffusion timesteps are extracted and fed as conditional inputs into the frozen understanding expert. The understanding expert executes two complementary proxy tasks, backpropagating semantic gradients directly into the generation Transformer blocks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Conditions & Noised Image<br/>Text Prompt + Latent States"] --> B["Generation Expert<br/>Flow Matching Denoising"]
    B --> C["Intermediate Noised Visual Features<br/>V_gen"]
    C --> D["Frozen Understanding Expert<br/>Conditioned on Noised Representations"]
    D --> E["Language Supervision<br/>Recaptioning Autoregressive Loss"]
    D --> F["Visual Understanding Supervision<br/>MetaQuery Cosine Feature Regression"]
    E --> G["Dual Gradient Backpropagation<br/>Steering Generation Expert Weights"]
    F --> G
```

### Key Designs

**1. Language Supervision and Recaptioning Anti-Leakage Mechanism: Enforcing High-Level Semantic Abstraction**

To resolve semantic degradation and attribute detachment in generation representations, UNO establishes a backward channel into the generative pathway. The frozen understanding expert takes the generation expert's intermediate noised hidden representations $V_{\text{gen}}$ as input tokens and autoregressively generates descriptive text tokens. Because the understanding expert's weights remain strictly frozen, the language modeling loss forces the generation expert to adapt its representations so that high-level conceptual semantics can be reliably decoded even under heavy Gaussian noise.

A significant risk in this setup is shortcut information leakage: when supervising with the original conditioning prompt, the high capacity of visual representations allows the generator to "steganographically" embed prompt tokens, resulting in artificially low loss without genuine semantic grounding. To prevent this shortcut, UNO enforces a specialized attention mask that blocks visibility of condition prompts to supervision tokens, and introduces semantic data augmentation: target images are recaptioned using an independent VLM (e.g., Qwen2.5-VL) to yield lexically distinct, descriptive sentences, forcing the model to extract visual semantics from $V_{\text{gen}}$:
$$\mathcal{L}_{\text{language}} = -\sum_{i=1}^{L} \log p(\mathbf{z}_i \mid \mathbf{z}_{<i}, \mathbf{V}_{\text{gen}})$$
where $\mathbf{z}$ represents the recaptioned supervision tokens.

**2. MetaQuery-Based Dense Visual Understanding Supervision: Compensating for 2D Spatial Structure Gaps**

While linguistic supervision delivers high-level categorical semantics, natural language text has low information density and frequently omits fine-grained geometric topology, layout constraints, and low-level textures. To infuse dense 2D spatial priors into generative representations, UNO adopts the MetaQuery mechanism. Because standard language decoders output discrete vocabulary logits rather than continuous spatial feature maps, UNO inserts 256 learnable MetaQuery tokens.

These MetaQueries interact with the noised visual representations within the understanding expert. The resulting hidden states $\mathbf{h}_j$ are trained to regress dense visual features $\mathbf{v}_j$ extracted from the uncorrupted target image using the model's native frozen visual encoder (SigLIP 2) via cosine similarity:
$$\mathcal{L}_{\text{vision}} = -\sum_{j=1}^{N} \text{sim}(\mathbf{v}_j, \mathbf{h}_j)$$
where $\text{sim}(\cdot, \cdot)$ denotes cosine similarity and $N=256$. Ablation studies confirm that a direct identity mapping matches the performance of heavier ViT/DiT connectors, providing lightweight structural regularization that anchors spatial layout early in the diffusion trajectory.

**3. Sequence-Packed Joint Multi-Task Training and Complementary Gradient Dynamics**

To maintain high data throughput and prevent catastrophic forgetting, UNO concatenates condition prompts, generative image latents, recaption tokens, and MetaQuery tokens into a unified packed sequence per sample. A customized 2D attention mask isolates non-causal interactions between condition prompts and supervision targets.

Gradient direction analysis across network layers indicates that gradients from the understanding proxy objectives are largely orthogonal to those from the flow-matching objective (with several layers exhibiting positive alignment). This confirms that understanding supervision does not disrupt pixel-level flow trajectories, acting instead as a complementary regularizer that pulls noised representations toward semantically coherent manifolds.

### Loss & Training
UNO jointly optimizes three complementary objectives during post-training:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{mse}} + \lambda_1 \mathcal{L}_{\text{language}} + \lambda_2 \mathcal{L}_{\text{vision}}$$
where $\mathcal{L}_{\text{mse}}$ is the velocity flow-matching loss, with balancing weights $\lambda_1 = 0.1$ and $\lambda_2 = 0.2$. Post-training runs on BAGEL-7B for 5K iterations using the AdamW optimizer with a learning rate of 0.0001, employing cosine decay (for generation) or constant schedule (for editing), and an EMA decay of 0.9999. The understanding expert and target vision encoder remain frozen, updating only the generation expert Transformer and the 256 MetaQueries.

## Key Experimental Results

### Main Results
Quantitative evaluations across text-to-image (T2I) benchmarks GenEval2, DPG-Bench, and the fine-grained UniGenBench++ are summarized below:

| Benchmark / Dataset | Metric | BAGEL + UNO (Ours) | BAGEL (Baseline) | Gain |
|---|---|---|---|---|
| GenEval2 (with CoT) | Overall Score | 75.1 | 71.7 | +3.4 |
| DPG-Bench | Overall Alignment | 86.12 | 84.03 | +2.09 |
| UniGenBench++ | Overall (Ovr.) | 65.03 | 61.53 | +3.50 |
| UniGenBench++ | Attribute | 72.86 | 67.74 | +5.12 |
| UniGenBench++ | Action | 67.49 | 61.98 | +5.51 |
| UniGenBench++ | Relationship | 75.25 | 70.69 | +4.56 |
| UniGenBench++ | Compound | 64.82 | 58.12 | +6.70 |
| UniGenBench++ | Layout | 80.78 | 76.49 | +4.29 |

Quantitative image editing performance on GEdit-Bench-EN and GEdit-Bench-CN evaluated by GPT-4.1 (reporting semantic consistency G_SC, perceptual quality G_PQ, and overall score G_O):

| Dataset | Core Metrics | BAGEL + UNO (Ours) | BAGEL (Baseline) | Step1X-Edit | OmniGen2 |
|---|---|---|---|---|---|
| GEdit-Bench-EN | G_SC / G_PQ / G_O | **7.76** / **7.54** / **7.17** | 7.36 / 6.83 / 6.52 | 7.09 / 6.76 / 6.70 | 7.16 / 6.77 / 6.41 |
| GEdit-Bench-CN | G_SC / G_PQ / G_O | **7.80** / **7.54** / **7.20** | 7.34 / 6.85 / 6.50 | 7.20 / 6.87 / 6.86 | - / - / - |

### Ablation Study
Ablation analysis on supervision objectives, anti-leakage augmentation, and expert freezing:

| Training Configuration / Ablation | GenEval2 | DPG-Bench | UniGenBench++ | Note |
|---|---|---|---|---|
| BAGEL Baseline | 71.7 | 84.03 | 61.53 | Pretrained base model without post-training |
| w/ SFT (Flow Matching only) | 73.6 | 84.91 | 63.02 | Pure generation fine-tuning on identical data |
| w/ RecA (Reconstruction Alignment) | 74.3 | 85.37 | 64.12 | Existing representation reconstruction baseline |
| w/ Language (Recaptioning only) | 74.6 | 85.69 | 64.38 | Solely adds linguistic understanding supervision |
| w/ Visual Und. (MetaQuery only) | 74.0 | 85.31 | 63.60 | Solely adds dense visual feature regression |
| **Full Model (UNO Joint Dual Supervision)** | **75.1** | **86.12** | **65.03** | Best combination of complementary objectives |
| - w/o Semantic Recaptioning (Original Prompt) | 74.1 | 85.26 | 64.09 | Shortcut leakage; loss drops to ~0.1 with worse alignment |
| - Unfreezing Understanding Expert | 75.8 | 84.62 | 64.36 | Understanding degrades, hurting general generation |

### Key Findings
- Linguistic supervision and visual feature regression provide distinct, complementary benefits: language signals drastically improve complex attribute/relation binding, while visual feature regression anchors spatial layout. Their combination drives peak gains across compound and multi-entity generation.
- Feature latent PCA visualizations reveal that native BAGEL representations exhibit unstructured noise and distorted semantics at early, heavily noised timesteps. In contrast, UNO-trained representations establish coherent object contours and semantic groupings under identical noise levels.
- Freezing the understanding expert is essential: unfreezing it during post-training induces drift on understanding benchmarks, degrading the supervisory signal quality and impairing overall generative generalization.

## Highlights & Insights
- **Inverted Information Flow Paradigm**: Reverses the conventional assumption that understanding modules should only act as forward feature encoders, demonstrating that routing intermediate generative latents into a frozen understanding expert creates an effective backward supervisory engine.
- **Principled Shortcut Prevention**: Identifies representation steganography when using conditioning prompts as targets, successfully neutralizing token copying via non-token-aligned recaptioning and causal attention masking.
- **Architectural Portability**: Demonstrates consistent gains not only on the continuous diffusion-based BAGEL, but also on the discrete diffusion model Show-o (GenEval2: 58.57 $\rightarrow$ 61.26) without degrading perceptual understanding benchmarks (MME remains 1238).

## Limitations & Future Work
- **Orthogonality to Vertical Knowledge Domains**: On benchmarks requiring external world knowledge and scientific retrieval (such as WISE), generic understanding supervision provides marginal improvement without domain-specific data injection (requiring 50K distilled knowledge pairs to see meaningful boosts).
- **Uniform Noise-Schedule Weighting**: The current formulation applies constant balancing coefficients across all diffusion timesteps; developing dynamic, timestep-dependent weighting schedules could better match semantic confidence variations between high-noise and low-noise regimes.

## Related Work & Insights
- **vs RecA**: While RecA relies on external pre-trained visual autoencoders for feature reconstruction, UNO leverages the native understanding expert already embedded within the unified architecture, eliminating external dependencies and establishing self-contained synergy.
- **vs REPA / REPA-E**: REPA models apply external contrastive feature alignment during diffusion training, whereas UNO focuses specifically on resolving the understanding-generation disconnect in unified foundation models through multi-task backward supervision.

## Rating
- Novelty: ⭐⭐⭐⭐☆ [Rethinks decoupled multimodal representation training by steering generation with internal understanding gradients]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Spans text-to-image synthesis, editing, PCA feature visualizations, gradient orthogonality checks, and cross-model validation on Show-o]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear problem formulation, insightful leakage analysis, and coherent exposition]
- Value: ⭐⭐⭐⭐⭐ [Offers a practical, plug-and-play post-training blueprint for modern unified multimodal foundation models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Transferability Between Understanding and Generation in Unified Multimodal Models](https://en.papernotes.org/ECCV2026/multimodal_vlm/transferability_between_understanding_and_generation_in_unified_multimodal_model/)
- [\[ICLR 2026\] MME-Unify: A Comprehensive Benchmark for Unified Multimodal Understanding and Generation Models](../../ICLR2026/multimodal_vlm/mme-unify_a_comprehensive_benchmark_for_unified_multimodal_understanding_and_gen.md)
- [\[NeurIPS 2026\] Representation Forcing for Bottleneck-Free Unified Multimodal Models](representation_forcing_for_bottleneck-free_unified_multimodal_models.md)
- [\[NeurIPS 2026\] STARFlow2: Bridging Language Models and Normalizing Flows for Unified Multimodal Generation](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/starflow2_bridging_language_models_and_normalizing_flows_for_unified_multimodal_/)
- [\[NeurIPS 2026\] MUNI: Multimodal Unified Latent Diffusion for Coherent Any-to-Any Generation](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/muni_multimodal_unified_latent_diffusion_for_coherent_any_to_any_generation/)

</div>

<!-- RELATED:END -->
