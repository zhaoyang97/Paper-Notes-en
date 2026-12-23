---
title: >-
  [Paper Note] Fill the GAP: A Granular Alignment Paradigm for Visual Reasoning in Multimodal Large Language Models
description: >-
  [NeurIPS 2026][VLM Reasoning][Multimodal LLM] GAP introduces a three-level granular alignment paradigm (PCA-aligned latent head, auxiliary context supervision, and difficulty-aware assignment) to eliminate feature norm mismatch and stabilize visual latent reasoning in pre-norm MLLMs.
tags:
  - NeurIPS 2026
  - VLM Reasoning
  - Multimodal LLM
  - Visual Latent Reasoning
  - Feature Alignment
date: 2026-10-30
content_hash: e73208ec89708a4f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la/) for clean math rendering, diagrams, and cross-venue search.

# Fill the GAP: A Granular Alignment Paradigm for Visual Reasoning in Multimodal Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12374](https://arxiv.org/abs/2605.12374)  
**OpenReview**: [https://openreview.net/forum?id=sITfxatJtF](https://openreview.net/forum?id=sITfxatJtF)  
**Area**: VLM Reasoning  
**Keywords**: multimodal large language models, visual latent reasoning, feature-space alignment, PCA projection, difficulty-aware supervision  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la/)  

## TL;DR
Addressing the severe norm mismatch and subspace shift between decoder hidden states and input vision embeddings in pre-norm MLLMs, GAP introduces a granular alignment paradigm spanning a PCA-aligned latent head, auxiliary visual context supervision, and difficulty-aware assignment, delivering robust perception and multi-hop visual reasoning gains without external tools.

## Background & Motivation
Multimodal large language models (MLLMs) frequently encounter reasoning breakdowns on charts, high-resolution perception, and visual mathematics due to missing, vague, or poorly localized intermediate visual evidence. The standard solution to acquiring such visual evidence relies on external tool-augmented pipelines—such as dynamic cropping heuristics, web search, or invoking external text-to-image diffusion models to generate auxiliary perspectives. However, external tool invocation introduces non-differentiable latency, heavy API engineering overhead, and brittle cross-task generalization; conversely, training an all-in-one unified generation-and-understanding model demands prohibitive training resources and introduces an explosion of additional visual tokens.

In light of this tradeoff, visual latent reasoning has emerged as a compelling lightweight alternative: the model directly generates continuous latent tokens within its autoregressive sequence to represent intermediate visual thoughts, circumventing external image generation. Nevertheless, existing frameworks predominantly rely on an "output-as-input" formulation—re-injecting raw decoder hidden states directly as subsequent input tokens—which yields notoriously unstable empirical gains and often leads to latent channel collapse or severe performance regression on multi-hop reasoning.

This instability stems from a fundamental feature-space mismatch inherent to modern pre-norm transformer decoders. Because layer normalization is placed before sub-layers rather than after the residual additions, residual streams continuously accumulate variance and energy across depth. Profiling Monet-7B (a state-of-the-art latent reasoning model built on Qwen2.5-VL-7B) reveals that despite native final RMSNorm, final-layer text hidden states are 546× larger than text input embeddings, and vision hidden states are roughly 8.7× larger than input vision embeddings (raw L2 norms reaching 441.4 vs. 50.5). Re-injecting these high-norm output states directly into the input embedding stream introduces an uncalibrated distribution shift that destabilizes recurrent feedback loops. **Core idea: establish GAP, a three-level granular alignment paradigm that maps normalized decoder states into the empirical vision-input subspace via a lightweight PCA-aligned latent head, anchors continuous latents with inspectable auxiliary visual context supervision, and selectively applies latent targets to examples where the base model fails.**

## Method

### Overall Architecture
GAP embeds continuous visual latent reasoning directly inside the autoregressive generation loop of a single MLLM while eliminating feature-space distribution collapse. During generation, standard text tokens are decoded through the language modeling head (LM Head). When entering an intermediate visual thinking span (`<latent>`), the final-layer decoder hidden state is routed through a specialized alignment pipeline: it is first stabilized by the backbone's native final RMSNorm, transformed into low-dimensional principal component coefficients by a lightweight latent head, and then projected back into the empirical vision-embedding coordinate system via pre-computed PCA eigenvectors and mean vectors before being autoregressively fed back as the subsequent input token.

This design decouples computation cleanly in both time and space without external tool calls or full-image rendering. The diagram below illustrates the end-to-end inference flow and the three core alignment mechanisms in GAP:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query: Image + Question"] --> B["Difficulty-Aware Latent Supervision<br/>sample base model to select failure cases"]
    B -->|Base Model Solves| C["Standard Text Autoregression<br/>standard LM loss only"]
    B -->|Base Model Fails| D["Context-Grounded Visual Supervision<br/>CoT trace + auxiliary image target + parser description"]
    D --> E["Forward Decoder Computation<br/>final RMSNorm hidden state"]
    E --> F["PCA-Aligned Latent Head<br/>predict low-dim coefficients & reconstruct affine vector"]
    F -->|Compatible Vision Embedding| G["Autoregressive Latent Feedback<br/>re-inject into input stream"]
    G --> H["Final Answer Generation"]
```

### Key Designs

**1. PCA-Aligned Latent Head: resolving residual norm inflation and feature subspace mismatch in pre-norm decoders**

To address the severe norm inflation (vision hidden-state norm of 441.4 vs. input vision embedding norm of 50.5, an 8.7× discrepancy) and directional subspace misalignment caused by pre-norm residual accumulation, GAP strictly rejects recycling raw decoder outputs $\mathbf{h}_t^{(L)}$ as future latent inputs $\hat{\mathbf{v}}_t$. Training an unconstrained full-rank $\mathbb{R}^d \to \mathbb{R}^d$ MLP projection head requires roughly $25.6\text{M}$ parameters (for $d=3584$), which easily overfits limited multimodal reasoning pairs and fails to guarantee that generated latents lie within the compact manifold of the vision encoder.

GAP extracts vision embeddings $\{\mathbf{v}_i\}$ from auxiliary images using a frozen vision encoder, computing their empirical mean $\boldsymbol{\mu} \in \mathbb{R}^d$ and covariance matrix $\boldsymbol{\Sigma}$. By retaining the top $k=629$ eigenvectors that capture 95% of the explained variance, GAP forms an orthogonal projection matrix $\mathbf{P}_k \in \mathbb{R}^{d \times k}$. During generation at step $t$, the native final layer normalization produces $\bar{\mathbf{h}}_t = \text{RMSNorm}(\mathbf{h}_t^{(L)})$. A compact latent head $\mathcal{F}_\theta$ (initialized from $\mathbf{P}_k^\top$ and parameterized by a lightweight SwiGLU adapter) predicts $k$-dimensional PCA coefficients $\mathbf{c}_t \in \mathbb{R}^k$. The input-compatible visual embedding is then reconstructed via an exact affine transformation:

$$\hat{\mathbf{v}}_t = \mathbf{P}_k \mathbf{c}_t + \boldsymbol{\mu}$$

This reconstruction strictly confines continuous generation to the empirical subspace spanned by valid visual features, instantly restoring the vector magnitude to the normal input regime (~50.5) and eliminating numerical divergence in the autoregressive feedback loop.

**2. Context-Grounded Latent Supervision: grounding continuous representations with inspectable visual semantics**

A critical pitfall of continuous latent reasoning is semantic drift: unconstrained continuous vectors easily degenerate into uninterpretable placeholder slots or random perturbations without clear physical grounding. To ensure that generated latents carry concrete visual evidence, GAP introduces an inspectable data-level alignment protocol. An offline visual generator (Nano Banana 2.0) synthesizes intermediate auxiliary images that explicitly expose missing visual cues (e.g., highlighting geometric constructions, zooming into fine details, or exposing occluded structures). A strong teacher model (Qwen3-VL-235B-Thinking) then produces structured responses formatted as `<think>`, `<latent>`, `<parser>`, and `<answer>`.

During student training, auxiliary images are never fed into the visual backbone; instead, their frozen ViT embeddings serve as regression targets $\mathbf{v}_t$ for the latent head. Simultaneously, the teacher's `<parser>` text block describes the visual content in natural language (for example, explicitly detailing the six missing brick locations in a construction query). The student is optimized under a joint objective combining language modeling and latent reconstruction:

$$\mathcal{L}_{\text{latent}} = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \left\| \mathbf{P}_k \mathcal{F}_\theta(\bar{\mathbf{h}}_t) + \boldsymbol{\mu} - \mathbf{v}_t \right\|_2^2$$

Tying continuous embeddings to frozen ViT targets while pairing them with descriptive text forces latent tokens to encode faithful, inspectable visual representations.

**3. Difficulty-Aware Latent Supervision: preventing distribution contamination on simple queries**

For tasks that base MLLMs can already solve reliably with plain language, forcing continuous latent tokens and auxiliary visual chains into the sequence adds unnecessary noise, introduces distribution shifts, and causes catastrophic degradation of basic reasoning skills. GAP introduces difficulty-aware supervision at the model level: prior to training, the base Qwen2.5-VL-7B model evaluates each query across $N=8$ independent sampling passes to determine its empirical accuracy $\hat{a}$.

Based on a strict difficulty threshold $\tau = 0$, supervision is assigned conditionally:

$$\text{DA}(q) = \begin{cases} \text{text-only}, & \text{if } \hat{a} > \tau \\ \text{latent}, & \text{if } \hat{a} \le \tau \end{cases}$$

When $\hat{a} > 0$, the question is well within the base model's capabilities; the data loader strips the `<latent>` span and auxiliary targets, converting the instance into standard text-only supervision. Only when the base model fails completely across all 8 trials ($\hat{a} = 0$) is full continuous visual latent supervision retained. This focuses latent capacity strictly on overcoming cognitive blind spots, safeguarding foundational language reasoning capabilities.

### A Worked Example
Consider a representative geometric reasoning problem from MathVista: given a parallelogram $ABCD$, ray $CE$ bisects $\angle BCD$ and intersects segment $AD$ at point $E$. Given $DE = 3.0$, find the length of side $AB$.
1. **Baseline Failure**: The base Qwen2.5-VL-7B retrieves the angle bisector theorem symbolically but grounds it to an invalid geometric configuration, setting $DE/AE = CD/AB$, substituting $AE = AD - DE = x - 3$, and computing an erroneous $AB = 6$.
2. **GAP Execution Flow**: GAP enters `<think>` reasoning, identifies ambiguous spatial relationships, and emits a `<latent>` sequence. The PCA-aligned latent head predicts continuous tokens whose reconstructed embeddings encode an auxiliary view highlighting $\triangle DEC$ and its internal angle relationships. The subsequent `<parser>` extracts this signal, recognizing that $\angle DEC = \angle ECB$ (alternate interior angles) and combining it with the angle bisector condition $\angle DCE = \angle ECB$ to deduce $\angle DEC = \angle DCE$. This proves that $\triangle DEC$ is isosceles with $DC = DE = 3.0$. Since opposite sides of a parallelogram are equal ($AB = CD$), the model concludes $AB = 3.0$ and correctly selects the target option.

### Loss & Training
The overall training loss balances next-token autoregressive prediction with latent feature reconstruction:

$$\mathcal{L} = \mathcal{L}_{\text{LM}} + \lambda_{\text{latent}} \mathcal{L}_{\text{latent}}$$

with $\lambda_{\text{latent}} = 1.0$. Training uses the AdamW optimizer with a base learning rate and latent-head learning rate of $1 \times 10^{-5}$, weight decay of 0.01, cosine learning rate decay, and a 0.03 warmup ratio. The model is fine-tuned for 2 epochs on the curated 49K dataset (49,309 examples) with a global batch size of 128, utilizing bf16 mixed precision, FlashAttention-2, and gradient checkpointing. The primary configuration allocates 36 visual latent tokens arranged in a $6 \times 6$ grid.

## Key Experimental Results

### Main Results
On fine-grained perception benchmarks (HRBench4K, MMStar, MME-RealWorld-Lite) and multimodal reasoning benchmarks (MathVista, WeMath), GAP is compared against the base model, a text-only Dense Caption SFT baseline, and prior latent reasoning systems (Monet-7B, LVR). All experiments evaluate 7B-scale models:

| Method | HRBench4K (Ovr.) | MMStar (Ovr.) | MME-RW-Lite (Ovr.) | Avg-P | MathVista | WeMath (S) | WeMath (L) | Avg-R |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B (Base) | 68.12 | 60.46 | 44.39 | 57.66 | 68.50 | 36.29 | 53.06 | 52.62 |
| Dense Cap SFT | 69.88 | 60.50 | 47.73 | 59.40 | 67.70 | 28.60 | 45.43 | 47.24 |
| Monet-7B | 70.75 | 60.80 | 47.20 | 59.58 | 61.30 | 32.67 | 50.00 | 47.99 |
| LVR | 70.75 | 62.07 | 49.45 | 60.75 | 67.00 | 26.95 | 49.05 | 47.66 |
| Ours-LH (Base Latent Head) | 70.63 | 61.20 | 45.25 | 59.03 | 68.60 | 30.00 | 48.86 | 49.15 |
| Ours-LH+DA (no PCA) | 71.50 | 61.80 | 45.75 | 59.68 | 68.90 | 31.26 | 50.00 | 50.05 |
| Ours-LH+PCA (no DA) | 72.25 | 62.10 | 46.85 | 60.40 | 70.20 | 35.24 | 52.00 | 52.48 |
| **Ours-GAP (LH+PCA+DA)** | **73.25** | **63.40** | **47.31** | **61.32** | **71.00** | **36.33** | **54.57** | **53.97** |

### Ablation Study

**1. PCA Component-Count and Capacity-Control Ablation (under difficulty-aware supervision)**

| Configuration | Retained Variance | Components ($k$) | Relative Error ($\text{RelMSE}$) | HRBench4K | MMStar | MathVista | Avg-3 | Gain ($\Delta$) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | – | – | – | 68.12 | 60.46 | 68.50 | 65.69 | 0.00 |
| LH+DA (Uncompressed Full Head) | 1.00 | 3584 | – | 71.50 | 61.80 | 68.90 | 67.40 | +1.71 |
| PCA-0.85+DA | 0.85 | 265 | 0.1494 | 71.00 | 62.60 | 69.30 | 67.63 | +1.94 |
| PCA-0.90+DA | 0.90 | 381 | 0.0999 | 71.38 | 61.60 | 70.10 | 67.69 | +2.00 |
| **GAP (PCA-0.95+DA)** | **0.95** | **629** | **0.0500** | **73.25** | **63.40** | **71.00** | **69.22** | **+3.53** |

**2. Inference-Time Latent Content Intervention (verifying visual signal delivery)**

| Intervention Setting | Checkpoint | Latent Count | Content Payload | HRBench4K | MathVista | Avg-2 | Gain ($\Delta$) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | Base | 0 | None | 68.12 | 68.50 | 68.31 | 0.00 |
| Dense Cap SFT | Dense SFT | 0 | None | 69.88 | 67.70 | 68.79 | +0.48 |
| Zero-Latent Checkpoint | GAP | 0 | Suppressed | 71.25 | 69.40 | 70.33 | +2.02 |
| Gaussian Noise Latents | GAP | 36 | Gaussian Noise | 70.38 | 69.00 | 69.69 | +1.38 |
| **Clean Predicted Latents** | **GAP** | **36** | **Autoregressive Predicted** | **73.25** | **71.00** | **72.13** | **+3.82** |

### Key Findings
- Output-as-input baselines (Monet-7B, LVR) improve perception but degrade complex reasoning significantly relative to the base model (Monet drops from 68.50 to 61.30 on MathVista, losing nearly 5 points on Avg-R). This empirically confirms that feeding high-norm, out-of-subspace hidden vectors into input pipelines destabilizes multi-hop logical deductions.
- Dense Caption SFT slightly aids perception (Avg-P rises to 59.40) but degrades complex mathematical reasoning (Avg-R falls from 52.62 to 47.24). Verbose textual descriptions introduce hallucinated noise when problems require structured multi-hop geometric derivations.
- Inference interventions prove that continuous latents deliver meaningful visual features rather than acting as mere "thinking token" placeholders: substituting predicted PCA coefficients with Gaussian noise drops Avg-2 from 72.13 to 69.69, falling below the zero-latent checkpoint (70.33).
- Latent capacity exhibits non-monotonic scaling: sweeping grid budgets from 4 to 144 tokens shows that performance peaks at 36 tokens ($6 \times 6$), beyond which larger grids (64 or 144) overfit low-resolution benchmarks like MathVista and MMStar.

## Highlights & Insights
- Pinpoints the pre-norm transformer architectural bottleneck: residual norm accumulation causes an 8.7× discrepancy between vision hidden states and input embeddings. A simple training-free EMA norm rescaling recovers +2.00 on MathVista, while learned PCA subspace projection fully harmonizes feature geometry.
- Achieves high inspectability without inference latency: training targets are generated from explicit auxiliary images and grounded by descriptive `<parser>` texts, yet runtime inference remains fully self-contained within the MLLM.
- Demonstrates the necessity of difficulty-aware allocation: reserving continuous latent reasoning strictly for hard failure cases avoids corrupting the model's native reasoning circuits on simple tasks.

## Limitations & Future Work
- Evaluation is concentrated on Qwen2.5-VL-7B; extending empirical validation to post-norm backbones or architectures with alternative residual connections remains to be explored.
- The binary difficulty threshold ($\tau = 0$) is heuristic and could be generalized into a dynamic, uncertainty-weighted allocation policy.
- Data synthesis requires offline auxiliary image generators (Nano Banana 2.0) and strong reasoning teachers (Qwen3-VL-235B), limiting immediate applicability to domains where auxiliary views cannot be easily synthesized.

## Related Work & Insights
- **vs Monet-7B / LVR**: Prior visual latent methods reuse raw decoder states as input tokens, causing severe norm inflation and reasoning regression; GAP introduces PCA subspace projection and difficulty-aware assignment to achieve simultaneous gains across perception and reasoning.
- **vs ZoomEye / Render-of-Thought**: External visual tools and image rendering frameworks rely on heavy API calls and diffusion models; GAP conducts latent visual thinking within a single autoregressive pass, keeping latency and system complexity low.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp identification of the pre-norm hidden-state mismatch in latent reasoning, coupled with an elegant PCA subspace projection and difficulty-aware assignment framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 5 perception/reasoning benchmarks, variance sweeps, difficulty ablations, budget scaling, and white-box noise interventions.
- Writing Quality: ⭐⭐⭐⭐⭐ Clearly articulated problem motivation, coherent technical transitions, consistent data reporting, and rigorous notation.
- Value: ⭐⭐⭐⭐☆ Establishes a practical, robust paradigm for self-contained visual latent reasoning in multimodal foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ThinkJEPA: Empowering Latent World Models with Large Vision–Language Reasoning Models](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/thinkjepa_empowering_latent_world_models_with_large_vision-language_reasoning_mo/)
- [\[ECCV 2026\] VisWordBench: Bridging the Gap in Cross-modal Reasoning for Multimodal Large Language Models](https://en.papernotes.org/ECCV2026/vlm_reasoning/viswordbench_bridging_the_gap_in_cross-modal_reasoning_for_multimodal_large_lang/)
- [\[CVPR 2026\] Breaking the Regional Perception Bottleneck of Multimodal Large Language Models via External Reasoning Framework](../../CVPR2026/vlm_reasoning/breaking_the_regional_perception_bottleneck_of_multimodal_large_language_models_.md)
- [\[NeurIPS 2026\] Seeing Together: Multi-Robot Cooperative Egocentric Spatial Reasoning with Multimodal Large Language Models](seeing_together_multi-robot_cooperative_egocentric_spatial_reasoning_with_multim.md)
- [\[CVPR 2026\] Grounded Chain-of-Thought for Multimodal Large Language Models](../../CVPR2026/vlm_reasoning/grounded_chain-of-thought_for_multimodal_large_language_models.md)

</div>

<!-- RELATED:END -->
