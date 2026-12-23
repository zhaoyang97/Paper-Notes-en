---
title: >-
  [Paper Note] Temporal Gains, Spatial Costs: Revisiting Video Fine-Tuning in Multimodal Large Language Models
description: >-
  [EMNLP 2026][multimodal_vlm][Video Fine-Tuning] Systematically investigates the temporal trap in MLLM Video-SFT where temporal gains undermine static spatial perception, providing gradient alignment proofs and an instruction-aware Hybrid-Frame adaptive allocation strategy.
tags:
  - EMNLP 2026
  - multimodal_vlm
  - Video Fine-Tuning
  - Multimodal Large Language Models
  - Spatiotemporal Trade-off
date: 2026-11-09
content_hash: c8d3524664ceb0cf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/multimodal_vlm/temporal_gains_spatial_costs_revisiting_video_fine_tuning_in_multimodal_large_la/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/multimodal_vlm/temporal_gains_spatial_costs_revisiting_video_fine_tuning_in_multimodal_large_la/) for clean math rendering, diagrams, and cross-venue search.

# Temporal Gains, Spatial Costs: Revisiting Video Fine-Tuning in Multimodal Large Language Models

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.114/)  
**Area**: Multimodal Vision-Language Models  
**Keywords**: Video Fine-Tuning, Multimodal Large Language Models, Spatiotemporal Trade-off, Negative Transfer, Hybrid-Frame Adaptive Sampling  
**Web**: [https://en.papernotes.org/EMNLP2026/multimodal_vlm/temporal_gains_spatial_costs_revisiting_video_fine_tuning_in_multimodal_large_la/](https://en.papernotes.org/EMNLP2026/multimodal_vlm/temporal_gains_spatial_costs_revisiting_video_fine_tuning_in_multimodal_large_la/)  

## TL;DR
This paper systematically uncovers and theoretically formalizes the "temporal trap" in MLLM video fine-tuning (Video-SFT)—where substantial temporal gains consistently degrade static spatial perception—and proposes an instruction-aware Hybrid-Frame strategy that adaptively allocates minimal sufficient frame budgets to mitigate cross-modal negative transfer.

## Background & Motivation
Modern Multimodal Large Language Models (MLLMs) are rapidly progressing from single-image reasoning toward unified visual modeling, with prominent architectures such as Qwen2.5-VL and LLaVA-OneVision projecting static images and videos into a shared visual representation and parameter space. Under this paradigm, video-based supervised fine-tuning (Video-SFT) has become a standard post-training phase to equip general-purpose models with temporal reasoning capabilities. The community largely operates under an intuitive assumption: because videos are physically discrete sequences of image frames processed by shared vision encoders and unified projection layers, scaling up video fine-tuning should naturally preserve or even improve static image understanding and fine-grained visual perception.

However, the empirical optimization dynamics across multi-stage post-training are far more complex than this intuitive assumption suggests. When an MLLM with shared weights continuously updates on dense video sequences and temporal objective functions, disparate task goals often induce severe gradient interference in the shared parameter space. While earlier continual learning studies explored text-vision modality conflicts or catastrophic forgetting, the nuanced interplay between static spatial perception and dynamic temporal reasoning within unified image-video models has remained largely unexamined. In particular, whether increasing temporal frame budgets to capture long-term causal sequences reinforces or damages fine-grained spatial localization and attribute recognition has lacked rigorous theoretical proofs and large-scale empirical validation.

Through comprehensive evaluations spanning multiple architectures (LLaVA-1.5, LLaVA-NeXT-Video, Qwen2.5-VL), diverse parameter scales (3B, 7B, 32B, 72B), and various frame sampling budgets (8, 16, 32, 64 frames), this work systematically identifies a pervasive "temporal trap": significant temporal improvements systematically coincide with noticeable degradation on static image benchmarks. **Core idea: mathematically formalize how Video-SFT induces negative gradient transfer against image objectives in shared parameter spaces, prove that redundant temporal frames exacerbate cross-objective conflicts, and propose an instruction-aware Hybrid-Frame strategy that adaptively selects minimal sufficient frame budgets to resolve the spatiotemporal trade-off.**

## Method

### Overall Architecture
The methodology first establishes a theoretical foundation grounded in shared-parameter optimization, deriving a first-order local gradient alignment criterion and a temporal budget decomposition to mathematically prove sufficient conditions for static image degradation. Guided by this theoretical insight, the authors introduce the Hybrid-Frame Strategy, which leverages an instruction-aware multimodal predictor to adaptively allocate discrete frame budgets based on the spatiotemporal demands of each query, preventing redundant temporal frames from diluting spatial representations. The end-to-end framework is depicted below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Video-QA Pair<br/>(v, q, y)"] --> B["Gradient Alignment & Budget Decomposition<br/>Verify Negative Transfer Condition"]
    B --> C["Minimal Sufficient Temporal Budget Estimation<br/>Multidimensional Semantic Assessment"]
    C --> D["Adaptive Hybrid-Frame Allocation<br/>Discrete Scheduling across 8/16/32/64 Frames"]
    D --> E["Output: Spatiotemporally Balanced Fine-Tuning<br/>Preserve Spatial Perception & Enhance Video Understanding"]
```

### Key Designs

**1. Gradient Alignment & Budget Decomposition: Unveiling Gradient Conflicts and the Discrete Budget Threshold**
In a unified parameter space $\theta \in \mathbb{R}^d$, Video-SFT directly optimizes the video objective $L_{\text{vid}}^{(m)}(\theta) = \mathbb{E}_{(v,q,y) \sim \mathcal{D}_{\text{vid}}} \ell(f_\theta(\Phi_m(v), q), y)$ without explicit regularization from the image objective $L_{\text{img}}(\theta)$. For a gradient update step $\theta^+ = \theta - \eta g_{\text{vid}}^{(m)}$ with $g_{\text{vid}}^{(m)} = \nabla_\theta L_{\text{vid}}^{(m)}(\theta)$, second-order Taylor expansion reveals the image loss change:
$$L_{\text{img}}(\theta^+) - L_{\text{img}}(\theta) \ge -\eta \langle g_{\text{img}}, g_{\text{vid}}^{(m)} \rangle - \frac{\beta_{\text{img}}}{2} \eta^2 \|g_{\text{vid}}^{(m)}\|_2^2$$
When gradients are negatively aligned ($\langle g_{\text{img}}, g_{\text{vid}}^{(m)} \rangle < 0$) and the learning rate satisfies $\eta < \frac{-2\langle g_{\text{img}}, g_{\text{vid}}^{(m)} \rangle}{\beta_{\text{img}}\|g_{\text{vid}}^{(m)}\|_2^2}$, a single update step strictly increases image loss. To explain why higher frame counts aggravate this penalty, the video gradient is decomposed into a shared visual component $g_{\text{sh}}$, a temporally specialized component $g_{\text{tmp}}$, and an unbiased residual $\varepsilon^{(m)}$: $g_{\text{vid}}^{(m)} = g_{\text{sh}} + \alpha(m) g_{\text{tmp}} + \varepsilon^{(m)}$. Under positive shared alignment ($\mathbb{E}\langle g_{\text{img}}, g_{\text{sh}} \rangle = \rho_{\text{sh}} > 0$) and non-positive temporal alignment ($-\mathbb{E}\langle g_{\text{img}}, g_{\text{tmp}} \rangle = \rho_{\text{tmp}} \ge 0$), the expected inner product simplifies to $\mathbb{E}\langle g_{\text{img}}, g_{\text{vid}}^{(m)} \rangle = \rho_{\text{sh}} - \alpha(m)\rho_{\text{tmp}}$. As temporal frame count $m$ increases, the specialization weight $\alpha(m)$ grows monotonically, and once it surpasses the discrete threshold $m^\star := \min \{m \in \mathcal{M} : \alpha(m)\rho_{\text{tmp}} \ge \rho_{\text{sh}}\}$, expected transfer irrevocably flips from cooperative alignment to destructive conflict.

**2. Minimal Sufficient Temporal Budget Estimation: Sample-Wise Demand Inference via Multi-Dimensional Semantics**
To eliminate the penalty imposed by fixed-frame sampling on temporally simple queries, the framework posits that every sample possesses a minimal sufficient budget $m_{\text{min}}(v, q)$ satisfying conditional independence $Y \perp\!\!\!\perp V \mid (\Phi_{m_{\text{min}}(v,q)}(V), Q)$. Sampling beyond $m^\star$ yields diminishing returns while inflating the gradient second moment $\|g_{\text{vid}}^{(m)}\|_2^2$, loosening the optimization smoothness upper bound. A vision-language evaluator (such as Qwen3-VL-8B or Qwen2.5-VL-3B) parses the input instruction across five structured semantic dimensions: event duration (persistent states vs. split-second events), motion continuity (smooth actions vs. abrupt transitions), causal complexity (whether answering demands identifying temporal triggers), object interaction density (isolated entities vs. high-frequency contact), and fine-grained spatial attribute reliance (such as small text reading or localized object cues).

**3. Adaptive Hybrid-Frame Allocation: Tiered Discrete Scheduling to Mitigate Redundancy and Feature Blurring**
Based on the multi-dimensional assessment, training instances are routed into a four-tier discrete frame budget:
- **8 Frames (Global/Static Baseline)**: Allocated to samples with low temporal dependency, static environments, or extended durations lacking intricate interactions;
- **16 Frames (Coarse Temporal Evidence)**: Assigned to queries focusing on distinct, single-stage physical actions;
- **32 Frames (Dense Spatiotemporal Reasoning)**: Deployed for multi-step sequences, procedural instructions, and dense multi-entity interactions;
- **64 Frames (High-Fidelity Granularity)**: Reserved exclusively for micro-events, extreme high-speed motions, or pinpointing fine-grained spatial details.
Across a curated set of 74,500 instruction pairs, this strategy produces a non-uniform distribution heavily centered on 8 frames (77.3%) and 16 frames (15.3%), yielding an average budget of approximately 11 frames. This drastically curtails training FLOPs and peak VRAM while preventing excessive temporal averaging from washing out localized spatial attention.

### Loss & Training
The model is optimized via standard autoregressive next-token cross-entropy loss. The Video-SFT corpus is subsampled from LLaVA-Video-178k, encompassing 20,000 diverse video-text instances spanning captioning, open-ended question answering, and multiple-choice tasks. Adaptive frame allocation is performed offline prior to batch construction, grouping samples into uniform-length buckets. This ensures that every update step respects the minimal sufficient temporal resolution per instance, directly minimizing the smoothness-based image loss upper bound in Eq. (28).

## Key Experimental Results

### Main Results
The table below contrasts standard Video-SFT against the proposed Hybrid-Frame strategy on representative image benchmarks (MMStar, POPE) and video benchmarks (Video-MME, Video-MMMU) across Qwen2.5-VL-7B and LLaVA-1.5-7B architectures.

| Model & Setting | Train / Eval Frames | MMStar (Image) | POPE (Image) | Video-MME (Video) | Video-MMMU (Video) |
|---|---|---|---|---|---|
| Qwen2.5-VL-7B (Base) | - | 62.07 | 88.03 | 51.19 | 44.22 |
| + Video-SFT (8F) | 8F / 8F | 61.67 (↓0.40) | 87.82 (↓0.21) | 54.41 (↑3.22) | 47.56 (↑3.34) |
| + Hybrid (8F) | 8F / 8F | **62.33** (↑0.26) | **88.20** (↑0.17) | 54.96 (↑3.77) | 47.22 (↑3.00) |
| + Video-SFT (16F) | 16F / 16F | 62.00 (↓0.07) | 87.93 (↓0.10) | 58.74 (↑7.55) | 50.44 (↑6.22) |
| + Hybrid (16F) | 16F / 16F | **62.33** (↑0.26) | **88.20** (↑0.17) | 58.15 (↑6.96) | 51.78 (↑7.56) |
| + Video-SFT (32F) | 32F / 32F | 62.20 (+0.13) | 88.20 (+0.17) | 61.30 (↑10.11) | 51.44 (↑7.22) |
| + Hybrid (32F) | 32F / 32F | **62.33** (↑0.26) | **88.20** (↑0.17) | 61.52 (↑10.33) | 55.12 (↑10.90) |
| + Video-SFT (64F) | 64F / 64F | 62.27 (+0.20) | 87.89 (↓0.14) | 61.93 (↑10.74) | 51.44 (↑7.22) |
| + Hybrid (64F) | 64F / 64F | **62.33** (↑0.26) | **88.20** (↑0.17) | 60.93 (↑9.74) | **55.91** (↑11.69) |
| LLaVA-1.5-7B (Base) | - | 32.47 | 75.66 | 38.59 | 18.56 |
| + Video-SFT-8F | 8F / 8F | 28.87 (↓3.60) | 71.69 (↓3.97) | 38.59 (+0.00) | 18.56 (+0.00) |
| + Video-SFT-16F | 16F / 8F | 28.47 (↓4.00) | 72.78 (↓2.88) | 51.39 (↑12.80) | 16.44 (↓2.12) |
| + Video-SFT-32F | 32F / 8F | 29.40 (↓3.07) | 73.40 (↓2.26) | 59.90 (↑21.31) | 12.92 (↓5.64) |
| + Hybrid (Ours) | Adaptive / 8F | **32.47** (±0.00) | **75.66** (±0.00) | 52.41 (↑13.82) | **18.71** (↑0.15) |

### Ablation Study
Ablation on frame allocation mechanisms evaluated on Qwen2.5-VL-7B under 8-frame inference:

| Allocation Mechanism | MMStar (Image) | POPE (Image) | Video-MME (Video) | Video-MMMU (Video) | Analysis |
|---|---|---|---|---|---|
| Base (Untuned Qwen2.5-VL-7B) | 62.07 | 88.03 | 51.19 | 44.22 | Zero-shot starting baseline |
| DINOv2 Frame Similarity | 61.40 (↓0.67) | 87.91 (↓0.12) | 53.96 (↑2.77) | 47.13 (↑2.91) | Low-level visual similarity ignores query semantics, degrading spatial tasks |
| Qwen2.5-VL-3B Instruction-Aware | 62.19 (↑0.12) | 88.19 (↑0.16) | 53.47 (↑2.28) | 47.91 (↑3.69) | Compact 3B evaluator reliably shields image benchmarks from degradation |
| Qwen3-VL-8B Instruction-Aware (Full) | **62.33** (↑0.26) | **88.20** (↑0.17) | **54.96** (↑3.77) | **47.22** (↑3.00) | Achieves optimal balance, preserving spatial precision while unlocking strong video reasoning |

### Key Findings
- **Fine-grained spatial perception suffers disproportionately**: Granular breakdowns on MME indicate that celebrity recognition (-80.59 on LLaVA-1.5, -54.71 on Qwen2.5-VL), fine attribute identification, and OCR suffer severe degradation. Conversely, abstract cognitive reasoning tasks remain remarkably resilient or even improve (e.g., Qwen2.5-VL achieves +7.50 on both numerical calculation and code reasoning), proving that Video-SFT disrupts localized spatial attention rather than symbolic or sequential reasoning.
- **Controlled frame replication refutes format-mismatch hypotheses**: Duplicating identical static images across 8 to 64 frames during inference to mirror video input formatting still yields consistent performance drops on MME (2360 dropping to 2272), MMStar, and MMBench. This confirms that the observed degradation stems from intrinsic parameter corruption rather than token-length or architectural inference discrepancies.
- **Parameter scale acts as a buffer against degradation**: Moving from 3B to 32B parameters exhibits persistent spatial degradation, but the 72B model maintains focused spatial attention maps and resists post-SFT degradation. This indicates that vast parameter capacity provides orthogonal subspaces that accommodate conflicting cross-modal gradients.

## Highlights & Insights
- **Formulation of the "Temporal Trap"**: Dispels the prevailing belief that video fine-tuning offers a free lunch for multimodal foundational models, providing clear empirical evidence of severe spatial degradation under uniform temporal updates.
- **Principled Gradient Alignment Proofs**: Establishes rigorous mathematical bounds linking temporal budget growth to negative gradient alignment, proving that exceeding the critical threshold $m^\star$ inevitably flips cooperative cross-modal transfer into destructive interference.
- **Resource-Efficient Adaptive Scheduling**: The Hybrid-Frame strategy maintains an average budget of ~11 frames (with >77% of instances assigned only 8 frames), effectively eliminating spatial forgetting while outperforming costly 64-frame fixed fine-tuning on downstream video reasoning.

## Limitations & Future Work
- **Architectural Scope**: Evaluations primarily center on traditional offline MLLMs, leaving emerging streaming architectures and interactive real-time visual-agent workflows unexplored.
- **Heuristic Frame Regressor**: The current frame allocation relies on discrete bucketing (8/16/32/64) determined by an offline language evaluator prompt, rather than an end-to-end differentiable routing mechanism.
- **Future Directions**: Developing continuous, differentiable temporal gating networks that combine inter-frame visual dynamics with query semantics, and applying gradient surgery techniques (e.g., PCGrad) to enforce strict orthogonality between video and image updates.

## Related Work & Insights
- **vs Qwen2.5-VL / LLaVA-OneVision**: While modern unified MLLMs introduce unified spatiotemporal positional embeddings (such as MRoPE) under the assumption of joint visual synergy, this paper demonstrates that unconstrained post-training on video data inherently threatens the integrity of pre-trained spatial encoders.
- **vs Multi-Task Gradient Surgery (PCGrad / Disentangled Gradients)**: Unlike classical multi-task gradient projection methods that operate concurrently across paired loss objectives, this work addresses the practical sequential post-training setting, mitigating negative transfer at the data source by eliminating redundant temporal frame exposures.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pioneers a systematic formalization of the spatiotemporal trade-off in MLLM video fine-tuning, backed by elegant theoretical bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 3 model families, 4 scale tiers, 4 frame budgets, and carefully controlled static replication settings.
- Writing Quality: ⭐⭐⭐⭐⭐ Clearly structured, seamlessly bridging empirical observations, mathematical proofs, and actionable algorithmic solutions.
- Value: ⭐⭐⭐⭐⭐ Highly influential for the design of next-generation unified vision-language post-training pipelines and compute-efficient data curation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] CoVFT: Context-aware Visual Fine-tuning for Multimodal Large Language Models](../../CVPR2026/multimodal_vlm/covft_context-aware_visual_fine-tuning_for_multimodal_large_language_models.md)
- [\[EMNLP 2026\] CounterVid: Counterfactual Video Generation for Mitigating Action and Temporal Hallucinations in Video-Language Models](counterfactual_video_generation_for_mitigating_action_and_temporal_1389.md)
- [\[CVPR 2026\] DEVA: Fine-tuning Multimodal Large Language Models for Visual Perception Tasks](../../CVPR2026/multimodal_vlm/deva_fine-tuning_multimodal_large_language_models_for_visual_perception_tasks.md)
- [\[CVPR 2026\] SPARROW: Learning Spatial Precision and Temporal Referential Consistency in Pixel-Grounded Video MLLMs](../../CVPR2026/multimodal_vlm/sparrow_learning_spatial_precision_and_temporal_referential_consistency_in_pixel.md)

</div>

<!-- RELATED:END -->
