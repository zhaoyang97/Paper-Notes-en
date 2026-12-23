---
title: >-
  [Paper Note] CAC: Advancing Video Reward Models via Hierarchical Spatiotemporal Concentrating
description: >-
  [NeurIPS 2026][Multimodal VLM][Video Reward Model] Addressing subtle, spatiotemporally sparse structural, physical, and motion anomalies in generated videos, CaC introduces a coarse-to-fine two-turn concentrating reward model optimized with three-stage progressive training and verifiable spatiotemporal IoU rewards, reducing video anomalies by 11.7% in downstream generation alignment.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Video Reward Model"
  - "Sparse Spatiotemporal Anomaly"
  - "Hierarchical Two-Turn Concentrating"
  - "Reinforcement Learning"
  - "GRPO"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/cac_advancing_video_reward_models_via_hierarchical_spatiotemporal_concentrating/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/cac_advancing_video_reward_models_via_hierarchical_spatiotemporal_concentrating/) for clean math rendering, diagrams, and cross-venue search.

# CAC: Advancing Video Reward Models via Hierarchical Spatiotemporal Concentrating

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11723](https://arxiv.org/abs/2605.11723)  
**Area**: Multimodal VLM  
**Keywords**: Video Reward Model, Sparse Spatiotemporal Anomaly, Hierarchical Two-Turn Concentrating, Reinforcement Learning, GRPO  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/cac_advancing_video_reward_models_via_hierarchical_spatiotemporal_concentrating/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/cac_advancing_video_reward_models_via_hierarchical_spatiotemporal_concentrating/)  

## TL;DR
Addressing subtle, spatiotemporally sparse structural, physical, and motion anomalies in generated videos, CaC introduces a coarse-to-fine two-turn concentrating reward model optimized with three-stage progressive training and verifiable spatiotemporal IoU rewards, reducing video anomalies by 11.7% in downstream generation alignment.

## Background & Motivation
Recent advances in video generation models have drastically improved global visual fidelity, making coarse-grained rendering failures—such as overall blurriness, severe text-video semantic misalignment, and low aesthetic quality—increasingly rare in state-of-the-art architectures. However, when synthesizing complex dynamic scenes, these models still frequently produce localized hallucinations, including fine-grained structural distortions in human anatomy, counter-intuitive physical law violations, brief motion flickering, and corrupted text rendering. Aligning modern video generation models demands robust reward modeling capable of providing precise and stable feedback on these critical, fine-grained anomalies.

Existing video reward models predominantly emphasize holistic aesthetic scoring and text-video alignment, leaving localized structural and physical defects largely underexplored. Hallucinations in generated videos are inherently sparse across both space and time: severe deformations often appear in only a few frames within an entire multi-second clip, or occupy only a small localized region (such as deformed fingers, floating objects, or transient geometry tears). When fed into standard VLMs with uniform temporal sampling over the entire video, these faint anomaly signals are easily overwhelmed by the vast amounts of surrounding normal context, resulting in severe false negatives or erratic prediction biases.

To tackle the challenge of identifying spatiotemporally sparse defects, multimodal models require an active focusing mechanism analogous to human expert inspection. This paper decouples the complex spatiotemporal search into an interpretable, coarse-to-fine zoom-in reasoning trajectory. **Core idea: propose Concentrate and Concentrate (CaC), a vision-language reward model that performs global temporal scanning followed by dense local spatial grounding across two turns, trained via a progressive three-stage pipeline and verifiable temporal/spatial/attribution IoU rewards to deliver reliable, interpretable anomaly feedback for downstream generative alignment.**

## Method

### Overall Architecture
CaC centers on a coarse-to-fine hierarchical concentrating strategy and structured Chain-of-Thought (CoT) reasoning. During inference, given a user prompt and a candidate video, the model first performs a global temporal scan at a sparse frame rate (4 fps) to detect anomalies and anchor potential temporal windows along with coarse attribution. The flagged suspicious temporal segment is then cropped and densely resampled at a higher frame rate (8 fps) for the second turn, where the VLM conducts fine-grained spatial bounding box grounding and makes the final decision. If the second turn fails to confirm the anomaly, the video is conservatively categorized as normal. The model's vocabulary logits are converted into a smooth scalar reward to guide downstream generative models.

To establish this capability, the authors build a large-scale generated video anomaly dataset featuring per-frame bounding boxes, temporal windows, and multi-round verified CoT reasoning. The model is trained via a progressive three-stage paradigm: Single-frame Warmup $\to$ Multi-frame SFT $\to$ Two-Turn Interactive GRPO.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Generated Video & Prompt"] --> B["Stage 1: Single-frame Anomaly Grounding Warmup"]
    B --> C["Stage 2: Multi-frame Joint Global/Clip SFT"]
    C --> D["Stage 3: Two-Turn Interactive GRPO Fine-Tuning"]
    D --> E["Coarse-to-Fine Two-Turn Inference & Concentrating"]
    E --> F["Structured Decision to Scalar Reward Mapping"]
    F --> G["Downstream Generative Alignment (Flow-GRPO / BoN)"]
```

### Key Designs

**1. Stage 1: Single-frame Anomaly Grounding Warmup**
Pre-trained vision-language models typically lack exposure to specific generative artifacts and anatomical/physical deformities in synthetic videos. Directly conducting spatiotemporal searches over long videos induces significant attention dilution. To overcome this, the first stage extracts isolated anomalous frames and pairs them with text prompts, using LoRA to train the model on basic anomaly recognition and bounding box regression. The supervision incorporates structured CoT sequences specifying the diagnostic conclusion, attribution analysis, and normalized spatial coordinates ($[0, 1000]$ space), establishing a solid grounding foundation before moving to temporal modeling.

**2. Stage 2: Multi-frame Joint Global/Clip SFT**
Building upon frame-level spatial perception, the model must learn to track dynamic temporal evolutions. The second stage applies full-parameter fine-tuning over two complementary video formats matching the two-turn inference protocol: full-length videos uniformly sampled at 4 fps to teach the model how to scan global context and anchor anomalous temporal boundaries $\mathcal{F}_{\mathrm{pred}}$, and sub-second clips densely sampled at 8 fps to train precise local defect localization. This joint supervision instructs the model to produce structured temporal and spatial CoT reasoning in the exact format required for subsequent reinforcement learning.

**3. Stage 3: Two-Turn Interactive GRPO Fine-Tuning**
Supervised fine-tuning alone often leads to hallucinated rationales or confidence miscalibration on complex negative samples. The third stage optimizes the policy $\pi_\theta$ using Group Relative Policy Optimization (GRPO) over complete two-turn trajectories. For each input video, the policy samples a group of $G$ rollouts $\{y_i\}_{i=1}^G$. The first-turn response $y_i^1$ predicts temporal bounds, which dynamically determine the rollout-specific cropped clip fed into the second turn to generate spatial boxes and final attribution $y_i^2$. The advantage is computed via group-relative normalization:
$$\hat{A}_i = \frac{R(y_i) - \text{mean}(\{R(y_j)\}_{j=1}^G)}{\text{std}(\{R(y_j)\}_{j=1}^G) + \epsilon_A}$$
The optimization maximizes the clipped surrogate objective with an unbiased KL divergence penalty against the reference model $\pi_{\mathrm{ref}}$:
$$J_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{(c,f) \sim \mathcal{D}, \{y_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}}\left[ J_{\mathrm{clip}}(\theta) - \beta D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\mathrm{ref}}) \right]$$
This formulation eliminates the need for an auxiliary critic network, drastically reducing memory overhead while reinforcing robust multi-turn reasoning.

**4. Coarse-to-Fine Two-Turn Inference & Concentrating**
Processing full long videos at dense sampling rates incurs prohibitive computational cost. CaC resolves this bottleneck through two-turn hierarchical inference. In the first turn, the 4 fps global video is rapidly scanned across five anomaly types: object distortion, human distortion, motion anomalies, physical violations, and character anomalies. If an anomaly is suspected, the model predicts temporal bounds and triggers the second turn; the second turn magnifies the target interval at 8 fps to scrutinize high-frequency geometry and motion artifacts, outputting bounding boxes and final confirmation. Rejecting unconfirmed candidates in the second turn drastically cuts false alarms while focusing computation on truly suspicious intervals.

**5. Structured Decision to Scalar Reward Mapping**
To deploy CaC as a reward function in reinforcement learning or rejection sampling, discrete textual diagnoses must be transformed into continuous scalar signals. Rather than relying on uninterpretable single-scalar regression heads, CaC directly extracts the model's unnormalized token probabilities for "normal" and "abnormal" ($P_{\mathrm{norm}}$ and $P_{\mathrm{abn}}$) at the judgment step, computing a normalized scalar reward:
$$R_{\mathrm{CaC}}(v, p) = \frac{P_{\mathrm{norm}}}{P_{\mathrm{norm}} + P_{\mathrm{abn}}}$$
Coupled with the explicit bounding boxes and reasoning rationale, this interface supplies continuous optimization gradients to downstream generators while preserving transparent visual evidence.

### Loss & Training
In Stage 3 GRPO, to guide the model toward visually grounded reasoning rather than superficial label guessing, the reward function aggregates format compliance, judgment correctness, and process-level spatiotemporal overlaps:
$$R(y_i) = w_1 R_{\mathrm{fmt}}(y_i) + w_2 \bar{\gamma}_i R_{\mathrm{stat}}(y_i) + m_i \big( w_3 \widetilde{R}_{\mathrm{type}}(y_i) + w_4 \widetilde{R}_{\mathrm{temp}}(y_i) + w_5 \widetilde{R}_{\mathrm{spa}}(y_i) \big)$$
with weights set to $(w_1, w_2, w_3, w_4, w_5) = (1, 2, 2, 2, 5)$. The individual components are defined as follows:
- **Format Reward $R_{\mathrm{fmt}}$**: Awards 0 for each turn producing a valid JSON adhering to schema, and $-1$ otherwise.
- **Status Reward $R_{\mathrm{stat}}$**: Awards 0 for correct normal/abnormal status and $-1$ otherwise. Anomalous samples must pass status verification in both turns.
- **Attribution Type IoU Reward $R_{\mathrm{type}}$**: Measures the Jaccard similarity between predicted and ground-truth anomaly type sets: $R_{\mathrm{type}} = \frac{1}{2} \sum_{t=1}^2 \frac{|\mathcal{T}_{\mathrm{pred}}^t \cap \mathcal{T}_{\mathrm{gt}}|}{|\mathcal{T}_{\mathrm{pred}}^t \cup \mathcal{T}_{\mathrm{gt}}|}$.
- **Temporal IoU Reward $R_{\mathrm{temp}}$**: Evaluates the overlap of frame index sets between turn-one predictions and ground truth: $R_{\mathrm{temp}} = \frac{|\mathcal{F}_{\mathrm{pred}} \cap \mathcal{F}_{\mathrm{gt}}|}{|\mathcal{F}_{\mathrm{pred}} \cup \mathcal{F}_{\mathrm{gt}}|}$.
- **Spatial IoU Reward $R_{\mathrm{spa}}$**: Computes the mean IoU of predicted bounding boxes against ground truth across temporally matched anomalous frames: $R_{\mathrm{spa}} = \frac{1}{M} \sum_{m=1}^M \text{IoU}(b_m^{\mathrm{pred}}, b_m^{\mathrm{gt}})$.
- **Saliency Discount Factor**: $\gamma(s_n)$ discounts penalties for non-salient anomalies (0.5 vs. 1.0 for salient ones) to stabilize gradient updates on ambiguous cases. The mask $m_i$ zeros out all IoU terms on normal videos.

## Key Experimental Results

### Main Results
Evaluation on CaC-Bench-Main (500 normal + 500 anomalous videos) benchmarks CaC against general MLLMs, video reward models, and artifact detectors.

| Model | Anomalous Recall | Anomalous Precision | Anomalous F1 | Normal Recall | Normal Precision | Normal F1 | Overall Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini-2.5-Pro | 0.854 | 0.530 | 0.654 | 0.244 | 0.626 | 0.351 | 0.549 |
| Gemini-3.1-Pro | 0.537 | 0.692 | 0.605 | 0.583 | 0.476 | 0.524 | 0.560 |
| GPT-4o | 0.364 | 0.454 | 0.404 | 0.562 | 0.469 | 0.511 | 0.463 |
| Qwen3-VL-8B | 0.108 | 0.574 | 0.182 | **0.920** | 0.508 | 0.654 | 0.514 |
| Qwen3-VL-32B | 0.066 | 0.702 | 0.121 | **0.972** | 0.510 | 0.669 | 0.519 |
| UnifiedReward (UR) | 0.538 | 0.563 | 0.550 | 0.582 | 0.557 | 0.569 | 0.560 |
| UnifiedReward-Think | 0.428 | 0.504 | 0.463 | 0.578 | 0.503 | 0.538 | 0.503 |
| VR-Thinker | 0.382 | 0.554 | 0.452 | 0.692 | 0.528 | 0.599 | 0.537 |
| Skyra-RL | **0.982** | 0.500 | 0.663 | 0.018 | 0.500 | 0.035 | 0.500 |
| VideoVeritas | 0.414 | 0.539 | 0.468 | 0.646 | 0.524 | 0.579 | 0.530 |
| **CaC (Ours)** | **0.910** | **0.767** | **0.833** | 0.724 | **0.889** | **0.798** | **0.817** |

On CaC-Bench-Hard (stratified by duration $<1$s / $\ge 1$s and spatial extent $<20\%$ / $\ge 20\%$), CaC achieves 70% recall on the hardest split ($<1$s, $<20\%$), outperforming UnifiedReward (32%), VR-Thinker (23%), and Gemini-3.1-Pro (21%) by 38% absolute margin.

For downstream video alignment using Flow-GRPO on Wan-2.1-1.3B:

| Evaluation Dimension / Metric | Base Model | BoN (UR) | BoN (UR + CaC) | Flow-GRPO (UR) | Flow-GRPO (UR + CaC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dynamic Degree $\uparrow$ | 0.347 | 0.542 | 0.514 | 0.597 | 0.583 |
| Subject Consistency $\uparrow$ | 0.949 | 0.959 | 0.965 | 0.947 | **0.970** |
| Imaging Quality $\uparrow$ | 0.633 | 0.637 | 0.648 | 0.640 | **0.667** |
| Expert Anomaly Rate $\downarrow$ | 0.290 | 0.253 | 0.216 | 0.241 | **0.173** |

### Ablation Study

Full ablation on CaC-Bench-Main evaluates each progressive training stage, inference strategy, and process reward component:

| Config / Variant | Anomalous Recall | Anomalous Precision | Normal Recall | Normal Precision | Overall Acc. | Description |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full CaC Model** | **0.910** | **0.767** | 0.724 | **0.889** | **0.817** | Full 3 stages + all IoU process rewards |
| ① Base Model (Qwen3-VL-8B) | 0.108 | 0.574 | 0.920 | 0.508 | 0.514 | Zero-shot baseline, nearly blind to sparse defects |
| ② w/o Stage 1 Single-frame Warmup | 0.706 | 0.699 | 0.696 | 0.703 | 0.701 | Lacks spatial box grounding foundation ($-11.6\%$) |
| ③ w/o Stage 2 Multi-frame SFT | 0.506 | 0.713 | 0.796 | 0.617 | 0.651 | Unstable formatting destabilizes RL ($-16.6\%$) |
| ④ w/o Stage 3 Two-Turn GRPO | 0.600 | 0.704 | 0.748 | 0.652 | 0.674 | Lacks RL policy exploration ($-14.3\%$) |
| ⑤ Base Model w/ Inference Strategy | 0.102 | 0.785 | 0.972 | 0.520 | 0.537 | Minimal gain without dedicated fine-tuning |
| ⑥ w/o Inference Strategy* (Single-turn) | 0.802 | 0.706 | 0.666 | 0.771 | 0.734 | Cannot zoom in, fine localization drops $8.3\%$ |
| ⑦ w/o Temporal IoU Reward | 0.484 | 0.682 | 0.774 | 0.600 | 0.629 | **Most critical drop**: incorrect window derails turn 2 ($-18.8\%$) |
| ⑧ w/o Spatial IoU Reward | 0.610 | 0.774 | 0.822 | 0.678 | 0.716 | Coarse bounding box accuracy hurts judgment ($-10.1\%$) |
| ⑨ w/o Attribution IoU Reward | 0.668 | 0.729 | 0.752 | 0.694 | 0.710 | Lacks fine-grained type supervision ($-10.7\%$) |

### Key Findings
- **Temporal IoU reward is the central linchpin**: Removing the temporal IoU reward causes accuracy to plunge from 81.7% to 62.9% ($-18.8\%$). If the first turn cannot precisely crop the anomalous time window, the second turn's dense spatial grounding operates on irrelevant frames.
- **Progressive three-stage training is indispensable**: Omitting single-frame warmup ($-11.6\%$) impairs spatial grounding priors, omitting multi-frame SFT ($-16.6\%$) impairs format adherence and destabilizes RL, and omitting GRPO ($-14.3\%$) forfeits verifiable reasoning exploration.
- **Two-turn inference achieves a Pareto-optimal trade-off**: Two-turn inference improves accuracy by 8.3% over single-turn modeling. In training systems, single-step video denoising takes 272s while CaC evaluation takes 33.2s; the verification overhead is negligible compared to video generation runtime.

## Highlights & Insights
- **Hierarchical zoom-in for sparse temporal video anomalies**: Decoupling full-video evaluation into sparse temporal scanning (4 fps) followed by localized dense spatial grounding (8 fps) reconciles fine-grained perception fidelity with sequence length memory constraints.
- **Process-level verifiable rewards prevent CoT reward hacking**: Explicitly penalizing temporal misalignment and spatial bounding box drift forces the VLM to base its conclusion on genuine visual anomalies rather than hallucinated rationales.
- **Complementary dual-reward alignment prevents mode collapse**: Combining CaC (sparse defect specialist) with UnifiedReward (general aesthetic/text alignment) lowers anomaly rates by 11.7% without degrading dynamic degree or producing static cheat videos.

## Limitations & Future Work
- **Scalar feedback lacks pixel-level spatial backpropagation**: CaC's scalar reward updates diffusion weights via Flow-GRPO, but its predicted spatial bounding boxes are not yet mapped directly into spatially masked latent loss during denoising.
- **Scaling to minute-level ultra-long videos**: In very long video generation, even 4 fps uniform sampling across minutes may exceed VLM context limits, necessitating hierarchical temporal memory or sliding window streaming.
- **Complex multi-agent physical reasoning headrooms**: Recall on human distortion (0.492) and motion anomalies (0.414) lags behind static object distortion (0.704), showing that deep physical causality in dynamic interactions remains challenging.

## Related Work & Insights
- **vs UnifiedReward / UnifiedReward-Think**: Holistic video reward models rely on sparse frame sampling without localized zooming, struggling on subtle defects; CaC introduces spatiotemporal concentrating and pixel-level bounding box supervision to substantially enhance anomaly recall.
- **vs Skyra-RL / VideoVeritas**: Traditional AIGC detection models often exhibit severe prediction bias toward anomalies or normal videos (e.g. Skyra has 0.982 anomaly recall but 0.018 normal recall); CaC balances both classes and smoothly exports continuous reward logits for generative alignment.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Proposes the first coarse-to-fine two-turn spatiotemporal concentrating reward model with process-level IoU GRPO optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous benchmarks covering severe sparsity splits, out-of-domain datasets, exhaustive ablations, and real Flow-GRPO video alignment.
- Writing Quality: ⭐⭐⭐⭐⭐ Flawless logic, clear problem formulation, mathematically complete formulation, and comprehensive qualitative comparisons.
- Value: ⭐⭐⭐⭐⭐ Provides an effective and actionable reward modeling paradigm for eliminating subtle structural and physical hallucinations in generative video.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] DiaDem: Advancing Dialogue Descriptions in Audiovisual Video Captioning for Multimodal Large Language Models](https://en.papernotes.org/ECCV2026/multimodal_vlm/diadem_advancing_dialogue_descriptions_in_audiovisual_video_captioning_for_multi/)
- [\[ICLR 2026\] VideoChat-Flash: Hierarchical Compression for Long-Context Video Modeling](../../ICLR2026/multimodal_vlm/videochat-flash_hierarchical_compression_for_long-context_video_modeling.md)
- [\[NeurIPS 2026\] Hierarchical Semantic Tree Anchoring for CLIP-based Class-Incremental Learning](hierarchical_semantic_tree_anchoring_for_clip-based_class-incremental_learning.md)
- [\[CVPR 2026\] MM-ReCoder: Advancing Chart-to-Code Generation with Reinforcement Learning and Self-Correction](../../CVPR2026/multimodal_vlm/mm-recoder_advancing_chart-to-code_generation_with_reinforcement_learning_and_se.md)
- [\[CVPR 2026\] Multimodal RewardBench 2: Evaluating Omni Reward Models for Interleaved Text and Image](../../CVPR2026/multimodal_vlm/multimodal_rewardbench_2_evaluating_omni_reward_models_for_interleaved_text_and_.md)

</div>

<!-- RELATED:END -->
