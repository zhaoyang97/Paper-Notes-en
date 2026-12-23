---
title: >-
  [Paper Note] Learn where to Click from Yourself: On-Policy Self-Distillation for GUI Grounding
description: >-
  [NeurIPS 2026][Model Compression][GUI Grounding] GUI-SD introduces on-policy self-distillation with visually enriched privileged context and entropy-guided token weighting, outperforming GRPO baselines with 4x faster training.
tags:
  - NeurIPS 2026
  - Model Compression
  - GUI Grounding
  - Self-Distillation
  - Reinforcement Learning
date: 2026-10-30
content_hash: 27c44e7992e0b732
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou/) for clean math rendering, diagrams, and cross-venue search.

# Learn where to Click from Yourself: On-Policy Self-Distillation for GUI Grounding

**Conference**: NeurIPS 2026  
**arXiv**: [2605.00642](https://arxiv.org/abs/2605.00642)  
**Code**: [https://zhangyan-ucas.github.io/GUI-SD/](https://zhangyan-ucas.github.io/GUI-SD/)  
**Area**: Multimodal VLM  
**Keywords**: GUI grounding, on-policy self-distillation, reinforcement learning, privileged visual context, entropy-guided optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou/)  

## TL;DR
Addressing the expensive multiple rollouts and sparse reward bottlenecks of reinforcement learning in GUI grounding, GUI-SD introduces the first on-policy self-distillation framework tailored for GUI grounding, combining visual privileged guidance with entropy-guided token weighting to provide dense token-level supervision from a single rollout, achieving superior accuracy and ~4x faster training than GRPO baselines.

## Background & Motivation
Graphical User Interface (GUI) grounding maps natural language instructions into the visual coordinates of target screen elements, serving as the bedrock capability for autonomous GUI agents and general computer-use automation. Recent dominant solutions widely embrace reinforcement learning with verifiable rewards (RLVR, such as Group Relative Policy Optimization, GRPO), encouraging the policy model to explore diverse rollouts given an instruction and reinforcing successful explorations using discrete rewards (e.g., binary bounding box hits or distance-based heuristics). However, in realistic professional software environments with complex dense layouts and high screen resolutions, GRPO-based training relies heavily on expensive multiple rollouts per sample and encounters complete zero-reward deadlocks on hard samples where all explorations fail, resulting in severe supervisory sparsity.

This dilemma has motivated interest in on-policy self-distillation (OPSD), which deploys the same policy model as both teacher and student under asymmetric contexts to extract dense token-level supervision along a single sampled trajectory. Nevertheless, naively adapting textual OPSD pipelines to GUI grounding triggers severe failure modes. Appending the ground-truth target coordinates directly as textual privileged context to the teacher causes the teacher's predictive distribution to collapse into a near-one-hot deterministic distribution with an average entropy of merely 0.17. In this regime, minimizing the reverse KL divergence reduces to standard cross-entropy over hard targets, erasing the dark knowledge of soft-label supervision (termed Distillation-to-SFT Collapse). Furthermore, conventional OPSD treats all generated tokens uniformly, ignoring the physical reality that high-order coordinate digits (e.g., hundreds or tens) govern large-scale spatial deviations far more decisively than low-order digits, while indiscriminately amplifying unreliable gradients from low-confidence teacher positions (termed Indiscriminate Optimization).

This paper's angle of attack is to shift privileged information from text to the visual domain while dynamically reallocating the optimization budget across coordinate token positions and confidence levels. **Core idea: construct an informative yet non-degenerate visual privileged context via bounding boxes and distance-adaptive Gaussian soft masks, paired with positional credit decay and teacher entropy-gated supervision, to perform targeted on-policy self-distillation on a single policy rollout.**

## Method

### Overall Architecture
GUI-SD establishes an asymmetric self-distillation framework built upon a shared policy model $\pi_\theta$. During training, the student branch processes the original screenshot and natural language instruction to generate on-policy candidate coordinate tokens via a single rollout. Concurrently, the teacher branch receives a visually enriched privileged context containing a drawn target bounding box, an instructional hint prompt, and an adaptive Gaussian soft mask that progressively attenuates background regions far from the target. The teacher produces step-wise target distributions along the student's sampled trajectory. Optimization is conducted via a weighted reverse-KL divergence objective, wherein token weights adaptively reflect positional geometric importance and teacher certainty, concentrating gradient updates on high-impact and reliable positions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Original Input<br/>(GUI Screenshot + Natural Language Instruction)"] --> Stud["Student Policy Branch<br/>Single rollout candidate coordinate trajectory"]
    In --> TeachCtx["Visual Privileged Guidance<br/>Bounding box + Gaussian soft mask + hint prompt"]
    TeachCtx --> Teach["Teacher Distribution Estimation<br/>EMA policy predicts step-wise token distribution"]
    Stud --> WeightedLoss["Weighted Reverse-KL Optimization<br/>Reverse distillation loss updates policy parameters"]
    Teach --> WeightedLoss
    subgraph AdaptWeight ["Adaptive Token Weighting Calculation"]
        direction TB
        PosWeight["Positional Credit Assignment<br/>Exponential decay for high-order geometric digits"]
        EntGate["Entropy-Gated Supervision<br/>Dynamic suppression of uncertain token noise"]
        PosWeight --> Combine["Weight Fusion: w(t) = w_pos(t) × w_ent(t)"]
        EntGate --> Combine
    end
    Combine --> WeightedLoss
```

### Key Designs

**1. Visual Privileged Guidance: Preventing Distillation-to-SFT Collapse**
To overcome the failure mode where textual coordinate prompts cause the teacher's entropy to plunge to 0.17 and collapse distillation into supervised fine-tuning, GUI-SD shifts privileged conditioning entirely into the visual modality. The teacher's input image is highlighted with a red bounding box over the ground-truth region and paired with a concise instructional hint. To facilitate precise spatial reasoning in dense high-resolution GUI environments without leaking literal coordinates, a Gaussian soft mask smoothly attenuates regions outside the target based on the Euclidean distance $d$ to the nearest box boundary:
$$\alpha(x,y)=\exp\left(-\frac{d^{2}}{2\sigma^{2}}\right)$$
where $d=0$ inside the box (retaining full visibility $\alpha=1$), and the bandwidth $\sigma$ scales proportionally with the target bounding box size with a safeguarded minimum floor to prevent over-masking small UI elements. This visual constraint compels the teacher to perform spatial reasoning rather than direct token copying, preserving a healthy prediction entropy of 0.50 while achieving 99.6% teacher accuracy, thereby unlocking rich dark knowledge gradients.

**2. Positional Credit Assignment: Matching Physical Coordinate Significance**
Addressing the indiscriminate optimization flaw of standard reverse-KL loss, GUI-SD models the spatial deviation hierarchy across decimal coordinate digits. In numerical screen coordinates, a mistake on higher-order digits (e.g., hundreds or thousands) introduces hundreds of pixels of displacement, leading to catastrophic mis-clicks, whereas errors on the units digit represent minor local perturbations. GUI-SD assigns decaying positional weights $w^{\text{pos}}(t)$ prioritized from the most significant digit to the least significant digit:
$$w^{\text{pos}}(t)=\alpha\cdot k_{t}$$
where $k_t \in \{1, 2, 3, 4\}$ denotes the digit position of token $t$ (1 for units, 2 for tens, 3 for hundreds, 4 for thousands), $t$ is the sequence decoding index, and $\alpha > 0$ is a scaling factor (with non-numeric tokens set to 1.0). This explicit credit assignment directs the gradient budget toward steering the macro-level spatial trajectory of the policy.

**3. Entropy-Gated Supervision: Filtering Unreliable Teacher Noise**
To prevent the student from over-amplifying low-confidence teacher predictions on ambiguous or visually deceptive targets, GUI-SD introduces an adaptive gate modulated by the teacher's step-wise Shannon entropy $H(p_T(\cdot \mid x_{\text{pri}}, y_{<t}))$. The gating weight is formulated as:
$$w^{\text{ent}}(t)=\exp\left(-\frac{H(p_{T}(\cdot\mid x_{\text{pri}},y_{<t}))}{\tau}\right)$$
where $\tau$ serves as a temperature scaling constant. When the teacher is highly confident and sharp (low entropy), $w^{\text{ent}}(t)$ approaches 1, providing strong, reliable supervision; conversely, when the teacher exhibits hesitation on complex ambiguous elements (high entropy), the gating factor exponentially suppresses the loss contribution. Multiplying both factors produces the composite token weight $w(t)=w^{\text{pos}}(t)\cdot w^{\text{ent}}(t)$, forming a noise-resilient and position-targeted optimization landscape.

### Loss & Training
The overall training objective of GUI-SD is computed along the student trajectory $y \sim P_S$ using the token-weighted reverse KL divergence:
$$\mathcal{L}(\theta)=\mathbb{E}_{y\sim P_{S}}\!\left[\frac{1}{|y|}\sum_{t=1}^{|y|}w(t)\cdot D_{\mathrm{KL}}\!\big(P_{S}(y_{t})\ \big\|\ P_{T}(y_{t})\big)\right]$$
During training, the teacher model is updated as an Exponential Moving Average (EMA) of the student policy with a decay coefficient of 0.95, maintaining smooth, non-oscillating supervisory distributions. Training is implemented using DeepSpeed ZeRO-2 for the student and ZeRO-3 for the teacher to optimize GPU memory. The policy is optimized with a linear learning rate schedule decaying from $2.5\times 10^{-6}$ to 0 over 1 epoch on approximately 7K curated ScaleCUA samples.

## Key Experimental Results

### Main Results
Evaluated on Qwen3-VL-Instruct-8B across six diverse GUI grounding benchmarks (ScreenSpot-v2, ScreenSpot-Pro, UI-Vision, OSWorld-G, OSWorld-G-Refine, MMBench GUI L2), GUI-SD consistently outperforms GRPO variants and prior SOTA grounding models while achieving substantial computational speedups.

| Dataset / Benchmark | Metric | Qwen3-VL Base | GRPO-Gaussian | GUI-SD (Ours) | Relative Gain |
|---|---|---|---|---|---|
| ScreenSpot-Pro (SSP) | Accuracy (%) | 53.6 | 57.4 | **60.7** | +7.1 |
| ScreenSpot-v2 (SS2) | Accuracy (%) | 93.2 | 94.0 | **95.1** | +1.9 |
| UI-Vision (UIV) | Accuracy (%) | 25.2 | 28.2 | **33.3** | +8.1 |
| OSWorld-G (OSW-G) | Accuracy (%) | 58.7 | 61.9 | **64.0** | +5.3 |
| OSWorld-G-Refine (OSW-GR) | Accuracy (%) | 67.4 | 70.0 | **70.9** | +3.5 |
| MMBench GUI L2 (MMG) | Accuracy (%) | 83.0 | 83.7 | **86.7** | +3.7 |
| **Benchmark Average (Avg.)** | Accuracy (%) | 63.5 | 65.9 | **68.4** | **+4.9** |
| **Training Time per Epoch** | Hours (8×A800) | - | 16.8 h | **4.2 h** | **~4× Speedup** |

### Ablation Study
Ablation experiments confirm the necessity of both visual privilege formulation (Table 3/12) and the entropy-guided optimization modules (Table 4).

| Configuration / Variant | SSP Overall Acc (%) | Hundreds-digit Acc (%) | Hard Subset Acc (%) | Note |
|---|---|---|---|---|
| Standard Reverse-KL Baseline (Uniform Weights) | 58.3 | 77.0 | 17.5 | Uniform token weighting |
| + Positional Credit Assignment ($w^{\text{pos}}$) only | 59.6 | 78.7 | 19.2 | High-order focus boosts hundreds accuracy (+1.7%) |
| + Entropy-Gated Supervision ($w^{\text{ent}}$) only | 59.2 | 78.0 | 19.9 | Robustness on hard subset improves (+2.4%) |
| **Full GUI-SD (Positional Credit + Entropy Gate)** | **60.7** | **79.7** | **21.1** | Complementary gains across all dimensions |
| *Comparison: Naive OPSD (Text Coordinate BBox)* | 55.6 | - | - | Severe collapse, entropy drops to 0.17 |
| *Comparison: Symmetric Self-Distillation (No Privilege)* | 53.0 | - | - | Lacks asymmetric context, underperforms base |

### Key Findings
- **Visual Privileged Guidance Prevents SFT Collapse**: Replacing text coordinate injection with a drawn bounding box and Gaussian soft-mask zoom increases teacher entropy from 0.17 to 0.50 while driving teacher accuracy to 99.6%, delivering dense and non-degenerate dark knowledge gradients.
- **Leading Coordinate Digits Govern Grounding Convergence**: Positional credit assignment directly lifts hundreds-digit prediction accuracy from 77.0% to 79.7%, which in turn drives overall benchmark performance; training curves demonstrate that GUI-SD locks in accurate coarse localization in far fewer steps than GRPO.
- **Superior Training Efficiency via Single Rollout**: Unlike GRPO methods that mandate sampling 8 parallel rollouts per sample for group advantage estimation (taking 16.8 hours/epoch), GUI-SD requires only a single rollout, shrinking wall-clock training time to 4.2 hours (~4× faster).

## Highlights & Insights
- **Decoupled Visual Privilege Formulation**: By translating ground-truth information into visual overlays with progressive spatial decay, the framework circumvents the copy-paste degeneration of textual prompts while preserving spatial uncertainty.
- **Clean Orthogonal Decomposition of Token Weights**: Multiplying coordinate geometric rank by statistical Shannon entropy provides an elegant, highly interpretable loss formulation that targets optimization budgets effectively.
- **Seamless Scalability Across Model Sizes**: The framework delivers consistent, monotonic accuracy gains on Qwen3-VL across 2B (+3.7%), 4B (+4.6%), and 8B (+7.1%) scales, demonstrating strong architectural generalizability without requiring massive parameter emergence.

## Limitations & Future Work
- **Model Family Scope**: The empirical validation focuses primarily on the Qwen3-VL model family; investigating other multimodal foundation architectures (such as InternVL or Llama-Vision) remains open.
- **Single-Step Grounding Scope**: Current experiments evaluate static single-turn element localization, leaving multi-step trajectory planning and sequential interactive agent execution for future exploration.
- **Mask Dependence on Axis-Aligned Bounding Boxes**: The Gaussian attenuation formulation assumes rectangular target bounding boxes and may require adaptation for arbitrary polygon or irregular UI components.

## Related Work & Insights
- **vs GRPO-based GUI Grounding (InfiGUI-R1, GUI-G2)**: RLVR approaches depend on multi-rollout exploration and struggle with sparse zero-reward deadlocks on difficult samples; GUI-SD leverages dense token-level self-distillation from a single rollout, yielding higher accuracy and a 4x reduction in training compute.
- **vs Text-based OPSD (Shenfeld et al., Qu et al.)**: Existing OPSD literature focuses on NLP reasoning via textual privilege; GUI-SD is the first to identify Distillation-to-SFT Collapse and Indiscriminate Optimization in vision-centric tasks, solving both via visual privileged guidance and entropy-guided weighting.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic exploration of on-policy self-distillation for GUI grounding, identifying key failure modes and proposing an elegant visual-entropy formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 representative GUI benchmarks, detailed per-category breakdowns, scaling studies, and thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous motivation, coherent technical narrative, and clearly articulated experimental insights.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly efficient, sample-frugal alternative to reinforcement learning for training next-generation GUI agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-Alignment via Black-Box On-Policy Distillation for Multimodal LLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft_to_rl_pre_alignment_via_black_box_on_policy_distillation_for_multimod/)
- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-alignment via Black-box On-policy Distillation for Multimodal RL](beyond_sft-to-rl_pre-alignment_via_black-box_on-policy_distillation_for_multimod.md)
- [\[NeurIPS 2026\] Visual-Advantage On-Policy Distillation for Vision-Language Models](visual-advantage_on-policy_distillation_for_vision-language_models.md)
- [\[CVPR 2026\] DRS-GUI: Dynamic Region Search for Training-Free GUI Grounding](../../CVPR2026/multimodal_vlm/drs-gui_dynamic_region_search_for_training-free_gui_grounding.md)
- [\[CVPR 2026\] GUI-SAGE: Enhancing GUI Automation with Self-Explanatory Learning](../../CVPR2026/multimodal_vlm/gui-sage_enhancing_gui_automation_with_self-explanatory_learning.md)

</div>

<!-- RELATED:END -->
