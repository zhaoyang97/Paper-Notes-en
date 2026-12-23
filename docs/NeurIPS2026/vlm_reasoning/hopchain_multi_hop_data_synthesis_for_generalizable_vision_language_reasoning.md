---
title: >-
  [Paper Note] HopChain: Multi-Hop Data Synthesis for Generalizable Vision-Language Reasoning
description: >-
  [NeurIPS 2026][vlm_reasoning][Multi-Hop Reasoning] Synthesizes logically chained multi-hop reasoning data with deterministic numerical answers for RLVR, enforcing continuous visual re-grounding across long CoT and improving 20 of 24 benchmarks.
tags:
  - NeurIPS 2026
  - vlm_reasoning
  - Multi-Hop Reasoning
  - Vision-Language Models
  - RLVR
  - Long Chain-of-Thought
date: 2026-10-30
content_hash: 4d08388558e44802
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/hopchain_multi_hop_data_synthesis_for_generalizable_vision_language_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/hopchain_multi_hop_data_synthesis_for_generalizable_vision_language_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# HopChain: Multi-Hop Data Synthesis for Generalizable Vision-Language Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2603.17024](https://arxiv.org/abs/2603.17024)  
**Area**: VLM Reasoning  
**Keywords**: Vision-Language Reasoning, Multi-Hop Data Synthesis, RLVR, Long Chain-of-Thought, Visual Re-Grounding  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/hopchain_multi_hop_data_synthesis_for_generalizable_vision_language_reasoning/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/hopchain_multi_hop_data_synthesis_for_generalizable_vision_language_reasoning/)  

## TL;DR
HopChain proposes a scalable multi-hop data synthesis framework for reinforcement learning with verifiable rewards (RLVR), enforcing continuous visual re-grounding across long reasoning chains and boosting performance on 20 out of 24 multimodal benchmarks.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has achieved substantial progress in training vision-language models (VLMs) to generate long chain-of-thought (CoT) solutions for complex multimodal reasoning tasks. By rewarding correct deterministic answers, models learn to break down challenging mathematical and logical problems into step-by-step reasoning paths. However, deeper analysis of long-CoT reasoning reveals a critical vulnerability: current VLMs frequently collapse in fine-grained visual reasoning scenarios. As reasoning trajectories lengthen, models exhibit diverse failure modes, including subtle perceptual misjudgments, reasoning disconnects, inaccurate factual priors, and evidential drift. Because intermediate reasoning steps depend on earlier observations, a minor perceptual or inferential error introduced early in the chain inevitably compounds into a completely incorrect final response.

The core tension underlying these compounding failures lies in the structure of prevailing multimodal RLVR training datasets. Most existing vision-language training data does not require reasoning chains that consistently depend on visual evidence throughout the reasoning process. Instead, typical queries only demand an initial, coarse visual inspection, after which the remainder of the solution degenerates into purely textual or mathematical deduction. Furthermore, loosely coupled questions often permit language-only shortcuts that allow models to bypass fine-grained visual examination altogether. Consequently, the compounding weaknesses of long-CoT reasoning remain largely unexposed and unpenalized during training. Simply scaling existing mathematical or conventional VQA datasets fails to incentivize models to repeatedly inspect and re-ground visual evidence at every step of a multi-hop derivation.

To overcome this fundamental limitation, training data must be structurally engineered so that consecutive reasoning steps are tightly coupled and strictly conditioned on prior visual discoveries. **Core idea: HopChain synthesizes logically chained multi-hop queries that intertwine perception-level and instance-chain transitions, where earlier hops establish the instances, sets, or conditions required by subsequent hops, all terminating in unambiguous numerical answers for RLVR to enforce continuous visual re-grounding.**

## Method

### Overall Architecture
HopChain is a scalable data synthesis framework designed to generate multi-hop vision-language reasoning problems from unannotated natural images. The pipeline operates across four strictly orchestrated stages: semantic category identification using a frontier thinking VLM, fine-grained instance segmentation and localization via SAM3, chained multi-hop query generation combining instance-chain and perception-level transitions, and human-in-the-loop ground-truth verification coupled with model-based difficulty calibration. The resulting dataset provides a dense, verifiable training signal for post-training reinforcement learning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    RawImg["Raw Image Input"] --> Stage1["Category Identification<br/>Qwen3-VL enumerates semantic entity categories"]
    Stage1 --> Stage2["Instance Segmentation<br/>SAM3 segments candidate bounding boxes and masks"]
    Stage2 --> Stage3["Multi-Hop Query Generation<br/>Chaining perception-level and instance-chain hops"]
    Stage3 --> Stage4["Annotation & Calibration<br/>4-annotator consensus + weaker-model filtering"]
    Stage4 --> RLVR["RLVR Optimization<br/>SAPO-based policy training on hybrid datasets"]
```

### Key Designs

**1. Multi-Hop Reasoning Formalization: Intertwined Dual Hops and Verifiable Numerical Answers**

To eliminate language shortcuts and force genuine multi-step visual reasoning, HopChain formalizes queries across three reasoning levels: Level 1 covers single-object perception (identifying attributes such as color, shape, text, or location), Level 2 covers multi-object relational reasoning (spatial relations, comparative sizing, or conditional counting), and Level 3 chains multiple Level 1 and Level 2 steps into a single logically dependent query.

Within a Level 3 query, consecutive reasoning steps must tightly combine two complementary hop dynamics: **perception-level hops**, where the reasoning mode switches between single-object attribute inspection and multi-object relational reasoning while remaining grounded in the current context; and **instance-chain hops**, where the target entity of step $k$ can only be discovered through the spatial, contextual, or comparative criteria established by step $k-1$ (e.g., entity $A \rightarrow B \rightarrow C$). Furthermore, every query is constrained to terminate in an unambiguous integer answer. Because intermediate deductions directly determine the objects and operations evaluated in the final step, achieving the correct final number requires faithful execution of the entire reasoning chain, perfectly aligning with verifiable reward reinforcement learning.

**2. Hierarchical Filtering and Grounded Synthesis Pipeline**

To ensure high visual complexity and avoid trivial queries, HopChain implements a multi-stage filtering and generation pipeline. Raw images undergo a two-tier screening process: an advanced visual model (Qwen3-VL-235B-A22B-Thinking) first evaluates a small image subset to select perceptually challenging scenes involving occlusions, dense object clusters, fine-grained distinctions, and complex lighting. These selections serve as supervised fine-tuning data to train a lightweight filter model (Qwen3-VL-30B-A3B-Thinking) that coarsely screens millions of unannotated images, after which candidate survivors are verified by a final pass with the large model.

During query generation, Qwen3-VL-235B-A22B-Thinking receives combinations of 3 to 6 segmented instances alongside cropped reference patches to identify localized visual features. Crucially, the generator prompt strictly prohibits any mention of bounding boxes, segmentation masks, or coordinate prompts; the synthesized question must describe objects solely through natural visual and relational language observable in the original raw image. In the verification phase, four annotators independently solve each query; questions lacking unanimous numerical agreement or containing ambiguous references are immediately discarded. Finally, a weaker model samples eight responses per query: queries solved with 100% accuracy are filtered out as too easy, leaving 6k–8k challenging, calibrated multi-hop queries per model scale.

**3. Soft Adaptive Policy Optimization for Stable Long-CoT RLVR**

The synthesized multi-hop dataset is combined with an equal proportion of verified mathematical reasoning data to conduct RLVR training. In vision-language RLVR, the objective is to maximize the expected verifiable reward:

$$J(\pi) = \mathbb{E}_{(\boldsymbol{I}, \boldsymbol{q}, \boldsymbol{a}) \sim \mathcal{D}, \boldsymbol{o} \sim \pi(\cdot \mid \boldsymbol{I}, \boldsymbol{q})}[R(\boldsymbol{o}, \boldsymbol{a})], \quad R(\boldsymbol{o}, \boldsymbol{a}) = \begin{cases} 1.0 & \text{if } \texttt{is\_equivalent}(\boldsymbol{o}, \boldsymbol{a}), \\ 0.0 & \text{otherwise.} \end{cases}$$

To prevent optimization instability and training collapse caused by standard hard clipping in algorithms like GRPO or GSPO, HopChain employs Soft Adaptive Policy Optimization (SAPO). SAPO replaces rigid clipping bounds with a smooth temperature-controlled sigmoid gate that dynamically regulates gradient scaling across positive and negative token advantages:

$$\mathcal{J}(\theta) = \mathbb{E}_{(\boldsymbol{I},\boldsymbol{q},\boldsymbol{a})\sim\mathcal{D},\{\boldsymbol{o}_i\}_{i=1}^G\sim\pi_{\text{old}}}\left[\frac{1}{G}\sum_{i=1}^G\frac{1}{|\boldsymbol{o}_i|}\sum_{t=1}^{|\boldsymbol{o}_i|} f_{i,t}\left(r_{i,t}(\theta)\right)\hat{A}_{i,t}\right]$$

where the importance sampling ratio is $r_{i,t}(\theta) = \frac{\pi_\theta(\boldsymbol{o}_{i,t} \mid \boldsymbol{I}, \boldsymbol{q}, \boldsymbol{o}_{i,<t})}{\pi_{\theta_{\text{old}}}(\boldsymbol{o}_{i,t} \mid \boldsymbol{I}, \boldsymbol{q}, \boldsymbol{o}_{i,<t})}$ and the soft gating function is $f_{i,t}(x) = \sigma(\tau_{i,t}(x-1)) \cdot \frac{4}{\tau_{i,t}}$, switching between temperatures $\tau_{\text{pos}}$ and $\tau_{\text{neg}}$ based on the sign of the normalized advantage $\hat{A}_{i,t}$. This formulation ensures balanced, stable policy updates throughout extended reasoning sequences.

### A Worked Example
Consider an example from a cluttered desk scene synthesized by HopChain:
1. **Hop 1 (Level 1 Single-Object Perception)**: Locate the mechanical pencil with a red pocket clip lying closest to the blue notebook;
2. **Hop 2 (Level 2 Multi-Object Relational Reasoning)**: Trace the direction pointed to by the tip of that mechanical pencil, and count all sticky notes situated along this vector before reaching the laptop edge;
3. **Hop 3 (Level 1 Attribute Identification)**: Among those counted sticky notes, identify the one bearing a handwritten phone number, and count the total number of digits written in green ink;
4. **Hop 4 (Arithmetic Termination)**: Multiply this digit count by the total number of USB thumb drives visible on the desk to produce the final answer.

Each hop forces the model to use the visual entity derived in the preceding step as the geometric or contextual anchor for the subsequent inspection, making language shortcuts impossible and grounding every intermediate step in visual evidence.

## Key Experimental Results

### Main Results
The authors conduct comprehensive evaluations across 24 multimodal benchmarks spanning STEM and Puzzle, General VQA, Text Recognition and Document Understanding, and Video Understanding using Qwen3.5-35B-A3B and Qwen3.5-397B-A17B. The baseline models include the post-SFT checkpoint (Before RLVR), standard RLVR on original data alone (RLVR w/o Multi-Hop), and joint RLVR incorporating HopChain multi-hop data (RLVR w/ Multi-Hop).

| Model Scale | Benchmark | Before RLVR | RLVR w/o Multi-Hop | RLVR w/ Multi-Hop | Net Gain over Baseline |
|---|---|---|---|---|---|
| **Qwen3.5-35B-A3B** | MathVision | 61.97 | 73.71 | **76.05** | +2.34 |
| | MMMU Pro | 66.07 | 69.25 | **70.64** | +1.39 |
| | BabyVision | 14.95 | 21.91 | **22.68** | +0.77 |
| | EMMA (mini) | 41.88 | 53.00 | **58.00** | +5.00 |
| | LogicVista | 63.85 | 74.66 | **75.56** | +0.90 |
| | RealWorldQA | 75.42 | 78.17 | **79.35** | +1.18 |
| | CharXiv | 61.30 | 69.00 | **73.10** | +4.10 |
| | InfoVQA_VAL | 86.81 | 87.44 | **90.17** | +2.73 |
| | VideoMMMU | 70.67 | 73.33 | **74.78** | +1.45 |
| | MMVU (COT) | 63.70 | 65.80 | **68.90** | +3.10 |
| **Qwen3.5-397B-A17B** | MathVision | 77.38 | 81.68 | **83.71** | +2.03 |
| | MMMU Pro | 73.03 | 75.06 | **76.47** | +1.41 |
| | BabyVision | 17.01 | 28.61 | **32.22** | +3.61 |
| | ZeroBench | 3.00 | 4.00 | **8.00** | +4.00 |
| | EMMA (mini) | 58.13 | 66.25 | **69.00** | +2.75 |
| | RealWorldQA | 79.87 | 79.87 | **81.70** | +1.83 |
| | CharXiv | 70.00 | 74.60 | **77.20** | +2.60 |
| | InfoVQA_VAL | 90.42 | 90.83 | **92.20** | +1.37 |
| | Video-MME (w/o sub) | 76.56 | 78.30 | **80.41** | +2.11 |
| | VideoMMMU | 76.67 | 78.89 | **80.00** | +1.11 |

### Ablation Study
To investigate whether preserving complete multi-hop chains is necessary during RLVR training, an ablation on Qwen3.5-35B-A3B compares full multi-hop queries against half-chain queries (RLVR w/ Half-Multi-Hop, keeping only the latter half) and single-step queries (RLVR w/ Single Hop, retaining only the final hop) across five representative benchmarks.

| Training Query Setting | 5-Benchmark Average | MathVision | MMMU Pro | RealWorldQA | ERQA | VideoMMMU | Structural Takeaway |
|---|---|---|---|---|---|---|---|
| **RLVR w/ Multi-Hop (Full Chain)** | **70.4** | **76.05** | **70.64** | **79.35** | **51.38** | **74.78** | Complete dependency chain enforcing step-by-step re-grounding |
| RLVR w/ Half-Multi-Hop (Half Chain) | 66.7 | 74.32 | 68.10 | 77.80 | 44.50 | 68.80 | Truncating early hops degrades long-range visual context tracking |
| RLVR w/ Single Hop (Final Step Only) | 64.3 | 73.50 | 66.80 | 76.50 | 38.20 | 66.50 | Degenerates to single-step VQA; multi-hop reasoning gains vanish |

### Key Findings
- **Chained Dependency Is Indispensable**: Truncating or simplifying the multi-hop queries drops the 5-benchmark average score from 70.4 to 66.7 and 64.3, confirming that the improvements stem from enforcing chained visual dependencies rather than superficial exposure to complex query phrasing.
- **Cross-Domain and Cross-Modal Transfer**: Although HopChain queries are synthesized exclusively from static 2D images, performance improves on 5 out of 6 video benchmarks across both model scales (e.g., +2.11 on Video-MME, +3.10 on MMVU), demonstrating robust cross-modal transfer of step-by-step visual grounding.
- **Amplified Gains on Ultra-Long CoT**: Binned analysis by response token length reveals that multi-hop RLVR gains increase monotonically with reasoning length, surpassing a 50-point accuracy advantage over the baseline in the ultra-long-CoT regime on Qwen3.5-397B-A17B.

## Highlights & Insights
- **Reconciling Complex Visual Reasoning with Deterministic Verifiable Rewards**: By channeling multi-step entity transitions into an exact integer calculation, HopChain preserves deep visual reasoning without resorting to noisy LLM-as-a-judge evaluators.
- **Proxy Synthesis Elicits Generalizable Metacognitive Grounding**: The training queries are completely task-agnostic, yet they significantly boost performance on domain-specific STEM, document understanding, and video benchmarks, proving that forcing step-wise visual re-grounding acts as a generalizable reasoning prior.
- **Difficulty Calibration Avoids RL Entropy Collapse**: Using weaker-model consensus filtering to eliminate trivial samples guarantees that over half of the dataset falls into the partially correct regime, maximizing policy gradient information during RLVR rollouts.

## Limitations & Future Work
- **Reliance on Instance Segmentation Masks**: HopChain relies fundamentally on SAM3 to extract discrete instance masks. Consequently, continuous physical phenomena, abstract diagrams without discrete entities, or fluid textures (e.g., smoke, reflections, optical flows) cannot be processed by the current synthesis pipeline.
- **Computational and Annotation Overhead**: The multi-tiered pipeline requires inference from 235B thinking VLMs alongside strict 4-annotator human consensus, creating noticeable resource overhead when scaling to tens of thousands of samples.
- **Future Directions**: Exploring segmentation-free chained reasoning protocols—such as continuous spatial tracking, keypoint trajectories, or abstract visual primitive transformations—to extend verifiable multi-hop RLVR into dynamic physical and embodied environments.

## Related Work & Insights
- **vs CLEVR / GQA**: Synthetic diagnostic benchmarks like CLEVR rely on synthetic 3D shapes in simulated environments, creating a severe domain gap with natural scenes. HopChain directly grounds complex compositional reasoning in natural photography using modern foundation models.
- **vs Point-RFT / VLM-R3**: Recent works introduce explicit bounding-box coordinate rewards or intermediate perception tokens to guide spatial grounding. In contrast, HopChain demonstrates that purely black-box numerical outcome supervision under RLVR naturally induces rigorous visual re-grounding when the underlying query structure enforces strict logical dependencies.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant formalization of multi-hop vision-language reasoning with dual-hop chaining and verifiable numerical termination.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 24 diverse benchmarks on two frontier model scales, accompanied by in-depth length binning and error attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, linking long-CoT failure modes directly to synthetic data design and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Provides a scalable, benchmark-agnostic data synthesis blueprint for post-training reasoning VLMs with verifiable rewards.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] CRIT: Graph-Based Automatic Data Synthesis to Enhance Cross-Modal Multi-Hop Reasoning](../../CVPR2026/vlm_reasoning/crit_graph-based_automatic_data_synthesis_to_enhance_cross-modal_multi-hop_reaso.md)
- [\[ICLR 2026\] ReWatch-R1: Boosting Complex Video Reasoning in Large Vision-Language Models through Agentic Data Synthesis](../../ICLR2026/vlm_reasoning/rewatch-r1_boosting_complex_video_reasoning_in_large_vision-language_models_thro.md)
- [\[NeurIPS 2026\] SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning](spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning.md)
- [\[NeurIPS 2026\] VLRS-Bench: A Vision-Language Reasoning Benchmark for Remote Sensing](vlrs-bench_a_vision-language_reasoning_benchmark_for_remote_sensing.md)
- [\[NeurIPS 2026\] ThinkJEPA: Empowering Latent World Models with Large Vision–Language Reasoning Models](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/thinkjepa_empowering_latent_world_models_with_large_vision-language_reasoning_mo/)

</div>

<!-- RELATED:END -->
