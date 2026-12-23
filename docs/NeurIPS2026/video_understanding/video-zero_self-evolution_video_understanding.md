---
title: >-
  [Paper Note] Video-Zero: Self-Evolution Video Understanding
description: >-
  [NeurIPS 2026][Video Understanding][Self-Evolution] Addressing the issue where full-video generation in video self-evolution exploits static cues and language priors, Video-Zero introduces an evidence-centered Questioner–Solver co-evolution framework that substantially boosts temporal grounding and video reasoning without any human annotations.
tags:
  - "NeurIPS 2026"
  - "Video Understanding"
  - "Self-Evolution"
  - "Temporal Grounding"
  - "Reinforcement Learning"
  - "Vision-Language Models"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/video-zero_self-evolution_video_understanding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/video-zero_self-evolution_video_understanding/) for clean math rendering, diagrams, and cross-venue search.

# Video-Zero: Self-Evolution Video Understanding

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14733](https://arxiv.org/abs/2605.14733)  
**OpenReview**: [https://openreview.net/forum?id=aoXXt7fcDl](https://openreview.net/forum?id=aoXXt7fcDl)  
**Code**: [https://github.com/Zzz99999/Video-Zero](https://github.com/Zzz99999/Video-Zero)  
**Area**: Video Understanding  
**Keywords**: Video Understanding, Self-Evolution, Temporal Grounding, Reinforcement Learning, Vision-Language Models  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/video-zero_self-evolution_video_understanding/](https://en.papernotes.org/NeurIPS2026/video_understanding/video-zero_self-evolution_video_understanding/)  

## TL;DR
Addressing the issue where full-video generation in video self-evolution exploits static cues and language priors, Video-Zero introduces an evidence-centered Questioner–Solver co-evolution framework that substantially boosts temporal grounding and video reasoning without any human annotations.

## Background & Motivation
Vision-language models (VLMs) have achieved rapid advances in reasoning capabilities, largely propelled by self-evolution frameworks powered by reinforcement learning and self-play. In an ideal self-evolution closed loop, the model assumes two complementary roles: a Questioner that generates challenging question-answer supervision from unlabeled data, and a Solver that learns from these signals and provides feedback. While this paradigm has proven remarkably effective in text-based mathematics and static image reasoning, extending it to video understanding introduces fundamental structural hurdles. Videos are long, dynamic, and spatiotemporally redundant, whereas the critical evidence required to resolve complex temporal reasoning is often sparse and localized within narrow temporal intervals.

Adapting existing self-evolution paradigms directly to the video domain reveals a core tension: an over-reliance on unconstrained full-video context and an isolated focus on question difficulty. When a Questioner generates questions directly from raw, unsegmented videos, queries frequently lack precise temporal-visual grounding. Solvers can often predict answers correctly merely by leveraging static visual cues, scene commonsense, or language priors. Compounding this issue, prior methods drive the Questioner almost exclusively with difficulty-based rewards to avoid trivially easy or impossible samples. However, in video understanding, a question deemed "difficult" by a model may merely stem from linguistic ambiguity or spurious correlations rather than genuine temporal reasoning demands. Chasing question difficulty alone incentivizes shortcut learning rather than temporal acuity.

To overcome these pitfalls, self-evolution in videos must transition from unconstrained full-video generation to localized temporal evidence grounding, anchoring both question generation and answer reasoning around genuine visual events. **Core idea: construct an evidence-centered Questioner–Solver co-evolution loop that anchors self-evolution on temporally localized evidence, where the Questioner explicitly discovers informative segments and produces grounded queries scored by learnability, video dependency, and evidence quality, while the Solver learns from consensus-derived temporal targets under a joint answer correctness and temporal alignment reward.**

## Method

### Overall Architecture
Video-Zero maintains two policies initialized from the same pretrained video VLM: a Questioner policy $\pi_Q$ and a Solver policy $\pi_S$. Both policies co-evolve iteratively over unlabeled raw videos. The overall system operates across five core stages: evidence span discovery, evidence-grounded question-answer generation, multi-dimensional question utility scoring, rollout consensus pseudo-labeling, and temporal alignment reinforcement learning, forming a closed-loop iterative optimization pipeline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabeled Raw Video Input"] --> B["Evidence-Driven Localized Generation<br/>Localize Key Evidence Spans Then Generate QA"]
    B --> C["Three-Dimensional Utility Reward Design<br/>Learnability + Video Dependency + Evidence Quality"]
    C --> D["Consensus Pseudo-Supervision & Alignment Learning<br/>Solver Rollout Targets & Temporal IoU Reward"]
    D --> E["Closed-Loop Role Co-Evolution<br/>Alternating GRPO Updates"]
```

### Key Designs

**1. Evidence-Driven Localized Generation: Transitioning from Full-Video Blur to Explicit Span Anchoring**
Standard video QA generation directly conditions on the entire video, allowing questions to drift away from critical events. Video-Zero factorizes the Questioner's generation distribution into a two-step conditional process:
$$\pi_Q(e, q, a^Q \mid v) = \pi_Q(e \mid v) \pi_Q(q, a^Q \mid v, e)$$
Given an unlabeled video $v$ of duration $T$, the Questioner first discovers and outputs structured temporal evidence spans $e = \{[t_k^s, t_k^e]\}_{k=1}^K$ (satisfying $0 \le t_k^s < t_k^e \le T$) accompanied by salient event descriptions. Only after the temporal evidence is explicitly established does the Questioner construct the question $q$ and reference answer $a^Q$ conditioned jointly on the video and the localized spans. This explicit conditioning grounds generation in concrete state transitions, eliminating hallucinated questions ungrounded in temporal dynamics.

**2. Three-Dimensional Utility Reward Design: Balancing Learnability, Video Necessity, and Evidence Quality**
To resolve the limitation that high difficulty does not guarantee high training utility, Video-Zero formulates a comprehensive utility objective $U_Q$ combining formatting, learnability, video dependency, and evidence quality:
$$r_Q = r_{\text{format}} + \underbrace{\left(r_{\text{learn}} + r_{\text{dep}} + r_{\text{evid}}\right)}_{U_Q}$$
- **Learnability Reward ($r_{\text{learn}}$)**: Assesses whether a generated question falls near the current Solver's learning frontier. Querying the Solver $m$ times under video input yields a majority-vote answer $\hat{a}$ with consistency score $c = \frac{1}{m}\sum_{j=1}^m \mathbf{1}[a_j = \hat{a}]$, giving $r_{\text{learn}} = \min(c, 1-c)$. This reward peaks at intermediate consistency, incentivizing questions that are challenging yet learnable.
- **Video-Dependency Reward ($r_{\text{dep}}$)**: Measures whether visual-temporal context is indispensable for solving the question. By sampling Solver responses under with-video and without-video conditions, the reward measures the accuracy margin with respect to the Questioner's answer $a^Q$:
$$\Delta_{\text{video}} = \frac{1}{m}\sum_{j=1}^m \mathbf{1}[a_j^{\text{with}} = a^Q] - \frac{1}{m}\sum_{j=1}^m \mathbf{1}[a_j^{\text{without}} = a^Q], \quad r_{\text{dep}} = \max(\Delta_{\text{video}}, 0)$$
A larger positive margin ensures the question cannot be resolved via language priors or answer biases, penalizing non-video shortcuts.
- **Evidence Quality Reward ($r_{\text{evid}}$)**: Combines span validity $s_{\text{span}}$, salient event presence $s_{\text{event}}$, and temporal cue specificity $s_{\text{temp}}$, penalizing degenerate spans that span across the full video without isolating informative moments.

**3. Consensus Pseudo-Supervision & Alignment Learning: Grounding Reasoning in Verified Spans**
Without ground-truth annotations, Solvers risk predicting correct answers via spurious non-temporal correlations. Video-Zero enforces evidence-aligned supervision through rollout consensus. Given a question, the current Solver generates $n_{\text{pl}} = 10$ rollouts, each outputting an answer and a supporting temporal interval $[t_s, t_e]$. The majority vote establishes pseudo answer label $\hat{y}$ with support ratio $s$. Samples are retained only within an intermediate confidence range $s \in [0.3, 0.8]$, pruning degenerate or noisy instances. Among rollouts agreeing with $\hat{y}$, the median start and end timestamps construct the consensus temporal target $\hat{\tau} = [\text{median}(t_s), \text{median}(t_e)]$. During training, the Solver outputs prediction $\hat{a}^p$ and span $\tau^p = [t_s^p, t_e^p]$, optimized via:
$$r_S = \mathbf{1}[\hat{a}^p = \hat{y}](1 + \alpha r_{\text{align}}), \quad r_{\text{align}} = \operatorname{IoU}(\tau^p, \hat{\tau}) \prod_{b \in \{s, e\}} \left[1 - \frac{|t_b^p - \hat{t}_b|}{T}\right]_{+}$$
with $\alpha = 0.5$. The multiplicative formulation grants the temporal alignment bonus only when the predicted answer is correct, coupling temporal IoU with boundary distance penalties to enforce both semantic and temporal alignment.

### Loss & Training
Video-Zero alternates optimization between roles. At iteration $t$, the fixed Solver $S_t$ serves as an evaluator to optimize Questioner $Q_{t+1}$. The updated Questioner generates dataset $\mathcal{D}_{t+1}$ on unlabeled videos, and pseudo targets derived from Solver rollouts train $S_{t+1}$. Optimization employs Group Relative Policy Optimization (GRPO) over $G$ sampled outputs per prompt:
$$A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$$
with a learning rate of $1 \times 10^{-6}$ and a KL penalty coefficient of 0.01. Training is conducted on 8 NVIDIA H20 GPUs taking approximately 7 hours per iteration. All training uses only 600 raw unlabeled videos sampled from Open-o3-Video, with all metadata and labels removed.

## Key Experimental Results

### Main Results
Video-Zero was evaluated across 13 benchmarks covering temporal grounding, long-video understanding, and complex video reasoning. The table below presents primary temporal grounding results on Qwen3-VL (metrics: mIoU and Recall R@K):

| Model Backbone | Method | ANet-RTL (mIoU) | ANet-RTL (R@0.5) | ActivityNet (mIoU) | Charades (mIoU) | NExT-GQA (GQA@0.3) | NExT-GQA (GQA@0.5) |
|---|---|---|---|---|---|---|---|
| **Qwen3-VL-4B-Instruct** | Base Model | 16.86 | 15.72 | 22.86 | 37.52 | 23.09 | 15.40 |
| | VisPlay (Iter 4) | 16.58 | 13.97 | 22.89 | 37.59 | 23.14 | 15.33 |
| | V-Zero (Iter 4) | 15.85 | 13.97 | 22.81 | 37.10 | 22.82 | 15.22 |
| | Video-Zero (Iter 1) | 20.86 | 20.09 | 24.23 | 38.75 | 31.66 | 20.80 |
| | Video-Zero (Iter 4) | 29.75 | 28.82 | 32.12 | 41.85 | 38.29 | 23.00 |
| | Video-Zero (Peak) | **29.75** | **28.82** | **32.59** | **41.85** | **38.29** | **23.25** |
| | *Peak Δ Gain* | *+12.89* | *+13.10* | *+9.73* | *+4.33* | *+15.20* | *+7.85* |
| **Qwen3-VL-8B-Instruct** | Base Model | 21.95 | 21.83 | 26.56 | 36.70 | 35.93 | 21.83 |
| | VisPlay (Iter 4) | 21.83 | 20.09 | 26.74 | 36.65 | 35.87 | 22.19 |
| | V-Zero (Iter 4) | 22.77 | 20.52 | 26.69 | 36.43 | 35.73 | 22.11 |
| | Video-Zero (Iter 4) | 26.19 | 24.45 | 29.87 | 37.34 | 39.60 | 24.26 |
| | Video-Zero (Peak) | **26.19** | **24.45** | **29.87** | **37.34** | **39.96** | **25.10** |
| | *Peak Δ Gain* | *+4.24* | *+2.62* | *+3.31* | *+0.64* | *+4.03* | *+3.27* |

On long-video and video reasoning benchmarks, Qwen3-VL-4B improved from 57.70 to 59.60 on LongVideoBench, from 57.56 to 61.56 on VideoMMMU, and from 19.05 to 22.62 on VideoMathQA. In cross-architecture evaluations, InternVL3.5-4B gained +11.19 on VideoMathQA and +4.80 on MMVU, demonstrating cross-model generalizability.

### Ablation Study
Component-level ablations on Qwen3-VL-4B evaluated at Iteration 4:

| Configuration | ANet-RTL (mIoU) | ActivityNet (mIoU) | Charades (mIoU) | NExT-GQA (GQA@0.3) | Video-MME-L (Acc) | VideoMMMU (Acc) | Note |
|---|---|---|---|---|---|---|---|
| **Video-Zero (Full)** | **29.75** | **32.12** | **41.85** | **38.29** | **53.60** | **61.56** | Full model achieves peak performance across all categories |
| Description-only Questioner | 17.70 | 23.59 | 37.85 | 20.94 | 52.70 | 57.89 | Lacks span guidance; grounding scores degrade sharply |
| w/o Video Dependency | 23.19 | 30.32 | 40.00 | 38.23 | 51.90 | 58.78 | Generates language-exploitable queries, degrading visual grounding |
| w/o Evidence Quality | 28.24 | 31.28 | 38.38 | 38.59 | 52.00 | 58.78 | Yields overly broad, degenerate temporal spans |
| w/o Learnability | 22.80 | 29.64 | 39.33 | 36.50 | 52.90 | 60.11 | Difficulty drifts outside learning frontier, reducing sample efficiency |
| w/o Temporal Reward | 14.72 | 20.91 | 36.88 | 26.44 | 52.30 | 57.00 | Suffers largest degradation; Solver exploits non-temporal shortcuts |
| Frozen Questioner | 26.95 | 30.28 | 40.24 | 37.42 | 51.40 | 57.67 | Static dataset generation underperforms iterative co-evolution |

### Key Findings
- **Temporal Alignment Reward Is Indispensable**: Removing the Solver's temporal alignment reward (w/o Temporal Reward) causes ANet-RTL mIoU to collapse from 29.75 to 14.72 (below the base model's 16.86), proving that rewarding answer correctness alone induces reliance on static visual shortcuts.
- **Iterative Co-Evolution Drives Progressive Specialization**: Over iterations, the Questioner produces queries with increasingly higher video dependency ($\Delta_{\text{video}}$ increases from +7.5 in Iter 1 to +19.0 in Iter 5), while the base Solver's accuracy on newer question sets drops from 59.0% to 33.0%, confirming adaptive difficulty progression.
- **Robustness Across Budgets and Data Scales**: Video-Zero achieves steady self-evolution with only 600 raw videos, scaling to 36.44 average grounding score at 2K videos, while maintaining consistent performance gains across 32, 64, and 128-frame input budgets.

## Highlights & Insights
- **Organizing Self-Evolution around Temporal Evidence**: Prior multimodal self-evolution frameworks (such as V-Zero and VisPlay) inherited the text domain's preoccupation with difficulty alone, ignoring temporal sparsity. Video-Zero explicitly conditions generation on localized temporal spans, systematically preventing queries from drifting into ungrounded hallucinations.
- **Differential Rollout to Isolate Visual Shortcuts**: Employing the accuracy delta between "with-video" and "blind" conditions provides an elegant, compute-efficient objective proxy for visual necessity.
- **Self-Calibrated Consensus without External Teachers**: Relying on multiple Solver rollouts and median aggregation creates a reliable pseudo-labeling pipeline that bootstraps high-precision temporal targets from scratch.

## Limitations & Future Work
- **Exploration at Larger Model Scales**: Due to GPU compute budgets, the self-evolution loop was evaluated on 4B–8B parameter regimes. Validating scaling behaviors on 32B+ or 70B+ architectures remains a valuable avenue for future research.
- **Pseudo-Label Noise in Late Iterations**: As question difficulty escalates in iterations 4 and 5, unverified consensus pseudo-label accuracy drops from 64.5% to 37.5%, causing saturation on several benchmarks. Integrating self-reflective verification could further filter noisy supervision in later rounds.

## Related Work & Insights
- **vs V-Zero / VisPlay**: These self-evolution methods query models on full visual contexts and prioritize adversarial difficulty rewards, which in videos frequently favor language-prior exploits. Video-Zero grounds queries in temporal intervals and filters non-video dependencies.
- **vs Video-R1 / Time-R1**: Recent temporal post-training works depend on curated video QA annotations, cold-start reasoning traces, or task-specific rule engines. Video-Zero establishes a completely annotation-free self-evolution pipeline directly on unlabeled raw videos.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Identifies evidence grounding as the core bottleneck of video self-evolution and proposes an elegant co-evolution framework]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across 13 diverse benchmarks, 4 model families, with extensive ablations and diagnostic analyses]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, rigorous mathematical formulation, and coherent technical narrative]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, annotation-free blueprint for advancing temporal perception in video VLMs]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] META: Meta Evolution of Tool Trajectory Adaptation for Long-Video Understanding](../../CVPR2026/video_understanding/meta_meta_evolution_of_tool_trajectory_adaptation_for_long-video_understanding.md)
- [\[ECCV 2026\] Reflect-R1: Evidence-Driven Reflection for Self-Correction in Long Video Understanding](https://en.papernotes.org/ECCV2026/video_understanding/reflect-r1_evidence-driven_reflection_for_self-correction_in_long_video_understa/)
- [\[NeurIPS 2026\] COPRA: Conditional Parameter Adaptation with Reinforcement Learning for Video Anomaly Detection](https://en.papernotes.org/NeurIPS2026/video_understanding/copra_conditional_parameter_adaptation_with_reinforcement_learning_for_video_ano/)
- [\[NeurIPS 2026\] EVA-Cap: Optimizing Audiovisual Video Captioning via Event-Centric Alignment](https://en.papernotes.org/NeurIPS2026/video_understanding/eva_cap_optimizing_audiovisual_video_captioning_via_event_centric_alignment/)
- [\[NeurIPS 2026\] Controllable Multi-label Video Safety Detection via Adaptive Tversky Policy Optimization](https://en.papernotes.org/NeurIPS2026/video_understanding/controllable_multi_label_video_safety_detection_via_adaptive_tversky_policy_opti/)

</div>

<!-- RELATED:END -->
