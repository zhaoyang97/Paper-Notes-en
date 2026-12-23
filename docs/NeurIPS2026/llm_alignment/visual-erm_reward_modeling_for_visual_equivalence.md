---
title: >-
  [Paper Note] Visual-ERM: Reward Modeling for Visual Equivalence
description: >-
  [NeurIPS 2026][LLM Alignment][Visual Equivalence] Proposes Visual-ERM, a multimodal generative reward model that evaluates vision-to-code quality directly in the rendered image space with fine-grained and task-agnostic feedback, improving Qwen3-VL-8B by +8.4 on chart-to-code and substantially boosting test-time reflection.
tags:
  - "NeurIPS 2026"
  - "LLM Alignment"
  - "Visual Equivalence"
  - "Multimodal Reward Model"
  - "Reinforcement Learning"
  - "Vision-to-Code"
  - "Test-Time Scaling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_alignment/visual-erm_reward_modeling_for_visual_equivalence/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_alignment/visual-erm_reward_modeling_for_visual_equivalence/) for clean math rendering, diagrams, and cross-venue search.

# Visual-ERM: Reward Modeling for Visual Equivalence

**Conference**: NeurIPS 2026  
**arXiv**: [2603.13224](https://arxiv.org/abs/2603.13224)  
**OpenReview**: [https://openreview.net/forum?id=eAUzimU47c](https://openreview.net/forum?id=eAUzimU47c)  
**Code**: [https://github.com/InternLM/Visual-ERM](https://github.com/InternLM/Visual-ERM)  
**Area**: Alignment & RLHF  
**Keywords**: Visual Equivalence, Multimodal Reward Model, Reinforcement Learning, Vision-to-Code, Test-Time Scaling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_alignment/visual-erm_reward_modeling_for_visual_equivalence/](https://en.papernotes.org/NeurIPS2026/llm_alignment/visual-erm_reward_modeling_for_visual_equivalence/)  

## TL;DR
Proposes Visual-ERM, a multimodal generative reward model that evaluates vision-to-code quality directly in the rendered image space with fine-grained and task-agnostic feedback, improving Qwen3-VL-8B by +8.4 on chart-to-code and substantially boosting test-time reflection.

## Background & Motivation
Vision-to-code tasks represent an indispensable foundational capability of Large Vision Language Models (LVLMs), requiring models to translate structured visual inputs—such as charts, tables, and vector graphics—into executable Python code, Markdown/HTML markup, or SVG sources. While supervised fine-tuning (SFT) has achieved preliminary success in these domains, it suffers from heavy reliance on expensive manual annotations and struggles with out-of-distribution generalization. Reinforcement learning (RL) has emerged as the standard paradigm to unlock capabilities beyond imitation; however, the success of RL hinges strictly on whether the underlying reward signal accurately reflects the true rendering quality.

Existing reward mechanisms for vision-to-code fall into two problematic extremes. On one hand, text-based metrics such as string edit distance and Tree-Edit-Distance Similarity (TEDS) operate strictly on predicted source code, entirely ignoring final visual rendering and penalizing code equivalence variants while remaining blind to severe layout collapses or numeric misalignment. On the other hand, vision-encoder similarities such as DINO or CLIP match patch representations pre-trained for semantic invariance, making them insensitive to small yet crucial spatial shifts, bar order permutations, or numeric label corruptions, while collapsing feedback into an uninterpretable scalar. When policies are optimized against these proxies, reward curves saturate rapidly through reward hacking, leaving actual rendered image fidelity unimproved or even degraded.

A reliable reward model for vision-to-code must simultaneously fulfill four essential properties: visual fidelity verification, fine-grained sensitivity, interpretable error localization, and task-agnostic generality. **Core idea: build Visual-ERM, a multimodal generative reward model that inspects reference and rendered prediction image pairs to produce structured, fine-grained discrepancy descriptions and severities, which dual-serve as normalized scalar rewards for GRPO reinforcement learning and natural-language critiques for test-time self-reflection.**

## Method

### Overall Architecture
The Visual-ERM framework centers on fine-grained discrepancy judgment in the rendered visual space and its dual deployment. Given structured visual inputs (charts, tables, or SVGs), the policy model generates candidate code, which is compiled or rendered back into images using task-specific renderers. Visual-ERM takes both the reference image and rendered candidate image as inputs, producing structured discrepancy annotations (error category, severity, bounding location, and descriptive diagnosis). This output is aggregated and normalized into a bounded scalar reward combined with an execution check during policy optimization under GRPO, while serving as explicit natural-language guidance during inference for iterative reflection and revision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-task Visual Code Input<br/>(Chart / Table / SVG)"] --> B["Multi-Source Multi-Task Discrepancy Dataset<br/>Targeted Edits and Natural Inferences"]
    B --> C["Multimodal Generative Reward Modeling<br/>Structured Discrepancies and Bounded Rewards"]
    C -->|Policy Optimization| D["GRPO Reinforcement Learning<br/>Render-Success and Visual Equivalence Rewards"]
    C -->|Inference Refinement| E["Test-Time Fine-Grained Reflection<br/>Iterative Self-Revision via Natural Language Feedback"]
    D --> F["High-Fidelity Code Outputs"]
    E --> F
```

### Key Designs

**1. Multi-Source Multi-Task Discrepancy Dataset: Covering Realistic Error Distributions with Structured Grounding**
To ensure the reward model generalizes across diverse failure modes, the authors curate a comprehensive discrepancy dataset $\mathcal{D}_{\text{reward}}$ spanning Chart-to-Code (104K), Table-to-Markdown (125K), and SVG-to-Code (111K), totaling ~340K instances. The candidate predictions are constructed via two complementary pipelines: high-capacity models perform targeted edits on ground-truth code to inject systematic errors across structural, data, textual, and stylistic axes, while weaker models produce natural inference rollouts to capture practical parsing failures encountered during RL exploration. The paired images are annotated by an advanced model into structured tuples $a = \{(\text{category}, \text{severity}, \text{location}, \text{description})_k\}_{k=1}^K$, followed by strict rendering-consistency checks and structural verification against ground-truth code to filter hallucinated critiques.

**2. Multimodal Generative Reward Modeling: Transforming Discrete Defect Severities into Bounded Rewards**
Built upon Qwen3-VL-8B-Instruct, Visual-ERM is trained as a task-agnostic conditional generator $f_{\theta_{\text{ERM}}}(a \mid x, \hat{y}_{\text{img}})$ using token-level negative log-likelihood loss:
$$\mathcal{L}(\theta_{\text{ERM}}) = \mathbb{E}_{(m, x, \hat{y}_{\text{img}}, a) \sim \mathcal{D}_{\text{reward}}} \left[ -\sum_{t=1}^T \log f_{\theta_{\text{ERM}}}(a_t \mid x, \hat{y}_{\text{img}}, a_{<t}) \right]$$
For reinforcement learning deployment, the model calculates a render-success reward $r_{\text{rsr}} \in \{0, 1\}$ to penalize compilation failures. For executable outputs, it aggregates predicted error severities $\mathrm{S}_{\textsc{verm}} = \sum_{k=1}^K s_k$, normalizes within task batch $\mathcal{T}$, and clips the result to derive a bounded reward:
$$r_{\textsc{verm}} = \mathrm{clip}\left(1 - \frac{\mathrm{S}_{\textsc{verm}}}{\max_{j \in \mathcal{T}} \mathrm{S}_{\textsc{verm}}^{(j)} + \epsilon}, \, 0, \, 1\right)$$
The combined reward $r = r_{\text{rsr}} + r_{\textsc{verm}}$ supervises policy optimization via Group Relative Policy Optimization (GRPO) with a KL divergence anchor, effectively bypassing the reward-hacking vulnerabilities of coarse patch-level visual encoders.

**3. Test-Time Fine-Grained Reflection: Driving Iterative Refinement via Explicit Natural Language Critiques**
Unlike scalar rewards that leave generative policies unaware of specific defects during inference, Visual-ERM outputs decomposed discrepancy descriptions $f^{(t)}$ alongside quantitative scores. When initial code candidate $y^{(0)}$ scores below a target threshold, the policy model does not require parameter updates; instead, it iteratively refines its generation conditioned on the original visual input $x$, the previous code draft $y^{(t)}$, and the visual critique $f^{(t)}$:
$$y^{(t+1)} \sim \pi_{\theta}\left(\cdot \mid x, \, y^{(t)}, \, f^{(t)}\right)$$
This transforms opaque trial-and-error self-reflection into verifiable, targeted post-editing, enabling the policy to pinpoint and correct misaligned coordinates, missing table cells, or distorted vector paths across successive rounds.

### Loss & Training
Policy optimization uses the GRPO algorithm with 8 rollouts sampled per input prompt, a batch size of 256, and a learning rate of $1 \times 10^{-6}$. Visual-ERM itself is fine-tuned using LLaMA-Factory with a learning rate of $1 \times 10^{-5}$ and batch size of 32 for 3 epochs. In terms of computational efficiency, Visual-ERM (8B) achieves a per-step training latency of 0.17 hours, notably faster than DINOv2-large (0.3B) at 0.24 hours per step, as DINO requires segmenting high-resolution images into multiple sub-patches while Visual-ERM natively handles full image inputs.

## Key Experimental Results

### Main Results
The primary experiments evaluate policy models across Chart-to-Code (ChartMimic Direct/Customized), Table-to-Markdown (OmniDocBench v1/v1.5 and olmOCRBench), and SVG-to-Code (UniSVG).

| Task / Benchmark | Metric | Qwen3-VL-8B Baseline | ++ RL (DINO) | ++ RL (Visual-ERM) | Relative Gain |
|---|---|---|---|---|---|
| ChartMimic (Direct) | Overall Score | 67.7 | 76.5 | **79.5** | +11.8 |
| ChartMimic (Direct) | Exec_rate (%) | 82.2 | 90.8 | **92.5** | +10.3 |
| ChartMimic (Customized) | Overall Score | 71.6 | 75.8 | **76.5** | +4.9 |
| ChartMimic (Combined) | Avg Score | 69.6 | 76.1 | **78.0** | +8.4 |
| OmniDocBench Table | TEDS (Structure+Content) | 78.9 | 62.2 | **81.4** | +2.5 |
| OmniDocBench Table | Edit-Dist (↓) | 23.2 | 37.0 | **20.7** | -2.5 |
| OmniDocBench-v1.5 Table | TEDS | 72.7 | 61.1 | **75.4** | +2.7 |
| olmOCRBench Table | TA Accuracy | 75.3 | 71.7 | **78.1** | +2.8 |
| UniSVG (ISVGEN Vector) | Aggregated Score | 87.9 (VinciCoder) | 86.3 | **91.6** | +3.7 |

### Ablation Study
To isolate reward modeling capability on fine-grained visual discrepancy detection, the authors introduce VC-RewardBench (1,335 expert-curated instances), evaluating strict match ($F1_{\text{hard}}$), soft match ($F1_{\text{soft}}$), and severity correlation score ($S_c$):

| Model | Size | Chart $F1_h / F1_s / S_c$ | Table $F1_h / F1_s / S_c$ | SVG $F1_h / F1_s / S_c$ | Overall Average (AVG) |
|---|---|---|---|---|---|
| GPT-4o (Closed) | - | 22.8 / 28.3 / 48.5 | 32.9 / 35.7 / 49.5 | 13.0 / 19.3 / 50.3 | 25.0 / 29.5 / 56.5 |
| GPT-5.2 (Closed) | - | 30.1 / 32.6 / 64.8 | 39.3 / 40.6 / 54.6 | 28.5 / 32.2 / 61.1 | 32.7 / 35.0 / 58.9 |
| Gemini-2.5-Pro (Closed) | - | 33.7 / 37.5 / 61.8 | 46.4 / 48.0 / 49.9 | 29.3 / 34.3 / 63.3 | 37.8 / 40.9 / 59.1 |
| Qwen2.5-VL-7B | 7B | 3.9 / 5.4 / 11.2 | 2.3 / 3.1 / 12.6 | 1.9 / 7.5 / 37.9 | 2.8 / 5.1 / 15.2 |
| Qwen3-VL-8B-Instruct | 8B | 3.3 / 3.5 / 3.8 | 7.0 / 7.8 / 21.4 | 6.1 / 9.4 / 27.1 | 5.3 / 6.5 / 17.5 |
| Qwen3-VL-235B-Instruct | 235B | 28.0 / 31.8 / 47.2 | 35.7 / 37.4 / 56.2 | 19.4 / 22.8 / 51.5 | 29.5 / 32.4 / 56.2 |
| **Visual-ERM (Ours)** | **8B** | **39.9 / 42.8 / 61.2** | **56.4 / 57.6 / 74.8** | **28.3 / 32.6 / 59.6** | **42.1 / 44.7 / 58.4** |

In test-time scaling ablations on ChartMimic:
- The Qwen3-VL-8B baseline achieves 69.6 Avg; naive self-reflection degrades to 65.7 due to ungrounded hallucinations;
- Visual-ERM guided reflection reaches 75.6 (round 1), 79.2 (round 2), and peaks at 81.1 (round 3, a +11.5 cumulative boost over baseline), before plateauing at 80.7 in round 4.

### Key Findings
- **Severe reward hacking in naive proxies**: Under table parsing, DINO-based RL causes OmniDocBench performance to collapse from 78.9 to 62.2, while textual TEDS RL stalls at 79.2 with degraded edit distance, validating that fine-grained supervision in rendered visual space is indispensable.
- **Task specialization trumps raw parameter scale**: The specialized 8B Visual-ERM achieves 42.1 $F1_h$ on VC-RewardBench, decisively surpassing the 235B general model (29.5) and leading proprietary frontiers such as GPT-4o (25.0) and GPT-5.2 (32.7).
- **Preserved general multimodal reasoning**: Across standard benchmarks including ChartQA, DocVQA, and InfoVQA, the Visual-ERM RL-tuned policies retain or slightly improve upon baseline performance without exhibiting catastrophic forgetting.

## Highlights & Insights
- **Unified cross-modal evaluation space**: Replaces divergent task-specific text proxies (Python, Markdown, SVG XML) with a shared rendered visual space, enabling a single generative model to assess fidelity across all structured modalities.
- **Dual-role architecture bridging RL and inference**: Synthesizes continuous scalar rewards for policy gradient updates and rich diagnostic critique text for test-time revision within a single unified generation forward pass.
- **Empirically debunked visual encoder invariance**: Demonstrates why semantic foundation encoders (DINO/CLIP) fail as code generation evaluators, offering an explicit roadmap for visual equivalence modeling.

## Limitations & Future Work
- **Dependency on sandbox rendering environments**: The RL loop requires executing code and rendering images at each rollout step, demanding a secure, robust, and highly parallelized runtime sandbox.
- **Fine-grained spatial coordinate regression**: Small characters in highly compressed dense tables occasionally suffer from subtle localization noise.
- **Future directions**: Integrating intermediate differentiable or neural rasterizers to bypass physical execution environments; extending Visual-ERM to web UI front-end design code generation (Design-to-Code).

## Related Work & Insights
- **vs. Visual-Encoder Similarity Rewards (e.g., DINOv2 / VinciCoder)**: Foundation vision encoders optimize semantic invariance and produce opaque scalar metrics; Visual-ERM operates as an autoregressive evaluator providing sensitive cross-modal visual-textual localization.
- **vs. Text-Rule Metrics (e.g., TEDS / Table2LaTeX-RL)**: String-level heuristics penalize syntactically varied but visually equivalent code and ignore layout issues; Visual-ERM operates purely in the rendered output space.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers generative visual equivalence reward modeling across heterogeneous vision-to-code domains]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across chart, table, and SVG tasks, accompanied by the new 1,335-instance VC-RewardBench]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear problem formulation and compelling diagnosis of reward hacking mechanisms]
- Value: ⭐⭐⭐⭐⭐ [Provides a crucial open-source reward model and benchmark for the multimodal reinforcement learning community]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] VERTIGO: Visual Preference Optimization for Cinematic Camera Generation](https://en.papernotes.org/ECCV2026/llm_alignment/vertigo_visual_preference_optimization_for_cinematic_camera_generation/)
- [\[ACL 2025\] Retrieval-Augmented Fine-Tuning With Preference Optimization For Visual Program Generation](../../ACL2025/llm_alignment/retrieval-augmented_fine-tuning_with_preference_optimization_for_visual_program_.md)
- [\[ACL 2026\] AgentV-RL: Scaling Reward Modeling with Agentic Verifier](../../ACL2026/llm_alignment/agentv-rl_scaling_reward_modeling_with_agentic_verifier.md)
- [\[ECCV 2026\] Don't Let the Video Speak: Audio-Contrastive Preference Optimization for Audio-visual Language Models](https://en.papernotes.org/ECCV2026/llm_alignment/dont_let_the_video_speak_audio-contrastive_preference_optimization_for_audio-vis/)
- [\[ICLR 2026\] Robust Reward Modeling via Causal Rubrics](../../ICLR2026/llm_alignment/robust_reward_modeling_via_causal_rubrics.md)

</div>

<!-- RELATED:END -->
