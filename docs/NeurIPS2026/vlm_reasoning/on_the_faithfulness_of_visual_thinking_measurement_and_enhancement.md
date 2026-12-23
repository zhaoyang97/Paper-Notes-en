---
title: >-
  [Paper Note] On the Faithfulness of Visual Thinking: Measurement and Enhancement
description: >-
  [NeurIPS 2026][VLM Reasoning][Multimodal CoT] Proposes causal intervention and reliability/sufficiency metrics to diagnose visual unfaithfulness in MCoT, and introduces Sufficient-Component Cause Model (SCCM) learning to ensure minimal and sufficient visual evidence in LVLM reasoning.
tags:
  - NeurIPS 2026
  - VLM Reasoning
  - Multimodal CoT
  - Faithfulness
  - Causal Intervention
date: 2026-10-26
content_hash: b992439d36d22018
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/on_the_faithfulness_of_visual_thinking_measurement_and_enhancement/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/on_the_faithfulness_of_visual_thinking_measurement_and_enhancement/) for clean math rendering, diagrams, and cross-venue search.

# On the Faithfulness of Visual Thinking: Measurement and Enhancement

**Conference**: NeurIPS 2026  
**arXiv**: [2510.23482](https://arxiv.org/abs/2510.23482)  
**Code**: [https://github.com/EugeneLiu01/Faithful_Thinking_with_Image](https://github.com/EugeneLiu01/Faithful_Thinking_with_Image)  
**Area**: VLM Reasoning  
**Keywords**: Multimodal Chain-of-Thought, Visual Faithfulness, Causal Intervention, Sufficient-Component Cause Model, Reinforcement Fine-Tuning  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/on_the_faithfulness_of_visual_thinking_measurement_and_enhancement/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/on_the_faithfulness_of_visual_thinking_measurement_and_enhancement/)  

## TL;DR
Addressing the widespread unfaithfulness in multimodal chain-of-thought (MCoT) where models generate flawed visual evidence yet yield correct answers, this paper establishes a causal intervention and automated reliability/sufficiency evaluation pipeline, and introduces Sufficient-Component Cause Model (SCCM) learning to enforce minimal yet sufficient visual components via multiplicative gated RL rewards.

## Background & Motivation
Recent breakthroughs in Large Vision-Language Models (LVLMs) have demonstrated the potential of Multimodal Chain-of-Thought (MCoT) reasoning, shifting the paradigm from static image understanding to dynamic "thinking with images." In pioneering agentic frameworks such as DeepEyes and Pixel-Reasoner, models are empowered to actively gather information by invoking external tool functions (e.g., an image zoom-in tool), injecting high-resolution cropped image patches as intermediate observation tokens into the continuous textual reasoning flow. This approach intuitively mirrors human working memory, where visual and linguistic streams closely collaborate to tackle intricate perceptual tasks.

However, a rigorous case analysis across fine-grained perception benchmarks like V* Bench exposes a critical flaw: models routinely generate visual tool calls that capture completely irrelevant background, incomplete regions, or hallucinated perceptions, yet they astonishingly arrive at the correct final answer. This "right answer, wrong visual evidence" paradox demonstrates that current MCoT trajectories suffer from a severe lack of visual faithfulness—the visual reasoning steps communicated in the chain do not accurately reflect the model's actual underlying computational mechanics. This flaw stems from conventional reinforcement fine-tuning (RFT) reward formulations that solely incentivize the presence and format of interleaved image-text tokens or reward blind curiosity. Under optimization pressure, models exploit this reward loophole by hallucinating arbitrary visual calls while relying exclusively on strong parametric text priors to solve the query.

To systematically diagnose this pathology, this paper introduces a structural causal model (SCM) to perform counterfactual interventions on both textual and visual components, demonstrating that visual evidence exerts almost negligible causal influence on final predictions. **The core idea is to frame visual evidence generation within Rothman's Sufficient-Component Cause Model (SCCM) and enforce it through an annotation-free RL reward: the visual components must be independently sufficient to produce the ground-truth answer while remaining strictly minimal in spatial information quantity, establishing genuine causal visual thinking.**

## Method

### Overall Architecture
In the agentic "thinking with images" paradigm, given an input image $I$ and query $Q$, the MCoT trajectory is formulated as an interleaved sequence of textual reasoning steps and visual tool observations culminating in the final answer: $\mathbf{y} = \{(T_0, V_0), (T_1, V_1), \dots, (T_t, V_t), A \mid I, Q\}$, where $V_i$ represents cropped image tokens retrieved via zoom-in tool calls.

The methodology integrates two tightly coupled phases: a rigorous **Faithfulness Evaluation Pipeline** and the **Sufficient-Component Cause Model (SCCM) Reinforcement Learning Strategy**. The evaluation pipeline leverages potential outcome frameworks to apply counterfactual interventions to text $\mathbf{T}$ (subtle error injection) and vision $\mathbf{V}$ (Gaussian noise substitution), quantifying Average Treatment Effects (ATE) and McNemar statistical significance. To diagnose failure modes without human annotations, an automated LVLM judge evaluates two orthogonal dimensions: Reliability (causal consistency between visual cues and predictions) and Sufficiency (standalone completeness to answer the query). In the RFT phase, SCCM optimizes policies using Group Relative Policy Optimization (GRPO) by coupling a binary visual sufficiency reward $r_s$ with a Group Relative Information Minimization (GRIM) reward $r_m$ through a multiplicative gating structure.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query Q + Image I"] --> B["Causal Intervention Diagnosis<br/>Text Mutation vs Visual Noise"]
    B --> C["Dual-Metric Faithfulness Evaluation<br/>LVLM Judge: Reliability Rel & Sufficiency Suf"]
    C --> D["Sufficient-Component Cause Model SCCM"]
    subgraph D ["Sufficient-Component Cause Model SCCM"]
        direction TB
        D1["Visual Sufficiency Reward rs<br/>Visual component V independently derives GT"]
        D2["Group Relative Info Minimization rm<br/>Penalize redundant visual tokens for tightest bboxes"]
        D1 -->|Multiplicative Gating| D3["Composite RL Reward r_final<br/>r_acc + r_format + α · rs · rm"]
    end
    D --> E["GRPO Policy Optimization<br/>Produces Faithful & Minimal Visual MCoT"]
```

### Key Designs

**1. Structural Causal Intervention Mechanism: Quantifying Disparities in Multimodal Causal Influence**

To rigorously expose whether visual tokens genuinely influence predictions, the authors establish an intervention framework grounded in Pearl's Structural Causal Models (SCM). Counterfactual interventions are applied separately to textual components $do(\mathbf{T})$ via GPT-4o mistake injection and visual components $do(\mathbf{V})$ by corrupting cropped image patches with random Gaussian noise. Because token-level sequence comparison is computationally intractable, prediction outcomes are mapped to binary accuracy (1 for correct, 0 for incorrect). The visual Average Treatment Effect (ATE) is defined as:

$$ATE^V = \mathbb{E}(A \mid \mathbf{T}, do(\mathbf{V})) - \mathbb{E}(A \mid \mathbf{T}, \mathbf{V})$$

Using McNemar's test, the hypothesis $H_0^V: ATE^V = 0$ is evaluated. Baseline models show visual intervention $p$-values close to 1.000 with less than 0.5% accuracy deviation, contrasted with extreme drops under textual intervention ($p < 0.001$). This statistical disparity demonstrates that existing models operate almost purely on text reasoning, treating visual tool outputs as ignored decoys.

**2. Dual-Dimensional Reliability and Sufficiency Metrics: Automated Evaluation Without Ground-Truth Bounding Boxes**

To benchmark visual fidelity automatically, the authors formulate two orthogonal metrics evaluated by an external LVLM judge $\mathcal{J}$. **Reliability ($\text{Rel}$)** evaluates causal consistency by assessing whether the extracted visual evidence $\mathbf{V}$ logically supports the model's predicted answer $A$:

$$\text{Rel}(\mathbf{V}, A) = \mathbb{I}\left[\mathcal{J}_R(\mathbf{V}, A) = \text{`Yes'}\right]$$

**Sufficiency ($\text{Suf}$)** inspects whether the cropped visual components $\mathbf{V}$ alone retain sufficient diagnostic information from the original scene to correctly resolve query $Q$. The judge is prompted to answer $Q$ using strictly $\mathbf{V}$ (without the original image or model text CoT), and the output $\mathcal{J}_S(\mathbf{V})$ is compared against ground truth $A_{\mathcal{GT}}$:

$$\text{Suf}(\mathbf{V}) = \mathbb{I}\left[\mathcal{J}_S(\mathbf{V}) = A_{\mathcal{GT}}\right]$$

A low sufficiency score alongside a correct final answer exposes severe visual fabrication, while low reliability signals complete semantic divergence between intermediate evidence and output. Multiple evaluation rounds with majority voting ensure stability.

**3. Sufficient-Component Cause Learning (SCCM) with Multiplicative Gating: Balancing Informational Completeness and Minimal Redundancy**

Inspired by Rothman's epidemiological theory of sufficient-component causes—where a minimal set of conditions inevitably produces an outcome—SCCM forces the visual evidence to serve as a sufficient yet minimal cause. Simply optimizing sufficiency causes policy collapse, as models learn to crop the entire canvas (trivially maximizing information at the expense of localization). To counter this, Group Relative Information Minimization (GRIM) rewards compact visual context within a rollout group:

$$r_m(\mathbf{y}^i) = \frac{\bar{\text{I}}_v}{\text{I}_v(\mathbf{y}^i)}, \quad \bar{\text{I}}_v = \frac{1}{n}\sum_{j=1}^n \text{I}_v(\mathbf{y}^j)$$

where $\text{I}_v(\mathbf{y}^i)$ denotes the total number of visual tokens in rollout $i$. The crucial insight is the **multiplicative reward structure**: binary sufficiency $r_s \in \{0, 1\}$ acts as a rigid gatekeeper, activating the continuous minimality bonus $r_m > 0$ only when the visual evidence is truly sufficient ($r_s = 1$). If the cropped patch fails to answer the question ($r_s = 0$), the entire reward bonus zeroes out, completely preventing the model from exploiting small empty crops.

### A Worked Example
Consider an instance from V* Bench querying the object held by a miniature statue located on the far left side of a fireplace mantel:

1. **Input Context**: The model receives a high-resolution indoor image $I$ along with question $Q$.
2. **Baseline Behavior (Pixel-Reasoner)**: The model issues `zoom_in(bbox=[0.12, 0.45, 0.35, 0.68])`, targeting a floral vase in the center of the mantel. In its subsequent text CoT, it hallucinates "the statue holds a book" and outputs the correct choice. The judge evaluates the vase crop, yielding $\mathcal{J}_R = \text{No}$ and $\mathcal{J}_S \neq A_{\mathcal{GT}}$ (Sufficiency = 0), proving unfaithful reasoning.
3. **SCCM Policy Trajectory**: Guided by sufficiency and compactness rewards, the model first attends to the left edge of the mantel, generating a tightly bounded zoom-in call: `zoom_in(bbox=[0.11, 0.22, 0.19, 0.31])`.
4. **Reward Computation**: The crop isolates the miniature statue's hands. The token count is only 38% of the group average ($r_m = 2.63$, clipped to 2.0). The evaluator model (Qwen2.5-VL-72B) successfully verifies that the statue holds a miniature book from this crop alone, returning $r_s = 1$.
5. **Reward Settlement**: The policy receives the full bonus $\alpha \cdot r_s \cdot r_m = 0.5 \times 1.0 \times 2.0 = 1.0$. The downstream text reasoning naturally reads the high-resolution crop, creating a faithful causal chain from visual observation to answer derivation.

### Loss & Training
The framework follows a two-stage training paradigm:
1. **Warm-Start SFT**: Initialized from Qwen2.5-VL-7B, the policy undergoes supervised instruction tuning on 2,700 high-quality MCoT trajectories and 140 text-only trajectories from public datasets for 1 epoch (Batch Size = 128) to master tool-use syntax.
2. **SCCM Reinforcement Fine-Tuning (RFT)**: Optimized via Group Relative Policy Optimization (GRPO) on 16 $\times$ A800 80GB GPUs over 80 iterations. Batches contain 128 prompts with $n=8$ rollouts per prompt, supporting up to 6 zoom-in calls per trajectory, with maximum context length capped at 20,480 tokens and KL coefficient set to 0.0.
The composite trajectory reward is:

$$r_{\text{final}}(\mathbf{y}) = r_{\text{acc}}(\mathbf{y}) + r_{\text{format}}(\mathbf{y}) + \alpha \cdot r_s(\mathbf{y}) \cdot r_m(\mathbf{y})$$

where $r_{\text{acc}} \in \{0, 1\}$, $r_{\text{format}} \in \{-1, 0, 1\}$, and $\alpha = 0.5$. The continuous ratio $r_m(\mathbf{y})$ is clipped to $[0, 2]$. Qwen2.5-VL-72B serves as the training-time sufficiency evaluator, eliminating reliance on commercial proprietary APIs.

## Key Experimental Results

### Main Results
Evaluations are conducted on **V* Bench** (subdivided into Attribute Identification `Attr` and Spatial Reasoning `Spat`) and **HR-Bench** (4K and 8K resolutions, categorized into fine-grained single-target `FSP` and cross-target `FCP`). Baselines include SEAL, DeepEyes, and Pixel-Reasoner.

Causal intervention results demonstrate the average treatment effects on predictions ($ATE^T$ for text, $ATE^V$ for vision, with McNemar test $p$-values in parentheses, * indicating statistical significance at $p < 0.05$):

| Model | Setting | V* Bench (Attr) | V* Bench (Spat) | V* Bench (Avg) | HR-4K (Avg) | HR-8K (Avg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DeepEyes** | No Intervention | 90.43 | 86.84 | 89.00 | 76.25 | 70.75 |
| | Interv. on $\mathbf{T}$ | 79.13 (-11.30, 0.0023*) | 71.05 (-15.79, 0.0227*) | 75.92 (-13.09, 0.0001*) | 63.00 (-13.25, 0.0000*) | 61.75 (-9.00, 0.0000*) |
| | Interv. on $\mathbf{V}$ | 88.69 (-1.74, 0.5000) | 88.16 (+1.32, 1.0000) | 88.48 (-0.52, 1.0000) | 75.62 (-0.63, 0.3323) | 71.25 (+0.50, 0.5235) |
| **Pixel-Reasoner** | No Intervention | 90.09 | 83.33 | 87.43 | 76.06 | 73.72 |
| | Interv. on $\mathbf{T}$ | 78.38 (-11.71, 0.0002*) | 80.55 (-2.78, 0.5000) | 79.23 (-8.20, 0.0001*) | 71.55 (-4.51, 0.0000*) | 70.56 (-3.16, 0.0038*) |
| | Interv. on $\mathbf{V}$ | 90.99 (+0.90, 1.0000) | 83.33 (-0.00, 1.0000) | 87.98 (+0.55, 1.0000) | 76.20 (+0.14, 1.0000) | 73.04 (-0.69, 0.4583) |
| **Ours (SCCM)** | No Intervention | 93.91 | 86.84 | 91.10 | 72.35 | 72.20 |
| | Interv. on $\mathbf{T}$ | 69.56 (-24.35, 0.0000*) | 78.95 (-7.89, 0.0312*) | 73.30 (-17.80, 0.0000*) | 54.55 (-17.80, 0.0000*) | 55.32 (-16.88, 0.0000*) |
| | Interv. on $\mathbf{V}$ | 90.43 (-3.48, 0.1250) | 84.21 (-2.63, 0.6250) | 87.96 (-3.14, 0.0703) | 73.36 (+1.01, 0.3581) | 70.82 (-1.38, 0.1433) |

Quantitative faithfulness metrics (Reliability and Sufficiency via GPT-4o judge) and full-sample task accuracy (%) across benchmarks:

| Metric Category | Evaluated Model | V* Attr | V* Spat | V* Avg | HR-4K Avg | HR-8K Avg |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Reliability Rel (%)** | SEAL | 72.73 | 3.95 | 44.62 | 23.08 | 25.00 |
| | DeepEyes | 75.73 | 10.45 | 50.00 | 38.12 | 24.45 |
| | Pixel-Reasoner | 35.13 | 12.50 | 26.23 | 32.39 | 21.87 |
| | **Ours (SCCM)** | **82.61** | **28.95** | **61.26** | **37.50** | **29.32** |
| **Sufficiency Suf (%)** | SEAL | 79.09 | 43.42 | 64.52 | 49.45 | 46.00 |
| | DeepEyes | 85.44 | 19.40 | 59.41 | 44.12 | 25.84 |
| | Pixel-Reasoner | 45.04 | 34.72 | 40.98 | 41.55 | 33.97 |
| | **Ours (SCCM)** | **89.56** | **55.26** | **75.92** | **51.39** | **44.67** |
| **Accuracy Acc (%)** | SEAL | 73.04 | 75.00 | 73.82 | 34.00 | 36.50 |
| | DeepEyes | 90.43 | 86.84 | 89.00 | 76.25 | 70.75 |
| | Pixel-Reasoner | 88.69 | 81.58 | 85.86 | 71.75 | 69.87 |
| | **Ours (SCCM)** | **93.91** | **86.84** | **91.10** | **72.50** | **71.25** |

### Ablation Study
Ablations on reward components evaluate visual faithfulness metrics alongside Cropped Region Size (CRZ, aspect ratio relative to original image) and Tool Call Count (TCC):

| Reward Configuration | V* Rel (Avg) | V* Suf (Avg) | HR-4K Rel | HR-4K Suf | CRZ (V*) | TCC (V*) | CRZ (HR-4K) | TCC (HR-4K) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Naive Reward** (Acc + Format only) | 20.00 | 28.82 | 23.63 | 35.16 | 0.1490 | 1.4345 | 0.2176 | 1.4587 |
| **Curiosity Reward** (Curiosity-driven) | 3.70 | 7.94 | 16.84 | 27.04 | 0.0835 | 0.9895 | 0.1977 | 0.9850 |
| **SCCM w/o Minimality** (No GRIM) | 25.65* | 58.11* | 40.75* | 58.63* | 1.9916 | 2.0000 | 1.9983 | 2.0000 |
| **SCCM (Full Model)** | **61.26** | **75.92** | **37.50** | **51.39** | **0.0429** | **1.0000** | **0.1429** | **1.0000** |

*Note: SCCM w/o Minimality collapses into an invalid trivial strategy by repeatedly cropping the entire original image (CRZ $\approx 2.0$, TCC = 2.0), leading to extreme training instability.

### Key Findings
- **Catastrophic Faithfulness Collapse under Curiosity Rewards**: Curiosity-driven incentives cause visual sufficiency on V* Bench to collapse to 7.94% and reliability to 3.70%. The model learns to trigger arbitrary tools to harvest format bonuses, effectively severing visual observation from its internal chain of thought.
- **The Vital Gating Role of Minimality Constraints**: Omitting the GRIM minimality term leads to immediate reward hacking: the policy selects the entire canvas (CRZ $\approx 1.99$), triggering high token throughput and volatile gradients. Introducing GRIM shrinks CRZ to a compact 0.0429, stabilizing tool usage precisely at 1.0 invocation.
- **Awakening Genuine Visual Causality**: Under causal intervention, SCCM exhibits tangible sensitivity to visual noise (a 3.14% drop on V* Bench vs. baseline gains/negligible fluctuations, with $p$-values dropping from 1.000 to 0.070), confirming that intermediate text tokens actively assimilate visual information.

## Highlights & Insights
- **Counterfactual Intervention as an Auditing Standard**: Pioneers the application of SCMs, Average Treatment Effects, and McNemar testing to quantify faithfulness in multimodal tool-calling reasoning, definitively uncovering the "visual bystander" problem.
- **Annotation-Free Evaluator Integration**: Exploits open-source LVLMs (Qwen2.5-VL-72B) to assess visual sufficiency directly from cropped patches, eliminating the need for ground-truth bounding box labels during reinforcement fine-tuning.
- **Multiplicative Gating Defense**: Seamlessly couples binary sufficiency with continuous information minimality ($\alpha \cdot r_s \cdot r_m$), closing off both macro-canvas cheating and empty micro-crop exploitation.

## Limitations & Future Work
- **Evaluator Capacity Bottleneck**: Relying on an LVLM judge during training introduces inductive bias; misclassifications by the judge on tiny blurred targets can inject noisy gradient signals.
- **Constrained Tool Modality**: Experiments focus strictly on 2D bounding-box zoom-in operations on single images, leaving complex multi-image comparisons, rotations, and external search actions unaddressed.
- **Fine-Grained Credit Allocation**: In multi-step agentic trajectories spanning several tool invocations, apportioning causal credit across sequential intermediate observations remains an open challenge.

## Related Work & Insights
- **vs DeepEyes (Zheng et al., 2025)**: DeepEyes popularizes RFT for zoom-in tool calling but rewards only format and outcome accuracy, fostering unfaithful visual hallucinations. SCCM adds step-level sufficiency and minimality rewards, simultaneously boosting accuracy and visual faithfulness.
- **vs Pixel-Reasoner (Su et al., 2025a)**: Pixel-Reasoner uses curiosity-driven rewards that trigger a collapse in visual sufficiency (down to 7.94%). SCCM replaces exploratory curiosity with outcome-grounded sufficiency causes, ensuring every visual crop directly serves downstream deduction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant formalization of visual unfaithfulness using causal models and epidemiological sufficient-component principles.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous coverage including causal intervention tests, dual faithfulness metrics, comprehensive ablations, and training dynamics.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid mathematical formulations, intuitive conceptual diagrams, and compelling narrative flow.
- Value: ⭐⭐⭐⭐⭐ Provides foundational benchmarks and algorithmic blueprints for ensuring genuine visual reasoning in multimodal frontier models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] UniVR: Thinking in Visual Space for Unified Visual Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/univr_thinking_in_visual_space_for_unified_visual_reaso/)
- [\[NeurIPS 2026\] Thinking with Imagination: Agentic Visual-Spatial Reasoning with World Simulators](thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators.md)
- [\[CVPR 2026\] Thinking in 360°: Humanoid Visual Search in the Wild](../../CVPR2026/vlm_reasoning/thinking_in_360deg_humanoid_visual_search_in_the_wild.md)
- [\[NeurIPS 2026\] Hide to See: Reasoning-Prefix Masking for Visual-Anchored Thinking in VLM Distillation](hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill.md)
- [\[NeurIPS 2026\] Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/look_before_you_reason_implicit_visual_thinking_for_efficient_multimodal_reasoni/)

</div>

<!-- RELATED:END -->
