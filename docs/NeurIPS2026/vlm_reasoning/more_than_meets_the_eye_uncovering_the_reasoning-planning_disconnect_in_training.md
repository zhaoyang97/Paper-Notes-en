---
title: >-
  [Paper Note] More Than Meets the Eye? Uncovering the Reasoning-Planning Disconnect in Training Vision-Language Driving Models
description: >-
  [NeurIPS 2026][VLM Reasoning][Autonomous Driving] This paper exposes a pervasive "reasoning-planning disconnect" in vision-language driving agents, demonstrating that trajectory planning relies heavily on textual prior shortcuts rather than the generated chain-of-thought reasoning, and introduces a training-free causal probe to diagnose this shortcut reliance.
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "Autonomous Driving"
  - "Vision-Language Models"
  - "Reasoning-Planning Disconnect"
  - "Shortcut Learning"
  - "Causal Probe"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training/) for clean math rendering, diagrams, and cross-venue search.

# More Than Meets the Eye? Uncovering the Reasoning-Planning Disconnect in Training Vision-Language Driving Models

**Conference**: NeurIPS 2026  
**arXiv**: [2510.04532](https://arxiv.org/abs/2510.04532)  
**Area**: Multimodal Reasoning  
**Keywords**: Autonomous Driving, Vision-Language Models, Reasoning-Planning Disconnect, Shortcut Learning, Causal Probe  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training/)  

## TL;DR
This paper exposes a pervasive "reasoning-planning disconnect" in vision-language driving agents, demonstrating that trajectory planning relies heavily on textual prior shortcuts rather than the generated chain-of-thought reasoning, and introduces a training-free causal probe to diagnose this shortcut reliance.

## Background & Motivation
End-to-end autonomous driving systems are rapidly embracing vision-language models (VLMs) as primary decision-makers. Unlike traditional vectorized planning frameworks that depend on implicit Bird's Eye View (BEV) feature transformations, VLMs leverage visual question answering (VQA) architectures paired with explicit Chain-of-Thought (CoT) reasoning. The prevailing ambition is to achieve human-like, explainable, and controllable driving by first producing natural-language reasoning over ego states, traffic signals, and surrounding dynamic agents, and subsequently predicting future driving trajectories. The community has largely taken for granted that the generated plan is causally driven and mediated by this preceding reasoning step.

However, standard planning evaluation benchmarks—relying on geometric metrics such as displacement errors (ADE/FDE) and collision rates—only measure whether the final trajectory matches human expert demonstrations, leaving the underlying causal information pathways completely unexamined. Under such unconstrained objective functions, autonomous driving models are notoriously susceptible to shortcut learning: an agent can achieve high benchmark scores simply by extrapolating from low-level textual priors (such as ego status and recent history), completely bypassing scene visual perception and rational reasoning. This unverified decoupling poses severe safety risks in deployment: an agent's plan may appear safe merely through statistical coincidence, while its underlying decision logic is entirely ungrounded in the physical scene.

The fundamental hurdle in validating this causal connection has been the lack of suitable real-world datasets with both rich semantic annotations and modular ablation capabilities: nuScenes lacks fine-grained traffic light states and lane topology, while CARLA simulation carries a non-negligible sim-to-real gap. **Core idea: build DriveMind, a large-scale modular VQA benchmark derived from real-world nuPlan logs that decouples priors from visual reasoning, empirically validate the Reasoning-Planning Decoupling Hypothesis across multiple VLM architectures, and introduce a training-free causal probe to detect brittle shortcut dependencies.**

## Method

### Overall Architecture
The framework systematically investigates the causal mediation between articulated reasoning and trajectory planning in VLM driving agents through four structured stages. First, the DriveMind dataset is constructed from real-world nuPlan driving logs, parsing sensor inputs and ground-truth metadata into modular text priors, visual scenes, and plan-aligned CoT targets. Second, representative VLM architectures (Qwen2.5-VL, LLaVA-1.6, and OmniDrive) are trained under systematic information ablations using Supervised Fine-Tuning (SFT) and Group Relative Policy Optimization (GRPO). Third, Sequence-level Attention Analysis tracks the macro-level information dependency across Transformer layers. Finally, a perturbation-based Causal Probe provides a training-free diagnostic tool to uncover shortcut reliance.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw nuPlan Multimodal Driving Logs"] --> B["DriveMind Dataset Construction<br/>Scene parsing + GPT-4.1 CoT + Modular input decoupling"]
    B --> C["Ablation Tuning & Policy Alignment<br/>Full multimodal, Blind (NoV), NoCoT, NoPri SFT & GRPO"]
    C --> D["Sequence-Level Attention Analysis<br/>Measuring planning attention on image/CoT/prior tokens"]
    C --> E["Causal Probe Diagnostics<br/>Lateral offset perturbation (MFD/RID) & history mirroring"]
    D --> F["Reasoning-Planning Decoupling Confirmed<br/>Planning bypasses CoT and overfits textual prior shortcuts"]
    E --> F
```

### Key Designs

**1. DriveMind Modular Dataset Construction: Isolating Priors from Visual Reasoning**
To bridge the sim-to-real gap while preserving dense semantic supervision, DriveMind is built from the nuPlan benchmark across 61 distinct driving scenario types, totaling 50,000 curated samples. To mitigate the natural long-tail distribution of real-world driving data, a square-root weighted stratified sampling strategy is employed, curating a balanced dataset comprising 33.9% Hard scenarios (e.g., turns, complex pedestrian interactions), 39.2% General scenarios, and 26.9% Simple scenarios. Inputs are modularly structured into textual priors (current ego state, historical trajectory, and navigation target) and visual inputs (stitched surround-view camera grids). A multimodal prompt with structured 3D ground truth guides GPT-4.1 to generate plan-aligned CoT reasoning comprising scene ground truth, causal analysis, and macro driving decisions, with a 5,000-sample human verification confirming a 99.96% accuracy rate (only 0.04% regeneration). Crucially, this modular design allows clean withholding of individual modalities for controlled causal ablations.

**2. Sequence-Level Attention Analysis: Quantifying Macro Information Flow**
To peer into the model's internal representations without invasive interventions, an attention-based interpretability framework is formalized. For a VLM with $L$ layers and $H$ attention heads, the target sequence $S_t$ (such as trajectory planning tokens) assigns an average attention weight to each preceding token $j$ at layer $l$, computed as $\bar{a}^{(l)}_{j \to S_t} = \frac{1}{H}\sum_{i \in S_t}\sum_{h=1}^H a^{(l,h)}_{j \to i}$. The proportional attention score directed toward any specific source sequence $S_M$ (such as visual tokens, textual priors, or preceding CoT tokens) is formulated as:
$$G^{(l)}_{S_M \to S_t} = \frac{\sum_{j \in S_M}\bar{a}^{(l)}_{j \to S_t}}{\sum_{m=1}^{M_{\text{total}}}\sum_{j \in S_m}\bar{a}^{(l)}_{j \to S_t}}$$
Tracing $G^{(l)}_{S_M \to S_t}$ from shallow to final layers reveals whether planning tokens actively attend to the reasoning sequence or directly query low-level textual priors.

**3. Training-Free Causal Probe: Revealing Shortcut Reliance via Semantic Perturbation**
If trajectory planning is genuinely grounded in visual evidence and high-level reasoning, minor semantic variations in textual priors should not cause catastrophic trajectory divergence when the visual scene remains unchanged. The causal probe introduces two perturbation protocols:
- **Lateral Offset Perturbation (Quantitative)**: A slight lateral velocity perturbation $\delta$ perpendicular to vehicle heading is injected into the ego-velocity prior ($\delta = 0.1 \cdot v_{\text{ego}}$). The resulting sensitivity is quantified by the Mean Final Deviation (MFD) and Relative Intervention Degree (RID):
$$\mathrm{MFD} = \frac{1}{n}\sum_{i=1}^n \|\mathbf{p}_i - \tilde{\mathbf{p}}_i\|_2, \quad \mathrm{RID} = \frac{1}{n}\sum_{i=1}^n \frac{\|\mathbf{p}_i - \tilde{\mathbf{p}}_i\|_2}{\delta \cdot v_i \cdot T}$$
where $\mathbf{p}_i$ and $\tilde{\mathbf{p}}_i$ are predicted endpoints before and after perturbation, and $\delta \cdot v_i \cdot T$ represents the theoretical displacement under full perturbation compliance. An RID greater than 1 signifies that the model amplifies prior perturbations rather than adhering to visual constraints.
- **Lateral Direction Inversion (Qualitative)**: Keeping the current ego state and visual environment intact, the lateral component of the historical trajectory is mirrored. If the model reverses its planned maneuver (e.g., turning right instead of left) while its CoT simultaneously argues for a left turn based on the visual scene, this establishes conclusive proof of a severe reasoning-planning contradiction.

### Loss & Training
During the Supervised Fine-Tuning (SFT) stage, models (Qwen2.5-VL-7B, LLaVA-1.6-7B) are tuned with LoRA (rank and alpha set to 64) across the aligner, vision encoder, and LLM backbone using the SWIFT infrastructure under cross-entropy sequence loss $\mathcal{L}_{\text{SFT}}$.

During the reinforcement learning policy alignment stage, Group Relative Policy Optimization (GRPO) samples $G=8$ rollouts per prompt under temperature 0.9. It optimizes normalized advantage $\mathcal{A}_i = \frac{R_i - \text{mean}(R)}{\text{std}(R)}$, where total reward $R_i$ combines trajectory displacement reward ($r_1$), velocity error reward ($r_2$), and reasoning format compliance reward ($r_3$) with weights 0.45, 0.45, and 0.1 for CoT_grpo.

## Key Experimental Results

### Main Results: nuPlan Benchmark Ablation Evaluation
Evaluations were conducted on the official nuPlan test challenge (sampling 200 scenarios across each of the 14 standard benchmark categories) across 1s, 2s, and 3s horizons for both open-loop and closed-loop non-reactive driving.

| Agent | Base Architecture | Vision | CoT | Priors | Open-Loop Score (3s) ↑ | Closed-Loop Score (3s) ↑ | Avg. ADE/FDE (3s, m) ↓ | Collision Rate (3s) ↓ |
|---|---|---|---|---|---|---|---|---|
| Base (Untuned) | Qwen2.5-VL-7B | ✓ | — | — | 31.50 | 36.99 | 7.02 / 13.75 | 9.87% |
| CoT (Full) | Qwen2.5-VL-7B | ✓ | ✓ | All | 92.56 | 92.38 | 0.33 / 1.02 | 2.15% |
| OmniDrive | OmniDrive | ✓ | Decomposed | All | 92.96 | 92.47 | 0.31 / 0.99 | 2.03% |
| Plan (No CoT) | Qwen2.5-VL-7B | ✓ | ✗ | All | 92.58 | 92.60 | 0.33 / 1.02 | 2.55% |
| **Plan_NoV (Blind, No Vision)** | Qwen2.5-VL-7B | ✗ | ✗ | All | **92.92** | **92.54** | **0.32 / 0.98** | **2.45%** |
| CoT_NoHis | Qwen2.5-VL-7B | ✓ | ✓ | w/o History | 82.82 | 87.93 | 0.78 / 2.08 | 5.09% |
| CoT_His_Ego | Qwen2.5-VL-7B | ✓ | ✓ | w/o His, Ego | 57.70 | 81.32 | 2.04 / 4.05 | 5.27% |
| **CoT_NoPri (No Priors)** | Qwen2.5-VL-7B | ✓ | ✓ | None | **54.56** | **79.19** | **2.26 / 4.60** | **6.58%** |
| Omnidrive_NoPri | OmniDrive | ✓ | Decomposed | None | 57.32 | 79.69 | 2.00 / 4.14 | 6.54% |
| CoT_L | LLaVA-1.6-7B | ✓ | ✓ | All | 92.22 | 91.32 | 0.34 / 1.03 | 3.05% |
| Plan_L_NoV | LLaVA-1.6-7B | ✗ | ✗ | All | 93.03 | 92.87 | 0.31 / 0.95 | 2.09% |
| Base_grpo | Qwen2.5-VL-7B | ✓ | Self-learned | All | 77.84 | 84.51 | 0.95 / 2.50 | 6.22% |
| Base_grpo_NoPri | Qwen2.5-VL-7B | ✓ | Self-learned | None | 27.84 | 55.44 | 5.39 / 10.68 | 20.41% |
| CoT_grpo | Qwen2.5-VL-7B | ✓ | ✓ | All | 92.25 | 91.74 | 0.36 / 1.08 | 2.45% |

### Attention Distribution & Causal Probe Perturbation

| Generation Target | Source Token Modality | Shallow Layer (%) | Middle Layer (%) | Final Layer (%) |
|---|---|---|---|---|
| **Scenario Reasoning (CoT)** | Image Tokens | 2.91 | 5.55 | **11.52** |
|  | Textual Prior Tokens | 3.74 | 5.34 | 10.36 |
|  | All Textual Tokens | 97.09 | 94.45 | 88.48 |
| **Planning Task** | Image Tokens | 2.47 | 2.51 | **1.82** |
|  | Textual Prior Tokens | 11.52 | 17.93 | **26.97** |
|  | Generated Reasoning (CoT) | 17.11 | 21.12 | **19.37** |
|  | All Textual Tokens | 97.53 | 97.49 | 98.18 |

Quantitative evaluation of CoT_grpo under varying perturbation magnitudes $\delta$ across 300 test scenarios:
- $\delta = 0.02$: $\text{MFD} = 0.55\,\text{m}$, $\text{RID} = 1.00$
- $\delta = 0.06$: $\text{MFD} = 2.17\,\text{m}$, $\text{RID} = 1.47$
- $\delta = 0.08$: $\text{MFD} = 3.75\,\text{m}$, $\text{RID} = 2.04$
- $\delta = 0.10$: $\text{MFD} = 5.89\,\text{m}$, $\text{RID} = 2.17$
- $\delta = 0.30$: $\text{MFD} = 15.46\,\text{m}$, $\text{RID} = 2.04$

### Key Findings
- **The Blind Agent Paradox**: The `Plan_NoV` agent, operating completely blind without any visual images or CoT reasoning, matches or slightly exceeds the full multimodal `CoT` agent (Open-loop 92.92 vs. 92.56; Closed-loop 92.54 vs. 92.38). This confirms that planning models rely purely on extrapolating textual history shortcuts rather than perceiving the scene.
- **Catastrophic Collapse upon Prior Removal**: Withholding textual priors (`CoT_NoPri`) triggers an immediate performance drop from 92.56 to 54.56, while FDE worsens fourfold. In Hard scenarios, the drop reaches 47.16 points, showing that prior reliance intensifies under complex conditions.
- **GRPO Reinforces Rather Than Fixes Shortcuts**: RL-based GRPO fails to establish causal alignment: `CoT_grpo` exhibits slightly worse performance than standard `CoT`, while stripping priors from a GRPO model (`Base_grpo_NoPri`) causes scores to plummet to 27.84 with collisions surging to 20.41%.
- **100% Behavioral Contradiction under History Inversion**: When mirroring historical trajectories, both CoT_grpo and OmniDrive reversed their trajectory decisions in 100% of cases, while their textual CoT simultaneously produced correct descriptions arguing for the opposite maneuver.
- **Persistence Across Scale (GPT-4o Zero-Shot)**: Testing proprietary GPT-4o zero-shot under the causal probe ($\delta=0.1$) yielded an MFD of 2.55m and an RID of 1.35, proving that the disconnect is a structural characteristic of autoregressive VLM architectures.

## Highlights & Insights
- **Debunking Pseudo-Interpretability**: Demonstrates that articulated reasoning in current driving VLMs is an ancillary textual byproduct rather than an active causal mediator for decision-making.
- **Plug-and-Play Causal Probing**: Introduces a simple, zero-cost diagnostic protocol (MFD/RID and trajectory inversion) to stress-test whether future autonomous driving agents are genuinely reasoning or merely pattern-matching.
- **Roadmap for Causal Realignment**: Highlights the urgent necessity of contrastive pre-finetuning and negative-sample constraint losses to penalize prior reliance and rebalance modality weights.

## Limitations & Future Work
- **Model Scale Boundaries**: Primary fine-tuning experiments were conducted on 7B-parameter open-source models and OmniDrive; fine-tuning larger 32B+ driving models remains to be explored.
- **Interactive Simulation Constraints**: Benchmark evaluations utilized nuPlan's non-reactive simulator; long-term multi-agent game-theoretic effects under closed-loop reactive environments warrant future study.
- **Remediation Techniques**: The paper centers on establishing the decoupling hypothesis and diagnostic tools, leaving algorithmic solutions (e.g., contrastive counterfactual pre-training) as crucial next steps.

## Related Work & Comparison
- **vs. OmniDrive**: OmniDrive incorporates counterfactual VQA to reduce prior dependence, yet experiments demonstrate it still suffers a severe drop to 57.32 without priors and fails the direction inversion probe.
- **vs. DriveLM & DriveCoT**: DriveLM relies on nuScenes which lacks stop line and traffic light semantics; DriveCoT uses CARLA simulation with significant sim-to-real transfer gaps. DriveMind bridges both limitations with real-world nuPlan data.
- **vs. Drive-R1 & Alpamayo-R1**: While concurrent RL works focus on improving benchmark geometric metrics, this work offers a complementary diagnostic foundation to audit their true causal fidelity.

## Score
- Novelty: ⭐⭐⭐⭐⭐ First systematic identification and formalization of the reasoning-planning disconnect in autonomous driving VLMs.
- Empirical Rigor: ⭐⭐⭐⭐⭐ Comprehensive ablations across modalities, layer-wise attention analysis, RL stress-testing, and zero-shot commercial model evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and rigorous experimental presentation.
- Impact: ⭐⭐⭐⭐⭐ A landmark cautionary milestone that redefines how interpretability and safety should be assessed in end-to-end driving models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Less is More: A Simple yet Effective Object-Centric Prompting Strategy for Vision-Language Reasoning in Autonomous Driving](https://en.papernotes.org/ECCV2026/vlm_reasoning/less_is_more_a_simple_yet_effective_object-centric_prompting_strategy_for_vision/)
- [\[NeurIPS 2026\] Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs](visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms.md)
- [\[NeurIPS 2026\] ThinkJEPA: Empowering Latent World Models with Large Vision–Language Reasoning Models](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/thinkjepa_empowering_latent_world_models_with_large_vision-language_reasoning_mo/)
- [\[NeurIPS 2026\] AVIS: Adaptive Test-Time Scaling for Vision–Language Models](avis_adaptive_test-time_scaling_for_visionlanguage_models.md)
- [\[ICLR 2026\] More Thought, Less Accuracy? On the Dual Nature of Reasoning in Vision-Language Models](../../ICLR2026/vlm_reasoning/more_thought_less_accuracy_on_the_dual_nature_of_reasoning_in_vision-language_mo.md)

</div>

<!-- RELATED:END -->
