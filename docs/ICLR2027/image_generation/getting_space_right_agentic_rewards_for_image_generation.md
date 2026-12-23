---
title: >-
  [Paper Note] Getting Space Right: Agentic Rewards for Image Generation
description: >-
  [ICLR 2027][Image Generation][Agentic Reward Model] SpatialCritic pairs a spatial perception harness with RLVR alignment and CCG-guided curriculum RL to reach 95.1% on SpaRW-Eval and raise SD3.5-Medium/BAGEL averages to 83.9/86.5.
tags:
  - ICLR 2027
  - Image Generation
  - Spatial Reasoning
  - Agentic Reward Model
  - Curriculum Learning
date: 2026-12-19
content_hash: 2c22986f166d701e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/getting_space_right_agentic_rewards_for_image_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/getting_space_right_agentic_rewards_for_image_generation/) for clean math rendering, diagrams, and cross-venue search.

# Getting Space Right: Agentic Rewards for Image Generation

**Conference**: ICLR 2027  
**arXiv**: [2610.14852](https://arxiv.org/abs/2610.14852)  
**OpenReview**: [https://openreview.net/forum?id=rDGEZVbqqc](https://openreview.net/forum?id=rDGEZVbqqc)  
**Area**: Image Generation  
**Keywords**: Text-to-Image Generation, Spatial Reasoning, Agentic Reward Model, Reinforcement Learning, Curriculum Learning  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/getting_space_right_agentic_rewards_for_image_generation/](https://en.papernotes.org/ICLR2027/image_generation/getting_space_right_agentic_rewards_for_image_generation/)  

## TL;DR
To resolve in-domain gains paired with out-of-domain degradation in spatial text-to-image (T2I) reinforcement learning, this paper introduces SpatialCritic—an agentic reward model backed by a spatial perception harness and RLVR alignment—together with Compositional Capability Graph (CCG) curriculum learning, reaching 95.1% accuracy on SpaRW-Eval with an 8B backbone (surpassing 320B GLM-5.3-Flash) and lifting average generation scores from 78.4 to 83.9 on SD3.5-Medium and from 83.2 to 86.5 on BAGEL.

## Background & Motivation
Reinforcement learning (RL) has become the prevailing post-training paradigm for aligning text-to-image (T2I) models with fine-grained spatial constraints. Existing work focuses primarily on policy optimization algorithms such as Flow-GRPO, DiffusionNFT, and AWM, implicitly assuming that online rollouts support effective learning and that reward signals remain trustworthy. In spatial T2I post-training, however, repurposing benchmarks like GenEval as training prompts and rule-based online rewards triggers severe generalization collapse: in-domain accuracy climbs steadily while out-of-domain performance falls below the pretrained baseline.

This failure exposes two fundamental bottlenecks outside policy optimization. First, existing spatial rewards are brittle in open-world settings: fixed detector rules fail under occlusion and novel spatial compositions; regression-based reward models treat vision-language models (VLMs) as black-box feature extractors and underutilize reasoning and geometric depth priors; and generative reward models rely on ungrounded teacher rationales that struggle with precise geometric quantities such as depth ordering, occlusion boundaries, and object orientation. Second, online rollouts lack progressive organization: reusing benchmark prompts demands joint satisfaction of complex constraints from the outset, bypassing foundational capabilities such as counting, 2D position, depth, and topology before composing them.

This paper tackles both bottlenecks simultaneously by turning reward verification into grounded, on-demand tool use and organizing policy rollouts along explicit capability dependencies. **Core idea: build SpatialCritic, an agentic reward model equipped with a spatial perception harness and aligned via RLVR, and pair it with mastery-guided curriculum learning over a Compositional Capability Graph (CCG) for generalizable spatial T2I RL post-training.**

## Method

### Overall Architecture
The framework consists of two tightly coupled stages: agentic spatial reward modeling and curriculum-guided T2I reinforcement learning. In the first stage, SpatialCritic takes a prompt and a pair of candidate images, decomposes the prompt into atomic spatial claims via a spatial perception harness, selectively invokes specialized vision tools under perceptual uncertainty, and integrates the resulting observations into a preference verdict; to eliminate policy–harness mismatch, the authors construct a counterfactual spatial preference dataset and align the agent via RLVR (GRPO) with outcome rewards and token-budget penalties. In the second stage, the aligned SpatialCritic serves as the online reward inside Flow-GRPO, while a Compositional Capability Graph (CCG) schedules rollouts from foundational capabilities to higher-order compositions using mastery-based unlocking, periodic review, and targeted remediation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Prompt & Candidate Image Pair"] --> B["Spatial Perception Harness<br/>Decompose→Dual-Path Plan→Execute→Integrate"]
    C["Counterfactual Spatial Preference Dataset<br/>Single-Constraint Perturb→Multi-Gen→VLM & Human Audit"] --> D["Agent-Harness Alignment via RLVR<br/>Outcome Reward + Token Penalty (GRPO)"]
    B --> D
    D -->|Online Spatial Rewards| E["Compositional Capability Graph & Curriculum RL<br/>CCG Unlock→Flow-GRPO→Review & Remediation"]
    E --> F["Output: Spatially Aligned T2I Model"]
```

### Key Designs

**1. Spatial Perception Harness: balancing standardized verification for frequent relations with open-world compositional flexibility**

Standalone VLMs struggle to resolve fine-grained depth ordering, occlusion boundaries, and object orientation, whereas static detector pipelines such as SpatialReward fix a predefined verification routine per task category before seeing the image and therefore fail on unseen open-world compositions. SpatialCritic packages a modular perceptual toolkit—covering grounding, counting, segmentation, depth estimation, 3D geometry, orientation, and contextual checks—together with structured skill guidance inside a spatial perception harness. The agent executes four interactive stages: claim decomposition (splitting the prompt into atomic spatial claims and flagging perceptual uncertainties), tool planning, tool execution, and evidence integration.

The key mechanism is dual-path tool planning. Whenever an uncertain claim matches a high-frequency canonical spatial relation (such as relative depth ordering between two objects), the agent invokes a standardized skill with a fixed local tool routine and consistent evidence interpretation. For complex or unfamiliar compositions that require query-specific reasoning (such as counting dogs around a fountain subject to their orientation relative to the fountain), the harness exposes an open tool catalog with capability descriptions so the agent can compose and sequence targeted tool calls before aggregating the observations into a final verdict.

**2. Counterfactual Spatial Preference Dataset: single-constraint perturbations with multi-stage validation for high-purity preference supervision**

Even with a well-engineered harness, an unaligned VLM policy suffers from redundant or failed tool calls, conflicting tool observations, and confusion among similar tools. Because both VLM competence and tool reliability vary across spatial tasks, this agent–harness mismatch cannot be eliminated purely through static prompt engineering and instead requires interactive RL on verifiable preference data.

To ensure both broad visual diversity and reliable labels, the authors build a four-stage counterfactual pipeline spanning 36 scene settings and 13 spatial task categories (holding out 3D pose from agent training to test generalization). First, DeepSeek-V4-Flash jointly generates an unambiguous reference prompt and three counterfactual alternatives conditioned on scene and category constraints, where each alternative violates a single constraint while keeping other content unchanged. Second, a separate DeepSeek-V4-Flash review call filters out ambiguous, physically implausible, or weakly violated pairs. Third, FLUX.2-dev, Hunyuan-Image-3.0, and Qwen-Image render each pair using the same generator within a pair to prevent style confounding, followed by Qwen-VL-235B image-level verification of reference compliance and the intended violation, with Best-of-N selection picking the highest-scoring compliant image as the positive sample. Fourth, human annotators independently audit retained pairs under the same criteria and discard the counterfactual text, leaving verified reference-and-pair tuples. Hard-set mining (filtering cases where the tool-free base VLM fails), category rebalancing, and deduplication yield a balanced training set of 4,389 pairs.

**3. Agent-Harness Alignment via RLVR: jointly optimizing judgment accuracy and token efficiency under verifiable outcomes**

Keeping the harness and underlying vision tools frozen, the authors align the VLM policy's tool-selection and evidence-integration behavior through Reinforcement Learning with Verifiable Rewards (RLVR). Optimizing purely for final correctness risks verbose reasoning and unnecessary tool calls, which slow down online T2I RL and introduce noisy observations.

To prevent this, the reward combines an outcome reward with a clipped token-budget penalty that activates only when the preference prediction is correct:

$$\mathcal{R}(\bm{\tau}) = \mathcal{R}_{\mathrm{out}}(\bm{\tau}) + \mathbb{I}[\hat{y}(\bm{\tau}) = y^{\mathrm{gt}}]\,\operatorname{clip}\!\left(\mathcal{R}_{\mathrm{tok}}(\bm{\tau}), -\kappa, 0\right)$$

Here the outcome reward assigns $+1$, $-1$, and $-1.5$ for correct, incorrect, and invalid outputs, respectively. The token penalty is $\mathcal{R}_{\mathrm{tok}}(\bm{\tau}) = -\alpha \max(0, \bm{n}_{\mathrm{tok}} - \bm{n}_0)$, counting only agent-generated tokens (excluding input prompts and tool observations), with a free budget of $\bm{n}_0 = 400$ tokens, per-token penalty $\alpha = 1.25 \times 10^{-3}$, and lower clip $-\kappa$. Conditioning the penalty on correctness stops the policy from sacrificing accuracy to save tokens while encouraging decisive constraint identification, fewer irrelevant tool calls, and concise reasoning.

**4. Compositional Capability Graph & Curriculum RL: dependency-driven unlocking with periodic review and targeted remediation**

Even with an accurate reward model, training directly on an unstructured mix of complex spatial prompts hinders joint constraint satisfaction. The paper observes that higher-order spatial tasks compose shared foundational capabilities in distinct ways rather than forming a single linear easy-to-hard ladder: multi-object layout depends on counting, position, and topology, whereas occlusion depends on depth and topology, sharing the topology prerequisite. Accordingly, the authors define a 13-node directed acyclic Compositional Capability Graph (CCG), where each directed edge enforces a prerequisite ordering.

During training, each capability maintains an exponentially smoothed evaluation reward $\bar{\mathcal{S}}_v$ and assessment count $n_v$, defining a mastered set $\mathcal{M}$ and an assessment-limit fallback set $\mathcal{F}$:

$$\mathcal{M} = \bigl\{v \in \mathcal{V} \mid \bar{\mathcal{S}}_v \ge \tau,\; n_v \ge N_{\min}\bigr\},\quad \mathcal{F} = \bigl\{v \in \mathcal{V} \mid v \notin \mathcal{M},\; n_v \ge N_{\max}\bigr\}$$

A downstream capability $v$ becomes unlocked once all of its prerequisites $\mathcal{P}(v)$ lie in $\mathcal{M} \cup \mathcal{F}$ ($\operatorname{Unlocked}(v) \iff \mathcal{P}(v) \subseteq \mathcal{M} \cup \mathcal{F}$), where $\mathcal{F}$ prevents curriculum deadlock if a single hard capability stalls. Beyond forward progression, periodic review re-evaluates capabilities in $\mathcal{M} \cup \mathcal{F}$ on both individual and compositional prompts; any capability dropping below the mastery threshold is removed from $\mathcal{M}$ into a remediation set $\mathcal{C}$, which receives targeted revisit training before forward progression resumes.

### A Worked Example
Consider a complex prompt requiring verification of both the orientation and count of multiple dogs around a fountain (Fig. 3(b)). In claim decomposition, SpatialCritic splits the prompt into object presence, orientation relative to the fountain, and count constraints, flagging orientation and count as uncertain. Because no single fixed routine covers this composition, the open tool catalog guides the agent to ground the fountain and each dog instance, estimate each dog's orientation relative to the fountain, and aggregate those relations to verify the requested count before rendering its preference verdict. In downstream curriculum RL (Fig. 5), once Count, Position, Topology, and Depth each satisfy $\bar{\mathcal{S}}_v \ge 0.60$ with at least $N_{\min} = 200$ assessments, they enter $\mathcal{M}$, unlocking both Layout (requiring Count, Position, Topology) and Occlusion (requiring Topology, Depth). If a subsequent joint review over Count, Position, and Occlusion reveals that only Count falls below mastery, the scheduler forms $\mathcal{C}=\{\text{Count}\}$ and runs counting-focused remediation to restore performance under joint constraints.

### Loss & Training
SpatialCritic fine-tunes Qwen3-VL-8B (with Qwen3-VL-30B also evaluated under the same harness) using GRPO on 4,389 spatial preference pairs across 16 GPUs, sampling $G$ rollouts per randomly ordered image pair and updating via group-relative reward advantages ($\bm{n}_0 = 400$, $\alpha = 1.25 \times 10^{-3}$). Downstream T2I post-training applies Flow-GRPO to SD3.5-Medium and BAGEL; each iteration samples 24 images for each of 24 prompts and evaluates 4 images per group to track capability mastery with threshold $\tau = 0.60$ and minimum assessment count $N_{\min} = 200$.

## Key Experimental Results

### Main Results

**Table 1: Spatial preference verification accuracy (%) on SpaRW-Eval (5,572 pairs)**

| Model | Params | Count | Depth | Orient | Pos-2D | Layout | Occl | 3D-Pose (held-out) | Overall↑ |
|-------|--------|-------|-------|--------|--------|--------|------|--------------------|----------|
| CLIP | 0.4B | 84.4 | 52.8 | 62.0 | 50.6 | 66.7 | 63.1 | 76.5 | 75.3 |
| HPSv2 | 1.0B | 90.8 | 67.6 | 72.8 | 46.8 | 76.0 | 52.3 | 75.4 | 83.1 |
| UnifiedReward | 7B | 89.9 | 63.9 | 71.7 | 57.0 | 81.3 | 66.2 | 87.1 | 85.7 |
| SpatialScore | 7B | 92.7 | 76.9 | 84.8 | 86.1 | 90.7 | 80.0 | 61.7 | 87.5 |
| Qwen3-VL-8B | 8B | 85.3 | 58.3 | 67.4 | 48.1 | 81.3 | 67.7 | 91.0 | 84.9 |
| Qwen3-VL-30B | 30B | 92.7 | 84.3 | 78.3 | 69.6 | 85.3 | 80.0 | 94.4 | 93.7 |
| GLM-5.3-Flash | 320B | 99.1 | 87.0 | 92.4 | 74.7 | 94.7 | 86.2 | 97.0 | 94.5 |
| Gemini 3.8 Flash (proprietary) | — | 98.2 | 91.7 | 87.0 | 97.5 | 94.7 | 87.7 | 97.4 | 96.7 |
| **SpatialCritic (w/ AHA)** | **8B** | **98.2** | **90.7** | **85.9** | **81.0** | **94.7** | **81.5** | **95.6** | **95.1** |
| **SpatialCritic** | **30B** | **95.4** | **88.0** | **90.2** | **91.1** | **90.7** | **78.5** | **95.9** | **95.5** |

**Table 2: Reward-guided T2I RL post-training across TIIF-Bench, UniGenBench++, SpatialGenEval, and preference scores**

| Backbone & Method | Reward | TIIF (BR / AR / RR) | UniGen++ (2D / 3D) | SpatialGenEval (Basic / Spatial) | IR / PS / HPS | Avg↑ |
|-------------------|--------|---------------------|--------------------|----------------------------------|---------------|------|
| SD3.5-Medium (base) | — | 82.2 / 77.6 / 68.0 | 82.9 / 81.4 | 92.0 / 65.0 | 0.740 / 0.851 / 0.283 | 78.4 |
| w/ Flow-GRPO | GenEval | 57.8 / 53.7 / 45.4 | 43.6 / 38.7 | 75.9 / 48.1 | -1.317 / 0.727 / 0.162 | 51.9 |
| w/ Flow-GRPO | SpatialReward | 81.3 / 80.1 / 69.6 | 76.2 / 77.3 | 92.6 / 65.0 | 0.451 / 0.823 / 0.259 | 77.4 |
| w/ Flow-GRPO | SpatialScore | 83.4 / 80.9 / 69.4 | 92.1 / 78.7 | 93.7 / 67.3 | 0.885 / 0.857 / 0.306 | 80.8 |
| w/ DiffusionNFT | GenEval-2 | 85.1 / 83.7 / 73.4 | 89.0 / 82.8 | 94.0 / 68.3 | 0.588 / 0.823 / 0.271 | 82.3 |
| **w/ Flow-GRPO (CL)** | **SpatialCritic** | **86.2 / 83.9 / 74.1** | **93.3 / 85.3** | **95.0 / 69.5** | **0.908 / 0.857 / 0.305** | **83.9** |
| BAGEL (base) | — | 86.4 / 82.5 / 73.8 | 91.8 / 82.8 | 94.2 / 70.9 | 0.753 / 0.855 / 0.283 | 83.2 |
| w/ Flow-GRPO | GenEval | 85.0 / 78.4 / 72.4 | 88.0 / 77.3 | 78.9 / 62.3 | 0.666 / 0.832 / 0.268 | 77.5 |
| w/ DiffusionNFT | GenEval-2 | 87.6 / 80.7 / 77.3 | 90.6 / 87.3 | 92.2 / 70.0 | 0.764 / 0.826 / 0.257 | 83.7 |
| **w/ Flow-GRPO (CL)** | **SpatialCritic** | **88.3 / 83.9 / 77.1** | **94.6 / 89.3** | **94.7 / 77.8** | **0.802 / 0.913 / 0.298** | **86.5** |

### Ablation Study

| Config | Metric | Note |
|--------|--------|------|
| Qwen3-VL-8B (no harness) | SpaRW-Eval 84.9% | Base VLM struggles on Depth (58.3%) and Pos-2D (48.1%) |
| SpatialCritic 8B (harness only, w/o AHA) | SpaRW-Eval 92.9% | Adding the spatial perception harness yields +8.0 pp (+9.4% relative) |
| SpatialCritic 8B (full, w/ AHA) | SpaRW-Eval 95.1% | RLVR alignment adds +2.2 pp (+12.0% relative over base); case study cuts tokens from 67 to 49 and normalized latency from 1.000 to 0.653 |
| SD3.5-Medium + SpatialCritic (w/o CL) | Avg 81.9 / Spatial 67.0% | Non-curriculum RL on GenEval-2 prompts trails DiffusionNFT+GenEval-2 (82.3) |
| SD3.5-Medium + SpatialCritic (w/ CL) | Avg 83.9 / Spatial 69.5% | CCG curriculum adds +2.0 Avg and +2.5% SpatialGenEval Spatial |
| BAGEL + SpatialCritic (w/o CL) | Avg 83.7 / Spatial 73.1% | Non-curriculum RL improves over base (83.2) by only +0.5 |
| BAGEL + SpatialCritic (w/ CL) | Avg 86.5 / Spatial 77.8% | CCG curriculum adds +2.8 Avg and +4.7% SpatialGenEval Spatial |

### Key Findings
- **Harness and RLVR alignment deliver complementary gains**: On SpaRW-Eval, adding the spatial perception harness alone lifts the 8B backbone from 84.9% to 92.9%, and RLVR agent–harness alignment (AHA) pushes it to 95.1%, outperforming 320B GLM-5.3-Flash (94.5%) with a 40x smaller model. On the held-out 3D-Pose category, accuracy also rises from 91.0% to 95.6%, confirming cross-category transfer of tool composition.
- **Best-of-N selection confirms reward fidelity**: On SD3.5-Medium Best-of-N image selection, SpatialCritic achieves 74.44% overall accuracy—surpassing GLM-5.3-Flash (71.76%) and the selection-free baseline (70.76%)—and ranks first in 9 of 10 categories, including all five geometry and spatial-relation dimensions (reaching 73.33% on Position vs. 67.64% for the strongest baseline).
- **Accurate rewards alone are insufficient without curriculum scheduling**: Running Flow-GRPO with SpatialCritic on unstructured prompts yields mixed results on both SD3.5-Medium (81.9) and BAGEL (83.7). Adding CCG-guided progression, review, and remediation unlocks consistent gains across instruction following, 2D/3D semantics, spatial accuracy, and preference metrics (IR/PS/HPS), while completely avoiding the out-of-domain collapse caused by GenEval rule rewards (where SD3.5-Medium drops from 78.4 to 51.9).

## Highlights & Insights
- **Turning a reward model into an aligned tool-using agent**: Combining standardized skills for high-frequency relations with an open catalog for novel compositions—and aligning tool selection via RLVR—allows an 8B model to outperform a 320B VLM while cutting redundant tool calls and latency through correctness-conditioned token penalties.
- **Pinpointing the dual cause of spatial RL generalization collapse**: Rather than tweaking policy-optimization objectives, the paper demonstrates that unreliable rewards and unstructured complex rollouts jointly drive out-of-domain degradation, and proves empirically that strong rewards and capability-graph curricula are mutually indispensable.
- **Broad transferability of CCG and conditional token penalties**: Modeling shared prerequisites as a DAG with fallback unlocking and periodic remediation transfers cleanly to temporal physics alignment in video generation, GUI agents, and multi-step code generation; correctness-conditioned token penalties are equally reusable for any tool-augmented reasoning model.

## Limitations & Future Work
- **Fixed tool configuration and untested fault tolerance**: As noted by the authors, all experiments rely on a fixed perceptual toolkit, leaving cross-tool transfer when underlying detectors are upgraded or swapped—as well as robustness to transient tool failures or missing outputs—unexplored.
- **Dependence on large models in data and evaluation**: Counterfactual preference construction relies on synthetic generation and Qwen-VL-235B filtering (despite human auditing), which may retain generator biases; downstream generation benchmarks are likewise judged automatically by Qwen3-VL-235B rather than blinded human raters.
- **Online tool-invocation overhead at scale**: Although token penalties shorten agent reasoning, invoking external vision foundation models inside every online RL iteration introduces system latency and scheduling overhead that merits asynchronous batching or caching in larger-scale runs.

## Related Work & Insights
- **vs SpatialReward (Zhou et al., 2026b)**: Both methods ground spatial verification with expert vision detectors, but SpatialReward hard-codes a predefined verification routine per task category prior to observation; SpatialCritic learns per-claim dynamic tool planning aligned via RLVR, raising SD3.5-Medium post-training average from 77.4 to 83.9.
- **vs SpatialScore (Tang et al., 2026) & UnifiedReward (Wang et al., 2025c)**: Regression-based and multi-dimensional scalar reward models treat VLMs as static feature extractors and struggle on depth, occlusion, and unseen 3D pose (SpatialScore scores only 61.7% on 3D-Pose); SpatialCritic's grounded tool reasoning outperforms SpatialScore by 7.6 percentage points overall on SpaRW-Eval (95.1% vs. 87.5%).
- **vs Flow-GRPO / DiffusionNFT + GenEval-2**: Prior diffusion RL pipelines focus on optimizer design and benchmark-derived rewards without capability staging; layering SpatialCritic and CCG curriculum on top of standard Flow-GRPO achieves stronger gains on both SD3.5-Medium and BAGEL without modifying the underlying optimizer.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Combines an aligned tool-using agentic reward model with a Compositional Capability Graph curriculum to address the overlooked reward and rollout bottlenecks in spatial T2I RL.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validated across 5,572 preference pairs, Best-of-N selection, and multi-benchmark RL post-training on both SD3.5-Medium and BAGEL with clear ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression from the generalization-collapse diagnosis to tightly integrated dual-module designs and informative figures.
- Value: ⭐⭐⭐⭐⭐ Demonstrates that an 8B tool-aligned reward model can beat a 320B VLM and provides a reusable CCG curriculum blueprint for multimodal post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] WeAgent-MMGenEdit: A Full-Stack Recipe for Multimodal Agentic Image Generation and Editing](weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an.md)
- [\[ECCV 2024\] Getting it Right: Improving Spatial Consistency in Text-to-Image Models](../../ECCV2024/image_generation/getting_it_right_improving_spatial_consistency_in_text-to-image_models.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)
- [\[ICLR 2027\] From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models](from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode.md)
- [\[ICLR 2027\] SALD: Self-Referenced Advantage Learning for Diffusion Models](sald_self-referenced_advantage_learning_for_diffusion_models.md)

</div>

<!-- RELATED:END -->
