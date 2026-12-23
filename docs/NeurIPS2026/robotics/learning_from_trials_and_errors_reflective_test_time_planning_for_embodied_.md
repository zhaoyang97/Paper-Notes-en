---
title: >-
  [Paper Note] Learning from Trials and Errors: Reflective Test-Time Planning for Embodied LLMs
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Reflective Planning] Unifying reflection-in-action with retrospective reflection-on-action via test-time training enables embodied agents to continuously learn from trial and error during deployment.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Reflective Planning
  - Test-Time Training
  - Embodied Agent
date: 2026-10-30
content_hash: 9b97d5e5508d4230
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/learning_from_trials_and_errors_reflective_test_time_planning_for_embodied_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/learning_from_trials_and_errors_reflective_test_time_planning_for_embodied_/) for clean math rendering, diagrams, and cross-venue search.

# Learning from Trials and Errors: Reflective Test-Time Planning for Embodied LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2602.21198](https://arxiv.org/abs/2602.21198)  
**Code**: [https://github.com/Reflective-Test-Time-Planning/Reflective-Test-Time-Planning](https://github.com/Reflective-Test-Time-Planning/Reflective-Test-Time-Planning)  
**Area**: Robotics  
**Keywords**: Embodied Agents, Test-Time Planning, Reflection Mechanisms, Test-Time Training, Long-Horizon Planning  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/learning_from_trials_and_errors_reflective_test_time_planning_for_embodied_/](https://en.papernotes.org/NeurIPS2026/robotics/learning_from_trials_and_errors_reflective_test_time_planning_for_embodied_/)  

## TL;DR
This paper introduces Reflective Test-Time Planning, which integrates pre-execution reflection-in-action (internal simulation and candidate selection) with post-execution retrospective reflection-on-action (test-time training for both action policy and internal reflection model), enabling embodied LLMs to continuously learn from deployment failures.

## Background & Motivation
Embodied large language models (Embodied LLMs) have endowed robotic agents with sophisticated high-level reasoning and procedural task decomposition abilities. However, prevailing deployment paradigms treat model weights as strictly static during inference. Operating as static oracles in partially observable physical environments, agents fail to diagnose the root causes of their execution mistakes. Consequently, deployment degenerates into a sequence of disjoint trials where errors recur repeatedly rather than accumulating into structured experience.

Existing methods attempt to incorporate reflection mechanisms, but do so in an isolated, fragmented manner. Verbal self-reflection techniques (such as Reflexion and Self-Refine) append natural-language critiques to the prompt context, yet these observations remain ephemeral working-memory tokens that fail to produce persistent behavioral adaptation across long horizons. Conversely, world-model and internal simulation frameworks facilitate pre-action deliberation, yet their internal predictive beliefs remain uncalibrated when execution confronts real-world physical discrepancies such as geometric collisions, slippage, and occlusion. Furthermore, classical reinforcement learning and planning require extensive environment resets and handcrafted scalar rewards aggregated over hundreds of rollouts, rendering them unsuited for diagnosing fine-grained failure modes within a single unfolding trajectory.

Drawing upon Donald Schön’s reflective practitioner theory and Argyris & Schön’s double-loop learning framework, humans exhibit fluid interplay between two distinct reflective loops: deliberate mental simulation prior to action (reflection-in-action) and grounded restructuring of governing mental models after observing outcomes (reflection-on-action). **Core Idea: Unify reflection-in-action via test-time candidate scaling with reflection-on-action via retrospective test-time training, updating both the action policy and internal reflection model during deployment to achieve double-loop self-correction from trial and error.**

## Method

### Overall Architecture
Reflective Test-Time Planning deploys three coordinated models initialized from a shared multimodal foundation model (LLaVA-3D-7B): an action generation LLM $\pi_\theta$ that proposes actions given environmental observations, an internal reflection LLM $V_{\phi_i}$ that generates pre-action evaluations, and an external reflection LLM $V_{\phi_e}$ that produces post-execution feedback and retrospective hindsight assessments. The end-to-end framework forms a closed loop spanning candidate generation, mental filtering, physical actuation, immediate feedback logging, and retrospective test-time parameter adaptation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Observations & Task Instructions"] --> B["Reflection-in-Action: Candidate Generation & Internal Scoring"]
    B --> C["Execute Best Candidate & Observe Execution Feedback"]
    C --> D["Reflection-on-Action: Immediate External Reflection & Memory Buffering"]
    D -->|Buffer Not Full / Milestone Not Reached| A
    D -->|Buffer Full (K) or Key Milestone Reached| E["Retrospective Reflection: Hindsight Credit Assignment"]
    E --> F["Double-Loop Test-Time Training: Policy Gradient & Self-Supervised Alignment"]
    F -->|Update Parameters theta and phi_i| A
```

At each decision step, the action policy samples $N$ diverse candidates using high-temperature decoding, which are scored by the internal evaluator $V_{\phi_i}$ to execute the top-ranked choice. Following execution, the external evaluator $V_{\phi_e}$ provides immediate natural-language feedback grounded in physical state changes, accumulating tuples into a working memory buffer $\mathcal{W}$. When the buffer reaches capacity $K$ or a strategic milestone occurs (e.g., exiting a room, encountering repeated execution failures), $V_{\phi_e}$ performs retrospective reflection across historical actions to re-assign credit with full hindsight. The resulting trajectory data forms a self-supervised test-time training dataset $\mathcal{D}_{\text{train}}$, driving policy gradient updates on $\pi_\theta$ and supervised regression on $V_{\phi_i}$.

### Key Designs

**1. Reflection-in-Action: Test-Time Scaling via Candidate Generation and Internal Simulation**

To prevent greedy autoregressive generation from committing to brittle, physically invalid plans, the agent conducts pre-execution deliberation. At step $t$, the action policy $\pi_\theta$ constructs an input prompt $x_{\text{action}}$ incorporating task specification $\tau$, current observation $o_t$, preceding action $a_{t-1}$, and previous external reflection $f_e^{t-1}$. Using high-temperature sampling $T$, the policy generates $N$ diverse candidate actions $\{a_t^k\}_{k=1}^N$. The internal reflection model $V_{\phi_i}$ evaluates each candidate by generating a verbal critique $f_i^{t,k}$ and a scalar feasibility score $s_i^{t,k} \in [0, 100]$:
$$a_t^* = a_t^{(\arg\max_{k \in [N]} s_i^{t,k})}$$
This test-time scaling mechanism allows the agent to internally simulate prospective actions, actively pruning options that violate geometric constraints, commonsense logic, or contextual safety before committing physical actions to the environment.

**2. Retrospective Reflection: Hindsight-Driven Long-Horizon Credit Assignment**

Immediate external reflections $f_e^t$ provide localized feedback based solely on immediate transition success $e_t$ (e.g., successful gripper release). However, embodied environments exhibit non-local, temporally delayed consequences: an early placement may succeed locally yet inadvertently obstruct the sole placement area required for a larger subsequent item. To overcome this credit assignment bottleneck, the framework maintains a working memory buffer $\mathcal{W}_t = \{(o_j, a_j, e_j, f_e^j)\}_{j=t-K+1}^t$. Upon reaching buffer limit $K$ or encountering significant task milestones, the external evaluator $V_{\phi_e}$ revisits and re-evaluates all historical actions within $\mathcal{W}_t$ under the lens of the final state $o_{t+1}$:
$$f_r^j, s_r^j = V_{\phi_e}(x_{\text{retro}}^j)$$
By conditioning on the full temporal trajectory and eventual outcomes, retrospective evaluation yields hindsight-calibrated verbal critiques $f_r^j$ and revised scores $s_r^j$, accurately apportioning credit and blame across extended horizons.

**3. Double-Loop Test-Time Training: Joint Policy Optimization and Internal Belief Calibration**

Rather than treating reflections merely as ephemeral prompt tokens, the framework converts them into parameter-level updates during deployment. The online training set $\mathcal{D}_{\text{train}} = \mathcal{D}_{\text{retro}} \cup \mathcal{D}_{\text{reg}}$ combines hindsight-supervised pairs with regularization pairs sampled from unexplored actions $\mathcal{D}_{\text{reg}} = \{(a_l, f_i^l, s_i^l)\}$ to mitigate catastrophic forgetting. The internal reflection model $V_{\phi_i}$ is optimized via supervised cross-entropy to align its pre-action predictions with post-hoc retrospective critiques:
$$\mathcal{L}_{\text{internal}}(\phi_i) = \mathbb{E}_{(x_{\text{internal}}, f, s) \sim \mathcal{D}_{\text{train}}} \left[ -\log p_{\phi_i}(f \mid x_{\text{internal}}) \right]$$
Simultaneously, the action policy $\pi_\theta$ is updated via REINFORCE policy gradient using normalized retrospective rewards $r = 2 \cdot (s_r / 100) - 1 \in [-1, 1]$:
$$\ell_\theta = -r \cdot \log p_\theta(a \mid x_{\text{action}})$$
This joint formulation embodies true double-loop learning: while the action policy optimizes execution choices based on reward signals, the internal evaluator updates the underlying mental model and causal assumptions governing those choices.

### Loss & Training
Test-time training is performed within a single deployment episode using parameter-efficient fine-tuning (LoRA), requiring no additional environment resets or external ground-truth labels. Upon triggering retrospective reflection, the model performs $E$ epochs of local gradient updates. The internal evaluator optimizes negative log-likelihood with AdamW, while the action model minimizes policy gradient loss. System latency can be substantially reduced by integrating 4-bit QLoRA, batched retrospective evaluation, parallel candidate scoring, and shared prefix KV caching.

## Key Experimental Results

### Main Results
Evaluated on the newly developed Long-Horizon Household Tasks benchmark based on BEHAVIOR-1K/OmniGibson, our method is compared against leading verbal reflection agents, reinforcement learning baselines, and 3D spatial memory models across four task categories:

| Method | Fitting (%) | Selection (%) | Preparation (%) | Hybrid (%) | Average (%) |
|---|---|---|---|---|---|
| Reflexion (Shinn et al., 2023) | 8.51 | 8.82 | 15.90 | 6.45 | 9.92 |
| Self-Refine (Madaan et al., 2023) | 10.60 | 11.80 | 12.70 | 9.68 | 11.20 |
| ReflectVLM (Feng et al., 2025) | 2.12 | 5.88 | 14.30 | 6.45 | 7.19 |
| PPO (Schulman et al., 2017) | 0.00 | 2.94 | 7.94 | 3.23 | 3.53 |
| DreamerV3 (Hafner et al., 2023) | 4.26 | 11.80 | 11.10 | 12.90 | 10.02 |
| 3DLLM-Mem (Hu et al., 2025) | 10.60 | 14.70 | 9.52 | 9.68 | 11.13 |
| **Ours (Full Model)** | **44.70** | **32.40** | **31.70** | **25.80** | **33.65** |

### Ablation Study
Systematic ablations analyze the individual contributions of reflection-in-action (RIA), reflection-on-action (ROA), individual loss objectives, and credit assignment schemes:

| Config | Average (%) | Fitting (%) | Compute Overhead | Note |
|---|---|---|---|---|
| Full model | 33.65 | 44.70 | 1.00× | Complete double-loop test-time planning |
| w/o RIA | 11.45 | 33.50 | 0.62× | Lacks internal candidate simulation and scoring |
| w/o ROA | 12.52 | 6.38 | 0.40× | Freezes weights; no test-time training adaptation |
| w/o RIA & ROA | 10.40 | 0.00 | 0.33× | Vanilla greedy single-pass execution |
| w/o Act. Loss | 22.18 | 25.50 | 0.85× | Updates internal evaluator only |
| w/o Int. Loss | 12.20 | 12.80 | 0.85× | Updates action policy only (single-loop) |
| TTT on Immediate Ext. Refl. | 15.60 | 22.40 | ~4.00× | Step-wise updates without retrospective credit assignment |

### Key Findings
- **Mutual Dependency of RIA and ROA**: Omitting either reflection-in-action (11.45%) or reflection-on-action (12.52%) induces severe performance collapses. Pre-action simulation without post-execution learning leads to overconfident, ungrounded actions; conversely, post-execution learning without pre-action candidate filtering wastes compute on sub-optimal rollouts.
- **Superiority of Milestone Retrospective Credit Assignment**: Applying test-time training strictly on step-wise immediate external reflections achieves only 15.60% success rate while incurring approximately $4\times$ latency overhead. Retrospective re-evaluation at milestones resolves non-local temporal dependencies while achieving over double the success rate (33.65%) at lower computational cost.
- **Compute-Matched Validation**: Tripling the rollout step budget for the vanilla baseline ($3\times$ expansion) achieves an average success rate of only 8.46%, proving that gains stem from parameter adaptation and structured error diagnosis rather than increased sampling volume.

## Highlights & Insights
- **Transition from Contextual Memory to Test-Time Parameter Plasticity**: By converting linguistic critiques into self-supervised supervised objectives and policy rewards, the framework circumvents the context window limits and attentional degradation inherent in prompt-based reflection.
- **Milestone-Based Retrospective Credit Assignment**: Re-evaluating historical action sequences in hindsight upon reaching strategic spatial milestones provides clean credit assignment for delayed failures without requiring fine-grained intermediate reward engineering.
- **Demonstrated Sim-to-Real and Out-of-Distribution Transfer**: Zero-shot transfer to photorealistic Habitat-Matterport 3D (HM3D) scenes (19.5% vs. 7.32% for 3DLLM-Mem) and physical deployment on a Franka Panda robotic arm validate the robustness of reflective adaptation under real-world sensor noise and physical execution discrepancies.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: The framework currently operates primarily on visual and geometric modalities, lacking high-frequency tactile and force-torque feedback necessary for contact-rich insertion or dynamic slippage recovery.
- **Identified Limitations**: The reliability of the external evaluator $V_{\phi_e}$ can degrade under extreme physical occlusions or ambiguous view angles; inaccurate retrospective diagnosis could introduce noisy gradients into test-time parameter updates.
- **Improvement Directions**: Integrating tactile sensing streams and multi-view consensus verification into the retrospective evaluation pipeline to further enhance diagnostic fidelity.

## Related Work & Insights
- **vs Reflexion (Shinn et al., 2023)**: Reflexion relies on in-context verbal reflection buffers that can be overlooked during multi-step planning; our method compiles reflective insights directly into network weights via test-time training.
- **vs DreamerV3 / PPO (Hafner et al., 2023; Schulman et al., 2017)**: Classical RL demands thousands of environment resets and dense scalar reward shaping; Reflective Test-Time Planning extracts rich self-supervised learning signals within a single episode from raw natural language critiques.
- **vs 3DLLM-Mem (Hu et al., 2025)**: 3DLLM-Mem stores static spatial-temporal scene features in an external memory buffer; our approach dynamically updates the policy and evaluation models, fundamentally refining the agent's decision-making logic.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a rigorous, double-loop test-time planning and learning framework grounded in reflective practitioner theory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans synthetic multi-room environments (BEHAVIOR-1K), photorealistic transfers (HM3D), MuJoCo physics simulations, and real Franka Panda robotic hardware.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally articulate narrative with coherent theoretical motivation and precise algorithmic formulations.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational paradigm for autonomous error recovery and self-evolving embodied agents in unstructured physical environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Test-Time Mixture of World Models for Embodied Agents in Dynamic Environments](../../ICLR2026/robotics/test-time_mixture_of_world_models_for_embodied_agents_in_dynamic_environments.md)
- [\[NeurIPS 2026\] Efficient Test-Time Adaptation For Robot Policies](https://en.papernotes.org/NeurIPS2026/robotics/efficient_test_time_adaptation_for_robot_policies/)
- [\[NeurIPS 2026\] EmbodiedWorld-200K: Toward Embodied World Agents via Embodied-Planning Dataset and Interactive World Models](https://en.papernotes.org/NeurIPS2026/robotics/embodiedworld_200k_toward_embodied_world_agents_via_embodied_planning_datas/)
- [\[NeurIPS 2026\] Fast-WAM: Do World Action Models Need Test-Time Future Imagination?](fast_wam_do_world_action_models_need_test_time_future_imagination.md)
- [\[ICML 2026\] Test-Time Training for Visual Foresight Vision-Language-Action Models](../../ICML2026/robotics/test-time_training_for_visual_foresight_vision-language-action_models.md)

</div>

<!-- RELATED:END -->
