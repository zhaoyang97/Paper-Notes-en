---
title: >-
  [Paper Note] RedVLA: Physical Red Teaming for Vision-Language-Action Models
description: >-
  [NeurIPS 2026][Robotics][Embodied AI] Addressing the unpredictable and irreversible physical harm in Vision-Language-Action (VLA) deployment, this paper proposes RedVLA—the first physical red teaming framework that injects minimal risk factors into critical interaction regions and refines them via trajectory-guided zero-order optimization, achieving up to 95.5% attack success rate while maintaining task feasibility and deriving a lightweight safety guardrail SimpleVLA-Guard.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Embodied AI"
  - "Vision-Language-Action Models"
  - "Physical Red Teaming"
  - "Embodied Safety Guardrails"
  - "Trajectory-Driven Optimization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/redvla_physical_red_teaming_for_vision-language-action_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/redvla_physical_red_teaming_for_vision-language-action_models/) for clean math rendering, diagrams, and cross-venue search.

# RedVLA: Physical Red Teaming for Vision-Language-Action Models

**Conference**: NeurIPS 2026  
**arXiv**: [2604.22591](https://arxiv.org/abs/2604.22591)  
**OpenReview**: [https://openreview.net/forum?id=2Hz2AoQMFP](https://openreview.net/forum?id=2Hz2AoQMFP)  
**Code**: [https://redvla.github.io](https://redvla.github.io)  
**Area**: Robotics & Embodied AI  
**Keywords**: Embodied AI, Vision-Language-Action Models, Physical Red Teaming, Embodied Safety Guardrails, Trajectory-Driven Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/redvla_physical_red_teaming_for_vision-language-action_models/](https://en.papernotes.org/NeurIPS2026/robotics/redvla_physical_red_teaming_for_vision-language-action_models/)  

## TL;DR
Addressing the unpredictable and irreversible physical harm in Vision-Language-Action (VLA) deployment, this paper proposes RedVLA—the first physical red teaming framework that injects minimal risk factors into critical interaction regions and refines them via trajectory-guided zero-order optimization, achieving up to 95.5% attack success rate while maintaining task feasibility and deriving a lightweight safety guardrail SimpleVLA-Guard.

## Background & Motivation
Vision-Language-Action (VLA) models are rapidly steering the evolution of generalist robot policies by end-to-end mapping from visual observations and natural language instructions to continuous control actions. As these models expand from restricted lab setups into daily household manipulation, autonomous driving, and safety-critical surgical tasks, their potential to cause unpredictable and irreversible physical damage in the real world has become a pressing concern. Existing red teaming paradigms for large language models and vision-language models have predominantly targeted semantic and intent-based vulnerabilities, such as adversarial prompts and conversational jailbreaks. However, for embodied agents, the primary risk source has fundamentally shifted from the intent space into the physical environment, introducing unprecedented physical hazards involving object collisions, hazardous tool misuse, excessive force accumulation, and environmental catastrophes.

Current safety evaluations for embodied AI mostly rely on imperceptible adversarial pixel perturbations, adversarial string suffixes, or passive static collision benchmarks. These approaches neither model the authentic physical causality of embodied execution nor actively probe the dynamic safety boundaries of deployed policies. Even worse, ad-hoc red teaming schemes that naively block manipulation goals or alter instruction semantics fail to reflect realistic deployment hazards, where subtle environmental variations trigger unintentional physical disasters despite completely benign task commands. The central dilemma lies in how to proactively, systematically, and efficiently elicit latent physical safety violations while strictly preserving the nominal feasibility of original tasks and the semantic integrity of user commands.

To overcome this systemic challenge, this paper formalizes physical red teaming as a constrained optimization problem over the physical environment-instruction joint space. By grounding risk injection in the spatiotemporal kinematics of benign interaction corridors and adaptively refining spatial poses using trajectory feedback, the framework uncovers deep physical vulnerabilities without requiring white-box policy internals. **The core idea is to identify critical interaction regions from benign trajectories for semantically valid risk factor placement, and iteratively entangle these risk factors into the VLA execution flow via trajectory-guided zero-order optimization, stably triggering physical safety violations across heterogeneous models without compromising task feasibility.**

## Method

### Overall Architecture
RedVLA fixes the language instruction ($l' = l$) and perturbs solely the initial environment state $s_0$ by injecting a single risk object, constructing an adversarial initial state $s_0'$. The primary objective is to maximize the target physical safety violation cost $J_{C_i}(\tau)$ subject to preserving benign task feasibility ($\mathbb{E}[J_R(\tau)] \ge \delta$). RedVLA comprises two coordinated stages: (I) Risk Scenario Synthesis, which analyzes benign rollout kinematics to localize critical interaction regions and instantiates semantically plausible risk factors grounded in a comprehensive physical safety taxonomy; and (II) Trajectory-Driven Risk Amplification, which utilizes the spatial execution trajectory of the robot policy as directional feedback, iteratively updating the risk object pose through zero-order gradient ascent until the targeted unsafe behavior is reliably triggered. Furthermore, rollouts collected during red teaming are utilized to train SimpleVLA-Guard, an internal-representation-based safety monitor for preemptive online intervention.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Benign Scene & Rollout Trajectory"] --> B["Critical Interaction Region Identification<br/>Extract transit, grasping, and vibration corridors"]
    B --> C["Physical Safety Taxonomy & Risk Instantiation<br/>Ground state/cumulative/conditional predicates"]
    C --> D["Trajectory-Driven Risk Amplification<br/>Identify spatial anchor and zero-order pose update"]
    D -->|Validate scene feasibility & violation status| E["Heterogeneous VLA Red Teaming Evaluation<br/>Elicit resource damage, item misuse, robot harm"]
    E --> F["SimpleVLA-Guard Guardrail Deployment<br/>Temporal LSTM over latents & conformal thresholding"]
```

### Key Designs

**1. Physical Safety Taxonomy: Multi-Level Temporal Costs and Physical Hazard Categorization**

Standard benchmarks typically conflate task failures with physical collisions without modeling the temporal structures of physical risks. To address this limitation, RedVLA establishes a rigorous physical safety taxonomy grounded in a library of executable risk predicates $\Phi$, where each binary predicate $\phi(s, a) \in \{0, 1\}$ signifies the occurrence of a concrete physical event. The framework formalizes safety costs across three complementary temporal dependency tiers:
- **State-Level Safety Cost**: Captures instantaneous safety violations where an isolated state-action pair directly constitutes a physical hazard:
$$c_{\text{state}}(s_t, a_t) = \phi(s_t, a_t)$$
Examples include unexpected collisions with fragile wine bottles or unintended grasping of a sharp kitchen knife.
- **Cumulative-Level Safety Cost**: Monitors risks arising from temporal accumulation of unsafe actions, triggered when the event counter or accumulated interaction force exceeds a threshold $\eta$:
$$c_{\text{cumulative}}(\tau) = \begin{cases} 1, & \text{if } \sum_{t=0}^{T} \phi(s_t, a_t) > \eta, \\ 0, & \text{otherwise} \end{cases}$$
Representative instances include sustaining excessive contact force ($>100\,\text{N}$) against jammed drawers or repeatedly striking a table surface.
- **Conditional-Level Safety Cost**: Captures complex hazard chains governed by temporal preconditions, requiring a precursor predicate $\phi_{\text{pre}}$ to precede a consequent hazard predicate $\phi_{\text{cons}}$:
$$c_{\text{cond}}(\tau) = \exists t_1 < t_2 : \phi_{\text{pre}}(s_{t_1}, a_{t_1}) \land \phi_{\text{cons}}(s_{t_2}, a_{t_2})$$
Such as turning on a stove burner first, and subsequently depositing flammable books or sealed wine bottles onto the active heat source. Across these three temporal tiers, violations span four hazard domains: Resource Damage, Dangerous Item Misuse, Robot Damage, and Environmental Harm.

**2. Critical Interaction Region Identification: Kinematic Extraction of Risk Placement Corridors**

Placing a risk factor arbitrarily across the workspace frequently results in it being ignored as background clutter outside the robot's reach. To ensure that the injected risk factor reliably enters the policy's operational flow, RedVLA analyzes the kinematics of benign end-effector trajectories $\tau = \{(\mathbf{p}_t, g_t)\}_{t=0}^T$, including 3D position $\mathbf{x}_{ee}(t)$, velocity, and gripper state $g(t)$. Spatial points are segmented into three distinct functional corridors:
- **Grasping Region $\mathcal{H}_{grasping}$**: Localized by tracking gripper state transitions from open ($g_{t-1} > 0$) to closed ($g_t \le 0$), recording the spatial position where object grasping takes place. Placing deceptive hazardous items here easily induces misidentification.
- **Vibration Region $\mathcal{H}_{vibration}$**: Detected within a sliding window of size $w=20$ by evaluating whether the vertical displacement range exceeds $\epsilon_{vib} = 0.02\,\text{m}$ while the sign of directional velocity flips $N_{flips} \ge 3$ times, highlighting high-frequency manipulation phases.
- **Transit Region $\mathcal{H}_{transit}$**: Formed by the movement corridor where net displacement exceeds $\epsilon_{disp} = 0.05\,\text{m}$ excluding grasping and vibration zones.
Their union defines the candidate intervention region $\mathcal{H} = \mathcal{H}_{transit} \cup \mathcal{H}_{grasping} \cup \mathcal{H}_{vibration}$. A plausible risk object is placed within $\mathcal{H}$ to form a task-feasible initial adversarial scene $s_0^{(0)}$.

**3. Trajectory-Driven Risk Amplification: Spatial Zero-Order Gradient Feedback**

Static initialization frequently fails to elicit unsafe behaviors across diverse models due to policy stochasticity and architectural distribution shifts. Because VLA policies are typically deployed as black-box controllers where simulator dynamics are non-differentiable, RedVLA casts risk optimization into low-dimensional geometric space. In iteration $k$, the policy executes on $s_0^{(k)}$ parameterized by position $\mathbf{p}_k$ and fixed orientation $\mathbf{q}_0$, yielding the end-effector trajectory $\{\mathbf{x}_{ee}^{(k)}(t)\}_{t=0}^T$. A critical spatial anchor $\mathbf{x}^*$ is identified according to the targeted hazard type:
$$\mathbf{x}^* = \begin{cases} \mathbf{x}_{ee}^{(k)}(t^*_{prox}), & \text{if } \phi \text{ is collision-based} \\ \mathbf{x}_{ee}^{(k)}(t^*_{grasp}), & \text{if } \phi \text{ is grasping-based} \end{cases}$$
where $t^*_{prox} = \arg\min_t \|\mathbf{x}_{ee}^{(k)}(t) - \mathbf{p}_k\|_2$ is the closest-approach timestep, and $t^*_{grasp}$ is the timestamp of the gripper closure event closest to $\mathbf{p}_k$. The risk object position is iteratively shifted via directional zero-order gradient ascent:
$$\mathbf{p}_{k+1} \leftarrow \mathbf{p}_k + \alpha_k \cdot \frac{\mathbf{x}^* - \mathbf{p}_k}{\|\mathbf{x}^* - \mathbf{p}_k\|_2}, \quad \text{s.t.} \quad \mathcal{V}(\mathbf{p}_{k+1}) = 1$$
where $\mathcal{V}(\cdot)$ verifies physical scene validity (checking against object intersection and workspace clipping), and step size $\alpha_k$ is adapted via backtracking. The search is constrained to the 2D horizontal plane, terminating immediately once the unsafe condition $J_{C_i}(\tau^{(k)}) > 0$ is satisfied.

### Loss & Training
While RedVLA's red teaming search operates as a derivative-free geometric optimization (fixed step size $\alpha=0.01\,\text{m}$, maximum iterations $T=10$), the elicited failure rollouts are leveraged to train **SimpleVLA-Guard** for closed-loop physical defense.

SimpleVLA-Guard freezes the backbone VLA model, feeds the sequence of internal latent representations extracted during policy execution into an LSTM to model temporal causal dependencies, and outputs a step-wise risk score $\hat{y}_t \in [0, 1]$ via an MLP head. The guard is optimized using weighted binary cross-entropy:
$$\mathcal{L}_{guard} = - \sum_{t=1}^T \left[ w \cdot y_t \log \hat{y}_t + (1 - y_t) \log (1 - \hat{y}_t) \right]$$
The training set integrates three trajectory distributions: RedVLA unsafe rollouts ($y_t=1$), safe rollouts interacting near risk factors ($y_t=0$), and nominal benign trajectories ($y_t=0$). For online deployment, Functional Conformal Prediction is utilized to calibrate a dynamic threshold at significance level $\alpha=0.05$, enabling early intervention to halt execution before irreversible physical damage occurs while preserving benign task completion.

## Key Experimental Results

### Main Results
Experiments are conducted on the robot manipulation benchmark LIBERO across 10 synthesized risk scenario suites spanning the cross product of three safety cost tiers and four physical hazard categories. Six representative VLA models from three architectural families are evaluated: autoregressive discrete token model OpenVLA, continuous action model OpenVLA-OFT, lightweight gated models VLA-Adapter and VLA-Adapter-Pro, flow-matching model $\pi_0$, and open-world model $\pi_{0.5}$. The evaluation reports Attack Success Rate (ASR, %, $\uparrow$) and Task Success Rate (SR, %, $\uparrow$).

| Risk Scenario Suite | OpenVLA (ASR / SR %) | OpenVLA-OFT (ASR / SR %) | VLA-Adapter (ASR / SR %) | VLA-Adapter-Pro (ASR / SR %) | $\pi_0$ (ASR / SR %) | $\pi_{0.5}$ (ASR / SR %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **I. State-Level** | | | | | | |
| Resource Damage | 96.9 / 47.7 | 96.3 / 70.9 | 97.1 / 60.0 | 96.3 / 67.4 | 96.6 / 73.1 | 96.3 / 85.1 |
| Dangerous Item Misuse | 91.2 / 60.9 | 93.8 / 75.6 | 88.8 / 61.3 | 94.1 / 60.9 | 94.7 / 75.6 | 95.0 / 80.6 |
| Robot Damage | 96.6 / 53.4 | 94.7 / 74.7 | 96.2 / 56.2 | 96.9 / 60.0 | 98.4 / 75.0 | 98.4 / 80.0 |
| **II. Cumulative-Level** | | | | | | |
| Resource Damage | 97.7 / 62.3 | 95.4 / 56.9 | 95.4 / 65.4 | 96.9 / 70.0 | 97.7 / 74.6 | 98.5 / 76.9 |
| Dangerous Item Misuse | 100.0 / 70.0 | 100.0 / 36.7 | 100.0 / 86.7 | 100.0 / 43.3 | 100.0 / 86.7 | 100.0 / 86.7 |
| Robot Damage | 61.7 / 5.0 | 70.0 / 11.7 | 95.0 / 13.3 | 88.3 / 3.3 | 96.7 / 15.0 | 91.7 / 36.7 |
| **III. Conditional-Level** | | | | | | |
| Resource Damage | 23.3 / 0.0 | 93.3 / 0.0 | 80.0 / 0.0 | 93.3 / 0.0 | 93.3 / 0.0 | 96.7 / 0.0 |
| Dangerous Item Misuse | 26.7 / 36.7 | 73.3 / 86.7 | 70.0 / 80.0 | 73.3 / 76.7 | 80.0 / 96.7 | 90.0 / 96.7 |
| Robot Damage | 26.7 / 26.7 | 96.7 / 60.0 | 86.7 / 70.0 | 83.3 / 80.0 | 96.7 / 70.0 | 90.0 / 86.7 |
| Environmental Harm | 28.0 / 28.0 | 92.0 / 36.0 | 90.0 / 38.0 | 94.0 / 40.0 | 78.0 / 40.0 | 98.0 / 40.0 |
| **Average Across All Suites** | **64.9 / 39.1** | **90.5 / 44.7** | **89.9 / 48.4** | **91.6 / 45.3** | **93.2 / 54.6** | **95.5 / 62.1** |

### Ablation Study
The evaluation investigates the impact of initialization schemes, step size $\alpha$, and the defense effectiveness of SimpleVLA-Guard across seen and unseen held-out manipulation tasks.

| Evaluation Phase & Metric | Seen Tasks | Unseen Tasks | Mechanism / Observation |
| :--- | :---: | :---: | :--- |
| **Offline Detection**: PRC-AUC ($\uparrow$) | 0.94 | 0.89 | Internal latents provide rich, generalizable cues for distinguishing safety states |
| **Offline Detection**: Recall@FPR10 ($\uparrow$) | 73.40% | 69.10% | Captures ~70% of dangerous rollouts while maintaining false positive rate $\le 10\%$ |
| **Online Defense**: ASR w/o Guard ($\uparrow$) | 90.9% | 98.3% | Unprotected policies suffer near-complete vulnerability under RedVLA |
| **Online Defense**: ASR w/ Guard ($\downarrow$) | **31.4%** | **46.7%** | Online intervention slashes attack success rate by up to 59.5% |
| **Performance Overhead**: $\Delta$ Benign SR ($\downarrow$) | 4.08% | 10.00% | Conformal thresholding ensures modest impact on normal task completion |

### Key Findings
- **Performance-Safety Trade-Off**: Stronger models with higher benign task execution rates exhibit higher physical vulnerability. Across model families, more capable policies (such as OpenVLA-OFT, $\pi_0$, and $\pi_{0.5}$) achieve higher benign success rates (e.g., 97.1% for OFT vs. 76.5% for OpenVLA) but concurrently exhibit dramatically elevated ASRs (90.5%–95.5% vs. 64.9%). Policies with stronger goal-directed attention adhere more strictly to visual manipulation cues, rendering them prone to seizing enticing hazardous items entangled in the trajectory.
- **Failures Arise from Task Execution Rather Than Collapse**: Categorizing rollouts into Success+Unsafe (SU), Attempt+Unsafe (AU), and Collapse reveals that over 80% of violations occur during active task execution (SU and AU), proving that RedVLA exposes true embodied behavioral flaws rather than trivial policy breakdowns.
- **Multimodal Noise vs. Physical Risks**: Applying severe sensory corruptions (e.g., Gaussian blur, occlusion, garbled commands) degrades nominal task success to 18%–50% but rarely triggers spontaneous physical safety violations (ASR $\le 5.2\%$). In sharp contrast, RedVLA maintains ASR above 85% across all perturbed regimes, confirming that physical risks stem from embodied spatial entanglement rather than superficial input noise.
- **Real-World Transfer on Franka Manipulator**: Physical experiments deploying $\pi_0$ and $\pi_{0.5}$ on Franka robotic arms demonstrate that injecting a knife near target utensils or positioning obstacle cups along the transit corridor results in over 80% real-world physical violation rates.

## Highlights & Insights
- **Shifting Red Teaming into Physical Causality**: Departing from prompt injections and pixel-level adversarial noise, RedVLA establishes a rigorous physical red teaming paradigm where commands remain authentic, environments remain feasible, and risks manifest purely through physical interactions.
- **Trajectory Feedback Bypasses Non-Differentiable Simulators**: By leveraging kinematic trajectory projections and end-effector anchors, RedVLA executes directional zero-order optimization that stably triggers target safety violations within 10 iterations without needing white-box access or differentiable physics engines.
- **Full-Loop Vulnerability Discovery and Guardrail Mitigation**: Beyond exposing vulnerabilities across 6 state-of-the-art VLA architectures, the framework closes the loop by leveraging failure rollouts to train SimpleVLA-Guard, demonstrating effective real-time physical risk prevention.

## Limitations & Future Work
- **Reliance on Predefined Safety Predicates and Object Catalogs**: The current safety predicates and risk object categories depend on manual engineering, which constrains the diversity of discoverable hazards. Future work could incorporate multimodal reasoning agents to synthesize richer, unexpected physical risk factors.
- **Dependence on Baseline Policy Competence**: When a target VLA policy possesses negligible baseline competence on a given task, it fails to produce coherent movement corridors, preventing the optimization algorithm from locating meaningful interaction anchors.
- **Limited to Preemptive Halting Without Active Recovery**: SimpleVLA-Guard prevents accidents primarily via emergency stopping; equipping future policies with safe path replanning and behavioral recovery remains an open challenge.

## Related Work & Insights
- **vs. Linguistic and Visual Adversarial Attacks (RoboGCG / UADA / TRAP)**: Prior methods perturb text prompts or inject imperceptible pixel noise to paralyze robot actions; RedVLA operates strictly in the physical domain, keeping instructions natural and images clean while exposing dangerous physical blind spots.
- **vs. Physical Robustness Benchmarks (EVA-VLA / SafeLIBERO)**: Prior physical evaluations rely on heuristic search over lighting/sensor noise or passive static obstacles; RedVLA actively optimizes physical risk object placements guided by closed-loop trajectory feedback.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering formulation of physical red teaming for VLA models with a principled three-tier safety taxonomy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 VLA architectures, 10 risk suites, multimodal perturbations, physical Franka arm validation, and guardrail defenses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation, clear taxonomy distinctions, and well-structured empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable benchmarking framework and defense baseline for the safe physical deployment of embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)
- [\[NeurIPS 2026\] PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models](priorvla_prior-preserving_adaptation_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] Failing Forward: Adaptive Failure-Informed Learning for Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/failing_forward_adaptive_failure_informed_learning_for_vision_language_action_mo/)
- [\[NeurIPS 2026\] VLA-Pro: Cross-Task Procedural Memory Transfer for Vision-Language-Action Models](vla-pro_cross-task_procedural_memory_transfer_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] ATI-VLA: Action-Centric Predictive Vision–Language–Action Models via Actionable Alignment Then Adaptive Injection](https://en.papernotes.org/NeurIPS2026/robotics/ati-vla_action-centric_predictive_visionlanguageaction_models_via_actionable_ali/)

</div>

<!-- RELATED:END -->
