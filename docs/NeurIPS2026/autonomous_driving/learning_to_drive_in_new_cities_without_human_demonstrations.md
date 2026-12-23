---
title: >-
  [Paper Note] Learning to Drive in New Cities Without Human Demonstrations
description: >-
  [NeurIPS 2026][Others][Autonomous Driving] Adapting autonomous driving policies to unseen target cities without human demonstrations via map-based self-play MARL regularized by source-city behavioral priors.
tags:
  - NeurIPS 2026
  - Others
  - Autonomous Driving
  - Multi-Agent RL
  - Self-Play
date: 2026-10-30
content_hash: fd3c6124c9124ad0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/learning_to_drive_in_new_cities_without_human_demonstrations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/learning_to_drive_in_new_cities_without_human_demonstrations/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Drive in New Cities Without Human Demonstrations

**Conference**: NeurIPS 2026  
**arXiv**: [2602.15891](https://arxiv.org/abs/2602.15891)  
**OpenReview**: [https://openreview.net/forum?id=VoQnv8zzSL](https://openreview.net/forum?id=VoQnv8zzSL)  
**Code**: [https://zerlinwang.github.io/NOMAD/](https://zerlinwang.github.io/NOMAD/)  
**Area**: Autonomous Driving  
**Keywords**: Autonomous Driving, Cross-City Transfer, Multi-Agent Reinforcement Learning, Self-Play, Behavioral Priors  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/learning_to_drive_in_new_cities_without_human_demonstrations/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/learning_to_drive_in_new_cities_without_human_demonstrations/)  

## TL;DR
NOMAD adapts driving policies to unseen target cities without collecting target-city human demonstrations by combining map-conditioned scenario generation with KL-regularized multi-agent self-play, expanding the success-realism Pareto frontier beyond zero-shot and imitation baselines.

## Background & Motivation
Autonomous vehicles have demonstrated super-human reliability in constrained operational design domains, yet expanding their operational envelope across cities remains a slow and resource-intensive endeavor. Different geographic areas, particularly across continents, diverge substantially in road geometry, lane-level topology, intersection designs, and traffic conventions such as right-hand versus left-hand driving. When conventional imitation learning or end-to-end trajectory planners trained in a source city are transferred zero-shot to a new city, these distribution shifts cause severe performance degradation, manifesting as erratic lane deviations, off-road departures, and catastrophic collisions.

Current industrial deployment pipelines mitigate this gap by deploying dedicated vehicle fleets to collect extensive human driving demonstrations in each target city, followed by supervised fine-tuning. This process is prohibitively expensive, creates long operational lead times, and exposes preliminary fleet runs to severe safety hazards. In contrast, while human trajectory collection is data-intensive, target-city lane-level vector maps and coarse traffic meta-information—such as posted speed limits and macroscopic vehicle densities—are ubiquitous and inexpensive to acquire. This disparity raises a fundamental architectural question: to what degree is cross-city driving behavior dictated primarily by spatial map topology, and can we adapt policies using only target-city maps without requiring any target-city human demonstrations?

This paper addresses the cross-city transfer problem through multi-agent self-play reinforcement learning grounded in the target city's spatial map. **Core idea: construct a lightweight closed-loop simulation environment directly from the target city's lane-level map and coarse traffic priors, and adapt a source-city behavior cloning policy through homogeneous multi-agent self-play under a minimal task reward anchored by forward KL regularization, discovering feasible driving interactions that Pareto-dominate zero-shot transfer.**

## Method

### Overall Architecture
The NOMAD pipeline consists of three core stages: map-based scenario generation, homogeneous multi-agent self-play adaptation, and Pareto-frontier policy deployment. First, given the target city's lane centerlines and coarse meta-information (speed bounds and Gamma-distributed vehicle densities), a heuristic generator samples collision-free initial states and topological forward goals to instantiate closed-loop traffic scenes in the GPUDrive simulation engine. Second, an autonomous driving policy initialized with source-city behavior cloning (BC) weights is adapted in the target simulator via parameter-shared Independent PPO (IPPO) under a minimal reward function. Crucially, a forward KL divergence regularizer anchors the policy updates to the source-city behavioral prior, preventing policy drift and reward hacking. Third, checkpoints along the training trajectory span a continuous convex Pareto frontier over task success rate and WOSAC trajectory realism, enabling practitioners to select an optimal deployment policy according to application-specific preferences.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Source BC Policy π⁰<br/>Target Lane Map + Coarse Meta-Info"] --> B["Stage 1: Map-Conditioned Scenario Generation<br/>Lane Graph Extraction + Rejection Sampling"]
    B --> C["Stage 2: Parameter-Shared Self-Play Simulation<br/>GPUDrive Closed-Loop Multi-Agent Parallelism"]
    C --> D["Stage 3: KL-Regularized Policy Optimization<br/>Minimal IPPO Reward + Forward KL Anchor"]
    D --> E["Output: Success-Realism Pareto Frontier<br/>Select Deployment Policy π_deploy as Preferred"]
```

### Key Designs

**1. Map-Conditioned Scenario Generation from Coarse Meta-Information: Solving Cold-Start Simulation Without Target Trajectories**
To build a functional closed-loop target-city simulator without logged target trajectories, NOMAD introduces a lightweight scenario generator $\Xi_{\varphi}(\xi|m, \mathcal{I}_C)$. The algorithm first parses the target map segment $m$ into lane centerlines $\mathcal{L}$ and constructs a directed connectivity graph $G$. It then draws a vehicle density $\rho$ from a city-level Gamma distribution $\rho \sim \text{Gamma}(\alpha, \theta) + \rho_0$ to determine the dynamic vehicle count $N_{\text{dyn}} = \max(1, \lfloor \rho \cdot \sum_{\ell \in \mathcal{L}} \text{len}(\ell) / 1000 \rceil)$ along with optional static parked vehicles $N_{\text{static}}$. Dynamic vehicles are placed on lane centerlines via rejection sampling enforced by speed-dependent safe headway constraints $d_{\text{safe}} = \max(v \cdot \Delta t_{\text{gap}}, d_{\min})$, with initial velocities drawn from a log-normal distribution scaled by segment speed limits. Goal positions are generated by traversing successor lane segments in graph $G$ up to a speed-proportional target distance $d_{\text{goal}} \sim \mathcal{N}(\kappa_\mu v^i, \kappa_\sigma v^i)$. This produces structurally valid initial traffic configurations without borrowing logged state sequences.

**2. Homogeneous Multi-Agent Self-Play Under a Minimal Task Reward: Eliminating Reward Engineering and Overfitting**
Reward engineering in autonomous driving is notoriously brittle, frequently overfitting to specific simulators and causing reward hacking during cross-city transfer. To demonstrate that adaptability arises from self-play dynamics rather than reward tuning, NOMAD adopts an intentionally minimal reward formulation:
$$r^i(s_t, a_t, s_{t+1}) = w_g \mathbbm{1}_{\mathcal{G}^i}(s_{t+1}) + w_c \mathbbm{1}_{\mathcal{C}^i}(s_{t+1}) + w_o \mathbbm{1}_{\mathcal{O}^i}(s_{t+1})$$
where the goal-reaching reward is $w_g = 1.0$, collision penalty is $w_c = -0.75$, and off-road penalty is $w_o = -0.75$, without any hand-crafted terms for acceleration smoothness, jerk, or lane-centering. All controlled vehicles share identical policy parameters $\pi_\theta(a_t^i|o_t^i)$ optimized via Independent PPO (IPPO), treating other vehicles as non-stationary elements of the environment. Parameter sharing multiplies sample efficiency by the number of concurrent vehicles, enabling agents to collaboratively discover non-trivial interaction conventions—such as merging, gap acceptance, and intersection yielding—solely through competitive-cooperative closed-loop pressure.

**3. Forward KL Regularization Against Source Behavioral Priors: Preserving Human-like Kinematics and Realism**
Optimizing reinforcement learning purely under minimal task rewards without human supervision leads to degenerate non-human driving patterns, such as abrupt stopping or erratic jitter. NOMAD leverages the source-city behavior cloning model $\pi^0$ as an informative behavioral prior, regularizing the policy optimization with a forward Kullback-Leibler divergence objective:
$$\max_\theta J(\theta) = J_{\text{PPO}}(\theta) - \lambda_{\text{KL}} \cdot \mathbb{E}_{\pi_\theta} \left[ \frac{1}{H} \sum_{t=0}^{H-1} D_{\text{KL}}(\pi^0(\cdot|o_t) \,\|\, \pi_\theta(\cdot|o_t)) \right]$$
The forward KL divergence penalizes the learned policy whenever it discards probability mass from actions that the human prior deems probable. This creates an implicit kinematic manifold that preserves natural acceleration and steering distributions learned from human demonstrations in the source domain. The policy only deviates from the source prior when target-city road boundaries, opposing traffic directions, or active collisions exert sufficient policy gradient force. This selective adaptation maintains high trajectory realism while acquiring target-specific spatial compliance.

**4. Multi-Discrete Relative Delta-Pose Action Space: Bridging Multi-Modal Imitation and RL Exploration**
Continuous action spaces often suffer from optimization artifacts when continuous policy outputs are squashed or clipped against hard road boundaries. NOMAD parameterizes actions as ego-relative pose increments $a_t^i = (\delta_x^i, \delta_y^i, \delta_h^i)$. Each dimension is uniformly partitioned into 256 discrete bins, producing a discrete action space of $256^3$ combinations applied deterministically through kinematic updates. This representation provides two distinct benefits: during source-city supervised pretraining, cross-entropy loss over discrete bins accurately captures multi-modal human intent without regression averaging; during reinforcement learning, discrete action distributions provide stable policy gradient estimates and exploratory diversity while avoiding actuation mismatch.

### Loss & Training
Pretraining optimizes the source-city BC policy via cross-entropy loss. In the target-city self-play phase, IPPO uses a clipping threshold $\epsilon = 0.2$, GAE parameters $\lambda = 0.95$ and $\gamma = 0.99$, a value loss coefficient of $0.3$, entropy loss weight $1 \times 10^{-4}$, and KL coefficient $\lambda_{\text{KL}} = 0.08$. The self-play adaptation is trained in GPUDrive across 1,000 parallel simulation worlds with a batch size of 8,192 and replay buffer of 131,072 steps, executing over a budget of 1 billion environment interaction steps (~72 NVIDIA A100 GPU hours) to achieve convergence on both task success and realism.

## Key Experimental Results

### Main Results
The primary benchmark utilizes nuPlan, focusing on cross-continental transfer from Boston (right-hand traffic) to Singapore (left-hand traffic), alongside reverse and same-side transfers. Realism is measured via the Waymo Open Sim Agents Challenge (WOSAC) realism meta score (aggregating kinematics, interactive safety, and map compliance against logged target human trajectories), while task efficacy is assessed by closed-loop success rate:

| Policy / Evaluation Setup | WOSAC Realism | Success Rate | Note |
|---|---|---|---|
| Discretized Expert Replay ($\pi_d^{\text{expert}}$) | 0.8056 | 88.26% | Approximate upper bound under discretized POSG |
| Random Policy | 0.4074 | 4.30% | Lower bound baseline |
| Constant Velocity Baseline | 0.6147 | 19.45% | Non-reactive heuristic |
| Zero-Shot Transfer ($\pi^0$, Boston $\to$ Singapore) | 0.6795 | 42.25% | Degrades due to left-hand traffic and road shift |
| BC Target (Singapore, 3,200 scenarios) | 0.7011 | 55.49% | Limited demonstrations lead to compounding errors |
| **NOMAD Pareto Frontier (Ours, No Target Demos)** | **0.7570 $\sim$ 0.7697** | **87.28% $\sim$ 94.27%** | **Pareto-dominates zero-shot and imitation baselines** |

### Ablation Study
To verify the necessity of the target-city map and behavioral priors, failure modes in closed-loop evaluation (off-road, collision, both, timeout) were systematically categorized across policy configurations:

| Configuration / Policy | Failure Rate | Off-road Only | Collision Only | Both (Off+Coll) | Timeout Only | Mechanism Insight |
|---|---|---|---|---|---|---|
| Zero-shot $\pi^0$ (Boston $\to$ Singapore) | 57.7% | 33.3% | 1.2% | 2.7% | 20.5% | Severe lane drift from driving-side bias |
| Source Self-Play (BC + RL in Boston) | ~44.5% | ~22.0% | ~1.1% | ~2.1% | ~19.3% | Lacks target map; cannot learn target rules |
| RL from Scratch (No Prior, Target) | ~1.0% | ~0.2% | ~0.4% | ~0.1% | ~0.3% | Reaches 99% success but realism drops to 0.65 |
| **NOMAD (Full Model, Boston $\to$ Singapore)** | **7.7% $\pm$ 1.8%** | **0.6% $\pm$ 0.2%** | **0.4% $\pm$ 0.2%** | **0.3% $\pm$ 0.3%** | **6.5% $\pm$ 1.7%** | **Off-road failures drop by 98% with high realism** |
| Zero-shot $\pi^0$ (Singapore $\to$ Boston) | 63.3% | 18.8% | 3.1% | 8.1% | 33.3% | Reverse left-to-right cross-city baseline |
| **NOMAD (Full Model, Singapore $\to$ Boston)** | **13.6% $\pm$ 5.6%** | **1.3% $\pm$ 0.3%** | **1.5% $\pm$ 0.5%** | **1.1% $\pm$ 0.3%** | **9.7% $\pm$ 4.3%** | **Substantial reduction across all failure modes** |

### Key Findings
- **Map Compliance is the Primary Driver of Success Gains**: Failure breakdown reveals that 36.0% of zero-shot failures in Singapore involve off-road events, whereas NOMAD suppresses off-road failures to below 0.9%. This empirically confirms that cross-city degradation is predominantly rooted in spatial lane and geometric mismatch, which map-based self-play resolves rapidly.
- **Geometric Map Mirroring Cannot Replace Interaction Learning**: Applying a geometric mirror transformation to the Singapore map to artificially align the driving side only marginally improves the zero-shot success rate from 42.25% to 43.96%. Cross-city shift involves lane widths, junction turning radii, and multi-agent headway patterns that cannot be corrected through coordinate mirroring.
- **Behavioral Priors Prevent Kinetic Degradation and Convention Fragility**: Training self-play from scratch achieves ~99% success but causes the WOSAC realism score to stagnate around 0.65 with extreme kinematic jerkiness. NOMAD's KL regularization anchors motion realism above 0.76 while maintaining consistency across independently trained random seeds during Cross-Play evaluation, confirming absence of brittle seed-specific conventions.

## Highlights & Insights
- **Challenging the Necessity of Target-City Demonstrations**: Demonstrates that high-fidelity geographic transfer in autonomous driving does not require in-situ human trajectory logs; lane-level vector maps and coarse traffic density priors are sufficient.
- **Minimalist Reward Without Reward Hacking**: Bypasses hand-tuned kinematic reward weights by shifting behavioral regularization entirely to the forward KL divergence against the human prior, ensuring both optimization stability and naturalistic trajectories.
- **Mild Pareto Trade-off Frontier**: NOMAD produces a flat Pareto frontier where scaling task success from 87% to 94% incurs a negligible drop of only 0.012 in realism, allowing practitioners to safely deploy highest-success checkpoints without manual realism filtering.

## Limitations & Future Work
- **Vulnerability to Unmapped Areas and Curbside Parking**: The scenario generator relies on annotated vector lane graphs; in the absence of curbside parking annotations or in unmapped parking lots, the policy exhibits overly conservative timeouts or erratic navigation.
- **Informal Social Conventions and Cultural Nuances**: While self-play resolves physical yielding and geometric constraints, uncodified social signals (e.g., headlight flashing, courtesy honking, localized informal right-of-way) are not captured by map topology.
- **Kinematic Delta-Pose Abstraction**: Control abstraction bypasses low-level tire-friction and chassis dynamics; future work must evaluate NOMAD on high-fidelity physics engines and hardware-in-the-loop (HIL) vehicle platforms.

## Related Work & Insights
- **vs AdaptiveDriver (Vasudevan et al., ICRA 2025)**: AdaptiveDriver uses an IDM-based reactive world model that requires logged trajectories for calibration; NOMAD uses zero target trajectories and captures complex multi-vehicle negotiations through self-play.
- **vs LLaDA (Li et al., CVPR 2024)**: LLaDA relies on LLMs interpreting textual traffic codes, struggling with continuous spatial geometry and narrow lane dynamics; NOMAD couples directly with vector map topology.
- **vs Data-Regularized Self-Play (Cornelisse et al., 2024–2025)**: Prior regularized self-play focused on training realistic background traffic within a single domain; NOMAD pioneers regularized self-play for zero-demonstration cross-city policy adaptation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates cross-city autonomous driving adaptation as map-based self-play without target demonstrations, pairing it with KL prior anchoring.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across bi-directional cross-continent transfer, same-side transfer, log-replay, cross-play matrices, failure breakdowns, and mirroring ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, precise problem formulation, and complete transparency regarding parameters and simulation constraints.
- Value: ⭐⭐⭐⭐⭐ Substantially reduces fleet deployment costs and timelines for autonomous driving expansion, offering significant insights for general embodied AI domain adaptation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] SimScale: Learning to Drive via Real-World Simulation at Scale](../../CVPR2026/autonomous_driving/simscale_learning_to_drive_via_real-world_simulation_at_scale.md)
- [\[ICCV 2025\] MonoSOWA: Scalable Monocular 3D Object Detector Without Human Annotations](../../ICCV2025/autonomous_driving/monosowa_scalable_monocular_3d_object_detector_without_human_annotations.md)
- [\[ICCV 2025\] PseudoMapTrainer: Learning Online Mapping without HD Maps](https://en.papernotes.org/ICCV2025/autonomous_driving/pseudomaptrainer_learning_online_mapping_without_hd_maps/)
- [\[NeurIPS 2025\] Predictive Preference Learning from Human Interventions](../../NeurIPS2025/autonomous_driving/predictive_preference_learning_from_human_interventions.md)
- [\[CVPR 2026\] Towards Balanced Multi-Modal Learning in 3D Human Pose Estimation](../../CVPR2026/autonomous_driving/towards_balanced_multi-modal_learning_in_3d_human_pose_estimation.md)

</div>

<!-- RELATED:END -->
