---
title: >-
  [Paper Note] DiscoDemo: Discovering Efficient and Diverse Robot Demonstrations for Imitation Learning
description: >-
  [ICLR 2027][Robotics & Embodied AI][Imitation Learning] Trains a privileged latent-conditioned RL generator with a parallel reverse curriculum, success-gated METRA diversity, and safety shaping/filtering to expand static datasets for downstream visuomotor policies, lifting average real-robot success from 39% to 78%.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Imitation Learning
  - RL Data Generation
  - Skill Discovery
date: 2026-12-19
content_hash: b73f0eca992caf56
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/discodemo_discovering_efficient_and_diverse_robot_demonstrations_for_imitation_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/discodemo_discovering_efficient_and_diverse_robot_demonstrations_for_imitation_l/) for clean math rendering, diagrams, and cross-venue search.

# DiscoDemo: Discovering Efficient and Diverse Robot Demonstrations for Imitation Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.32093](https://arxiv.org/abs/2610.32093)  
**OpenReview**: [https://openreview.net/forum?id=LclbQDEggR](https://openreview.net/forum?id=LclbQDEggR)  
**Paper**: [Project Page](https://davian-robotics.github.io/DiscoDemo/)  
**Code**: [https://github.com/DAVIAN-Robotics/DiscoDemo](https://github.com/DAVIAN-Robotics/DiscoDemo)  
**Area**: Robotics & Embodied AI  
**Keywords**: Imitation Learning, RL Data Generation, Skill Discovery, Reverse Curriculum, Visuomotor Policy  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/discodemo_discovering_efficient_and_diverse_robot_demonstrations_for_imitation_l/](https://en.papernotes.org/ICLR2027/robotics/discodemo_discovering_efficient_and_diverse_robot_demonstrations_for_imitation_l/)  

## TL;DR
DiscoDemo repurposes privileged-state reinforcement learning as a demonstration generator for visuomotor imitation learning, combining a massively parallel reverse curriculum, a success-gated diversity objective, and safety shaping/filtering to discover multiple efficient, physically plausible solutions; when fine-tuning a DROID-pretrained $\pi_{0.5}$ VLA across four manipulation tasks, it raises average success from 40% to 62% in simulation and from 39% to 78% zero-shot on a real robot.

## Background & Motivation
Modern robotic visuomotor policies rely heavily on behavior cloning (BC) over demonstration trajectories, yet physical teleoperation scales poorly and leaves robot datasets orders of magnitude smaller than vision or language corpora. Simulation enables cheap, parallel trajectory generation, but scaling synthetic data exposes two fundamental questions: how to reliably generate successful rollouts, and what distribution of successful behaviors they should cover. Scripted motion planners (such as CaP-X-style pipelines) depend on task-specific geometric structure, while demonstration retargeting and perturbation methods (such as MimicGen and PGDG) remain anchored to the source human demonstrations—struggling to preserve contact-rich interactions under geometric transforms and often inheriting circuitous, suboptimal human motions.

Reinforcement learning (RL) offers a complementary path by learning short, closed-loop trajectories directly from task feedback, and demonstration-driven curricula (RFCL, DemoStart) or pretrained behavior priors (PLD, ExpertGen) make sparse-reward RL tractable. However, an RL policy that reliably solves a task does not automatically produce a good training distribution for downstream BC. Under sparse task rewards alone, once RL finds one dependable solution mode, it has little incentive to explore alternatives, collapsing repeated rollouts onto a narrow state-action manifold that leaves downstream BC brittle whenever execution errors drift off that nominal path. Conversely, adding unconstrained unsupervised skill discovery (such as METRA) lets the diversity bonus overwhelm sparse task rewards and produce diverse failures, while simulator RL also tends to exploit physically undesirable contacts or forceful jamming during insertion.

This paper reframes RL not as a deployable controller, but as a high-throughput generator trained to combine task competence, multi-modal solution coverage, and physical plausibility for a static downstream imitation dataset. **Core idea: bootstrap sparse-reward task competence with a massively parallel reverse curriculum, then pair it with a trajectory-success-gated METRA latent-skill diversity reward and physical safety shaping/filtering so a lightweight privileged-state RL generator discovers multiple efficient, safe solution modes that broaden state coverage for downstream visuomotor policies.**

## Method

### Overall Architecture
DiscoDemo decouples data generation from visuomotor learning into three stages: it first trains a latent-conditioned privileged RL generator in simulation using a small set of human demonstrations, then freezes the generator to sample diverse latent skills and export safety-filtered successful rollouts, and finally trains a downstream visuomotor policy $\pi_{\mathrm{IL}}$ (e.g., $\pi_{0.5}$) purely via static behavior cloning on rendered images, proprioception, and action targets without any privileged state or further environment interaction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Few Human Demos (20) +<br/>Privileged Simulator (2,048 Envs)"] --> B["Parallel Reverse Curriculum<br/>Per-demo frontiers with pooled advancement"]
    B --> C["Success-Gated Solution Discovery<br/>Latent skill z + METRA displacement reward"]
    C --> D["Safety Shaping & Export Filtering<br/>Contact/jamming penalties + hard export filter"]
    D --> E["Frozen Skill-Conditioned Rollouts<br/>Render multi-view images & export static dataset"]
    E --> F["Downstream Visuomotor BC<br/>Privileged-free fine-tuning of π0.5"]
```

### Key Designs

**1. Parallel Reverse Curriculum: overcoming sparse rewards with an order-of-magnitude wall-clock speedup**

Under sparse rewards, exploring from the original initial-state distribution $\rho_0$ rarely encounters a success signal. Following RFCL, DiscoDemo replays 20 human teleoperated demonstrations in simulation and uses their states as curriculum reset candidates (treating them as offline replay experience and reset states rather than target actions to imitate), progressively shifting reset states backward from near the end of each trajectory. Original RFCL pins one environment per demonstration and advances only after three consecutive successes, which stalls when scaled to thousands of parallel environments because hundreds of pinned environments must satisfy the criterion simultaneously.

DiscoDemo instead allocates roughly 102 of its 2,048 parallel environments to each demonstration and maintains an independent curriculum frontier $c_i$. During the reverse phase, resets sample a demonstration and start step jointly with a geometric offset $\Pr(i,t)\propto (1-q)^{t-c_i}$ ($q=0.5$) concentrated near $c_i$. Whenever the pooled success rate $\hat{p}_i$ over the 10 most recent episodes started exactly at $c_i$ reaches $p=0.9$, the frontier shifts back by $\Delta c=16$ steps; once half of the demonstrations pass at $c_i=0$, all environments switch to $\rho_0$. Trained with FlashSAC using 50% demonstration transitions in every batch, this pooled criterion cuts reverse-phase wall-clock time on a single GPU from 8.2 hours to 29 minutes (about $17\times$ faster). During generator training, the success condition must also hold for 20 consecutive steps (1 s) before rewarding and terminating, encouraging settled terminal states rather than transient goal crossings.

**2. Success-Gated Solution Discovery: rewarding behavioral diversity exclusively among task successes**

A curriculum-trained RL generator without diversity (P-RFCL) quickly collapses onto a single direct trajectory, leaving downstream BC unsupported under small execution perturbations. DiscoDemo conditions the generator on a 3D latent skill $z\sim\mathcal{N}(0,I)$ (clipped to $[-1,1]$) sampled once per episode and held fixed throughout the rollout, while jointly learning a 3D state representation $\phi_\psi(s)$ from normalized privileged states. Following METRA, it rewards representation-space displacements aligned with the sampled skill:

$$r_{\mathrm{div}}(s_t, s_{t+1}, z) = \langle \phi_\psi(s_{t+1}) - \phi_\psi(s_t), z \rangle$$

where $\phi_\psi$ is regularized via a dual variable $\lambda$ to satisfy $\frac{1}{d}\|\phi_\psi(s')-\phi_\psi(s)\|^2 \le 1$ ($d=3$). Because unconstrained diversity rewards dominate sparse task signals and drive the policy into distinct failure modes, DiscoDemo gates $r_{\mathrm{div}}$ by a binary trajectory-level success indicator $y(\tau)\in\{0,1\}$ inspired by SMERL. Since $y(\tau)$ is only known at episode termination, each episode is tagged with a unique identifier whose final outcome is written to a lookup table upon completion; at off-policy update time, transitions retroactively query their gate (unfinished episodes and human demonstration transitions receive zero diversity reward), and the $n$-step ($n=8$) critic computes the telescoping $n$-step displacement inner product directly. Without this gate, the generator fails to learn the task.

**3. Safety Shaping & Export Filtering: curbing physically undesirable interactions without sacrificing yield**

Even successful simulated rollouts frequently exhibit unintended scene collisions or excessive insertion forces that harm real-robot deployment. DiscoDemo applies the same physical safety signals during both training and dataset export. During RL training, a soft penalty $r_{\mathrm{safe}}(s_t,a_t)=\lambda_{\mathrm{c}} C_{\mathrm{contact}}(s_t)+\lambda_{\mathrm{j}} C_{\mathrm{jam}}(s_t)$ discourages unsafe dynamics: $C_{\mathrm{contact}}$ sums contact force magnitudes across all robot-scene pairs outside the allowed finger-object grasp set (capped at 100 N), while $C_{\mathrm{jam}}$—used on peg-insertion tasks—decomposes peg-board force into axial ($F_{\mathrm{peg}}^{\perp}$) and lateral ($F_{\mathrm{peg}}^{\parallel}$) components with asymmetric deadbands ($\delta_\perp=5\,\mathrm{N} < \delta_\parallel=15\,\mathrm{N}$) and quadratic excess penalties. This decomposition is physically essential because successful insertion relies on lateral wall guidance whereas jamming manifests as axial pushing; penalizing total force magnitude would penalize valid alignment.

Because soft penalties can still be outweighed by task completion rewards, exported rollouts undergo hard filtering $\mathcal{T}_{\mathrm{keep}}=\{\tau \mid y(\tau)=1, \mathcal{F}_{\mathrm{task}}(\tau)=1\}$, discarding trajectories where illegal contact exceeds 50 N at any step, stays above 20 N for 150 ms (three consecutive steps), or where the deadband-adjusted insertion force norm exceeds 15 N. Shaping and filtering are strongly complementary: filtering removes most unsafe interactions, while shaping lifts the filter pass rate among successful rollouts from 24%–31% to 46%–50%, nearly halving the rollouts needed to collect 3,000 clean demonstrations.

### Loss & Training
The generator maximizes the combined per-step reward:

$$r_t = r_{\mathrm{task}}(s_t, a_t) - r_{\mathrm{safe}}(s_t, a_t) + \alpha\,y(\tau)\,r_{\mathrm{div}}(s_t, s_{t+1}, z)$$

Running return-scale normalization is applied only to $r_{\mathrm{task}}-r_{\mathrm{safe}}$, after which the diversity term is added with weight $\alpha$ (fixed at $\alpha=0.3$ across all tasks in the main comparison) throughout both curriculum phases. The privileged generator is trained with FlashSAC (two distributional residual MLP critics with 101 atoms, 8-step returns, $\gamma=0.99$, batch size 2,048) for 50M environment steps on one B200 GPU. Once frozen, 3,000 filtered demonstrations are rolled out from $\rho_0$, rendered at 20 Hz from calibrated left-shoulder and wrist cameras ($480\times 640$, padded/resized to $224\times 224$), and used to fine-tune the same DROID-pretrained flow-matching $\pi_{0.5}$ policy (15-step action chunks, 10 flow-matching steps, batch size 16, 20k steps) with an identical recipe across all baselines.

## Key Experimental Results

### Main Results
Evaluated on four Franka Research 3 tasks (PnP-Banana, StackCube, FMB-Round, FMB-SqCircle) reconstructed in Isaac Sim, every generated-data baseline exports 3,000 successful demonstrations to fine-tune the same DROID-pretrained $\pi_{0.5}$ model. The table below summarizes simulation (3 seeds $\times$ 50 episodes) and zero-shot real-robot (first seed, 20 trials per task) success rate (SR, %) and mean completion time over successes (Time, s):

| Data Source | PnP-Banana Sim SR / Time | StackCube Sim SR / Time | FMB-Round Sim SR / Time | FMB-SqCircle Sim SR / Time | Sim Avg SR | Real Avg SR (Per-Task SR) |
|-------------|--------------------------|-------------------------|-------------------------|----------------------------|------------|---------------------------|
| H20 (20 human demos) | 1.3% / 27.5s | 7.3% / 21.2s | 0.0% / 20.0s | 0.0% / 20.0s | 2.2% | 0.0% (0 / 0 / 0 / 0) |
| MP (CaP-X planner) | 1.3% / 29.4s | 3.3% / 22.6s | 6.0% / 16.3s | 2.7% / 16.7s | 3.3% | 16.3% (20 / 0 / 40 / 5) |
| MimicGen (MG) | 41.3% / 21.5s | 48.7% / 18.5s | 31.3% / 12.3s | 35.3% / 9.6s | 39.2% | 23.8% (0 / 50 / 25 / 20) |
| PGDG (perturbation) | 27.3% / 20.9s | 42.0% / 17.2s | 15.3% / 14.7s | 30.7% / 14.0s | 28.8% | 25.0% (0 / 50 / 30 / 20) |
| PLD (residual RL) | 20.0% / 23.4s | 37.3% / 16.1s | 28.0% / 6.3s | 8.0% / 11.8s | 23.3% | 13.8% (5 / 30 / 15 / 5) |
| ExpertGen (EG) | 5.3% / 16.7s | 34.7% / 12.7s | 34.0% / 10.5s | 36.0% / 8.4s | 27.5% | 17.5% (30 / 30 / 5 / 5) |
| P-RFCL ($\alpha=0$) | 73.3% / 8.4s | 28.7% / 5.1s | 38.7% / 3.4s | 20.7% / 4.2s | 40.4% | 38.8% (45 / 35 / 45 / 30) |
| **DiscoDemo (Ours)** | **85.3%** / 9.3s | **56.7%** / 9.3s | **61.3%** / 4.2s | **44.7%** / 3.6s | **62.0%** | **77.5%** (**90 / 75 / 80 / 65**) |

In real-robot throughput (successes per hour, Succ./h), DiscoDemo outperforms P-RFCL by wide margins across all four tasks: 300 vs. 79 on PnP-Banana, 187 vs. 58 (and 71/73 for MG/PGDG) on StackCube, 429 vs. 132 on FMB-Round, and 227 vs. 72 on FMB-SqCircle, completing tasks in 3.4–9.3 s compared with 12.8–20.9 s for MG/PGDG.

### Ablation Study
Ablation of safety shaping and export filtering on PnP-Banana and FMB-SqCircle, measuring illegal contact impulse IC ($\mathrm{N}\cdot\mathrm{s}$), container displacement CD (cm), and export-filter pass rate among successful rollouts:

| Config (Shaping / Filter) | PnP-Banana IC (N·s) ↓ | PnP-Banana CD (cm) ↓ | FMB-SqCircle IC (N·s) ↓ | FMB-SqCircle CD (cm) ↓ | Filter Pass Rate (Banana / SqCircle) |
|---------------------------|-----------------------|----------------------|-------------------------|------------------------|--------------------------------------|
| ✗ / ✗ (unconstrained) | 21.3 | 1.37 | 73.0 | 10.48 | — |
| ✓ / ✗ (shaping only) | 15.1 | 1.32 | 22.9 | 13.13 | — |
| ✗ / ✓ (filter only) | 8.1 | 1.06 | 3.3 | **2.20** | 31.3% / 23.8% |
| **✓ / ✓ (full model)** | **6.8** | **1.04** | **1.2** | 5.89 | **49.9%** / **46.4%** |

### Key Findings
- **Dataset-level coverage predicts downstream BC better than fixed-scene diversity**: Using Vendi Score over RBF kernels of 14D object/end-effector pose DCT-II embeddings, full-dataset Coverage correlates more strongly with downstream $\pi_{0.5}$ success than single-scene Diversity on every task (Spearman rank correlation 0.50 vs. 0.39 averaged across tasks, and 0.86 vs. 0.68 on PnP-Banana). Multiple solutions matter insofar as they broaden support across the full task distribution.
- **Diversity weight $\alpha$ exhibits an inverted-U trade-off**: Increasing $\alpha$ monotonically raises trajectory diversity, but excessive diversity compromises generator task completion; downstream success peaks at an intermediate $\alpha$ (between 0.1 and 1.0 per task, with $\alpha=0.3$ serving as a reliable default).
- **Privileged-state parallel RL keeps end-to-end compute low**: Avoiding repeated forward passes through a large vision-based VLA prior makes P-RFCL and DiscoDemo far faster to train than PLD and ExpertGen (which hit the 24-hour cap at only 2.4–4.0M steps). The representation-learning overhead of diversity is modest and can even uncover successful insertion strategies earlier in training.
- **Complementary to corrective data collection (DAgger / DART)**: Adding DAgger or DART improves both P-RFCL and DiscoDemo, yet DiscoDemo maintains a clear advantage under identical corrective budgets. Broadening the static successful-behavior manifold and adding off-nominal recovery labels address distinct sources of covariate shift.

## Highlights & Insights
- **Sharp empirical characterization of the efficiency-versus-coverage trade-off**: The experiments cleanly contrast human-augmentation methods (broader support but long 13–21 s trajectories inheriting suboptimal human motions) with single-mode RL (short 3–9 s paths but brittle under deviation), showing that multi-modal RL captures both high success and high real-world throughput.
- **Pragmatic systems engineering for off-policy RL data generation**: Retroactive episode-ID lookup for trajectory-level success gating fits cleanly into $n$-step off-policy FlashSAC without destabilizing training, and pooling frontier outcomes across parallel environments turns RFCL's curriculum into a $17\times$ faster GPU-native generator.
- **Axial-versus-lateral jamming penalty is directly reusable**: Splitting peg-hole contact forces into axial pushing and lateral guidance with separate deadbands prevents safety penalties from suppressing compliant wall-guided insertion, offering a clean template for contact-rich assembly and dexterous manipulation pipelines.
- **Model-agnostic static data flywheel**: Because the generator exports standard multi-camera observation-action datasets, the paradigm of "few human demos $\to$ privileged multi-modal RL $\to$ safety curation $\to$ static VLA fine-tuning" transfers readily to diffusion policies and other flow-matching VLA architectures.

## Limitations & Future Work
- **Dependence on accurate simulation, privileged states, and state resets**: DiscoDemo requires faithful real-to-sim workcell reconstruction, privileged object/contact state access, and arbitrary state resets, restricting its use on deformable objects, fluids, or tasks with ambiguous success criteria.
- **Limited scene complexity and hand-crafted safety specifications**: Evaluation covers four single-arm tabletop tasks with relatively modest sim-to-real gaps, and the allowed contact sets, force caps, and deadbands are manually configured per task.
- **Learner-agnostic diversity objective**: METRA encourages uniform displacement diversity in privileged state space rather than targeting states where the downstream visuomotor policy actually fails; future work could explore task-general safety specifications and learner-aware coverage objectives.

## Related Work & Insights
- **vs MimicGen / PGDG**: Both scale human demonstrations via object-centric retargeting or B-spline trajectory perturbations without RL training, but inherit suboptimal human motions and geometric retargeting limits; DiscoDemo discovers multiple short, closed-loop solutions from scratch via RL, achieving much higher success and speed on contact-rich tasks.
- **vs RFCL / DemoStart**: Both use demonstration-driven reverse curricula to bootstrap sparse-reward RL for a single policy (mirroring the P-RFCL baseline); DiscoDemo parallelizes the curriculum for a $17\times$ speedup and adds success-gated latent skill discovery specifically to broaden downstream BC coverage.
- **vs PLD / ExpertGen**: These methods perform residual RL or noise steering atop frozen vision-based VLA priors, incurring heavy per-step compute and remaining constrained by the prior's behavioral modes; DiscoDemo trains a lightweight privileged-state generator that is much faster and freer to discover distinct solution modes.
- **vs DAgger / DART**: Corrective methods collect recovery actions on learner-visited or action-perturbed off-nominal states, whereas DiscoDemo expands successful solution modes in a reusable static dataset; experiments confirm the two approaches are complementary rather than redundant.

## Rating
- Novelty: ⭐⭐⭐⭐ Clearly repositions RL as a multi-modal data generator for VLA imitation learning, cleanly integrating a parallel reverse curriculum, success-gated METRA diversity, and physical safety curation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates four real-to-sim tabletop tasks (including precision peg insertion) against seven baselines across simulation seeds and zero-shot real-robot trials, backed by Vendi Score correlations, $\alpha$ sweeps, safety ablations, and DAgger/DART complementarity tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative with thorough appendix details, transparent baseline reimplementations, and clear quantitative and qualitative analyses.
- Value: ⭐⭐⭐⭐⭐ High practical and methodological value for robot imitation learning and VLA synthetic data pipelines, demonstrating how efficient, high-coverage simulated trajectories substantially boost zero-shot sim-to-real transfer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning](residual_modeling_closes_the_regression_and_generative_policy_gap_in_robot_learn.md)
- [\[ICLR 2027\] EgoMatrix: Physically Faithful Dexterous Robot Demonstrations from Egocentric Human Videos](egomatrix_physically_faithful_dexterous_robot_demonstrations_from_egocentric_hum.md)
- [\[CVPR 2026\] AffordGen: Generating Diverse Demonstrations for Generalizable Object Manipulation with Affordance Correspondence](../../CVPR2026/robotics/affordgen_generating_diverse_demonstrations_for_generalizable_object_manipulatio.md)
- [\[ICLR 2026\] DataMIL: Selecting Data for Robot Imitation Learning with Datamodels](../../ICLR2026/robotics/datamil_selecting_data_for_robot_imitation_learning_with_datamodels.md)
- [\[ICLR 2027\] Uncertainty Quantification for Flow-Based Generalist Robot Policies](uncertainty_quantification_for_flow-based_generalist_robot_policies.md)

</div>

<!-- RELATED:END -->
