---
title: >-
  [Paper Note] Scaling Empowered Agents
description: >-
  [ICLR 2027][Reinforcement Learning][Empowerment Maximization] SEE bridges mutual-information skill learning and closed-loop empowerment with a two-policy switching recipe that scales to high-DoF continuous control and Craftax-Classic.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Empowerment Maximization
  - Unsupervised Skill Discovery
  - Intrinsic Motivation
date: 2026-12-19
content_hash: 5808be0227e4134e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/scaling_empowered_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/scaling_empowered_agents/) for clean math rendering, diagrams, and cross-venue search.

# Scaling Empowered Agents

**Conference**: ICLR 2027  
**arXiv**: [2610.13002](https://arxiv.org/abs/2610.13002)  
**OpenReview**: [https://openreview.net/forum?id=xfUuHllNd9](https://openreview.net/forum?id=xfUuHllNd9)  
**Code**: [https://empowerment-geometry.github.io/scaling-empowerment/](https://empowerment-geometry.github.io/scaling-empowerment/)  
**Area**: Reinforcement Learning  
**Keywords**: Empowerment Maximization, Unsupervised Skill Discovery, Mutual Information, Intrinsic Motivation, Reinforcement Learning  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/scaling_empowered_agents/](https://en.papernotes.org/ICLR2027/reinforcement_learning/scaling_empowered_agents/)  

## TL;DR
This paper introduces SEE (Skills Estimate Empowerment), a scalable online empowerment-maximization algorithm that turns mutual-information skill learning into a pointwise closed-loop empowerment lower-bound estimator, scaling to high-DoF continuous control and open-ended Craftax-Classic where agents emergently gather resources, build houses, craft tools, and survive without extrinsic rewards.

## Background & Motivation
Empowerment, an information-theoretic measure of an agent's capacity to control its future environment, has long been proposed as a unified principle behind causal modeling, resource acquisition, homeostasis, and human exploration. Yet despite decades of theory predicting that empowerment maximization should produce rich intelligent behaviors in open-ended "big worlds," empirical demonstrations have remained confined to tabular or low-dimensional toy domains. Exact solvers like Blahut-Arimoto are intractable in high dimensions, and deep learning methods such as VIM and LatentGCE break down when scaled to high-DoF continuous control or large, partially observed discrete environments.

The core tension is computational and structural: maximizing potential empowerment requires first estimating the maximal channel capacity across all reachable states and then training a policy to ascend that landscape. Prior deep empowerment methods adopt open-loop action-sequence formulations that must fit forward models or inverse decoders over high-dimensional action sequences while optimizing a source distribution, leading to severe instability and poor state coverage. Meanwhile, modern mutual-information skill learning (MISL) methods (such as CSF and METRA) reliably scale to complex control tasks, but they only maximize effective empowerment from a fixed initial state distribution rather than learning a policy that actively navigates to high-empowerment states.

This paper bridges the two by noting that under closed-loop empowerment, a state's empowerment corresponds to the number of distinguishable reactive skills executable from that state, so a skill value function learned by MISL naturally lower-bounds pointwise potential empowerment. **Core idea: introduce SEE (Skills Estimate Empowerment), a two-policy online algorithm that uses two-stage switching rollouts and regularized long-horizon skill classifiers to estimate state-wise empowerment lower bounds, and trains a potential empowerment policy to ascend this estimated landscape—converting arbitrary scalable skill-learning methods into scalable empowerment maximizers.**

## Method

### Overall Architecture
SEE decomposes reward-free empowerment maximization into two coupled reinforcement learning loops. An outer potential empowerment policy $\pi_{\mathrm{pot}}$ "accrues power" by navigating to states $s_0$ with many controllable futures, while an inner effective empowerment skill policy $\pi_{\mathrm{eff}}(a \mid s, z; s_0)$ "spends power" by sampling a latent skill $z$ at the switch state $s_0$ and executing a long-horizon closed-loop trajectory. A contrastive skill classifier yields a variational mutual-information lower bound whose expected skill value serves as the pointwise intrinsic reward for $\pi_{\mathrm{pot}}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Reset & State"] --> B["Two-Stage Switching Rollout<br/>Run potential policy, then switch to skill policy"]
    B --> C["Bilinear Long-Horizon Skill Classifier & Bottleneck<br/>InfoNCE over geometric future states"]
    C --> D["Inner Effective Empowerment & Annealed Reward<br/>Update skill policy and skill critic"]
    D --> E["Outer Potential Empowerment Optimization<br/>Average 8 sampled skill values as intrinsic reward"]
    E -->|Navigate to higher-empowerment switch states| B
```

### Key Designs

**1. Two-Stage Switching Rollout: Probing empowerment locally across reachable states**

In large state spaces, learning skills from every possible state before planning is intractable, whereas standard MISL only launches skills from reset states and never probes distant high-empowerment regions. SEE collects each training episode in two phases: it first rolls out $\pi_{\mathrm{pot}}$ for $M$ steps (100 steps in both continuous benchmarks and Craftax-Classic) to reach a switch state $s_0$, then draws a fixed skill $z \sim \mathrm{Unif}(\mathbb{S}^{d-1})$ and executes $\pi_{\mathrm{eff}}(a \mid s, z; s_0)$ for the remaining $T - M$ steps (300 in continuous tasks, 900 in Craftax-Classic).

This switching scheme turns skills into local probes of the empowerment landscape. Because skills are always trained from the frontier actually reached by $\pi_{\mathrm{pot}}$, the estimator stays accurate precisely where the potential policy is exploring, enabling progressive climbing toward richer states such as the arena center, the soccer ball, the cubes, or resource-rich inventories.

**2. Bilinear Long-Horizon Skill Classifier & Bottleneck: Preventing continuous MI collapse and overfitting**

To estimate closed-loop effective empowerment $\mathcal{E}_{\mathrm{eff}}(\pi, s_0) = I^\pi(Z; S_+ \mid S_0 = s_0)$ over long horizons, SEE adapts contrastive successor features (CSF) from one-step transitions to geometrically sampled future states $\Delta \sim \mathrm{Geom}(1-\gamma)$, parameterizing the InfoNCE classifier logit as a bilinear difference of learned representations:

$$f_\phi(s, s_+, z) = \frac{1}{\tau} z^\top \bigl(\phi(s_+) - \phi(s)\bigr)$$

with temperature $\tau = 0.1$. Compared with an unconstrained MLP pair decoder, this representation-difference form forces skills to separate linearly across sustained state displacements, preventing policies from exploiting fragile classifier decision boundaries.

Because unconstrained continuous MI can become arbitrarily large via microscopic perturbations, SEE adds two practical regularizers. First, in continuous tasks it applies an information bottleneck by injecting i.i.d. Gaussian noise into classifier inputs during encoder updates (while keeping policy and critic inputs unnoised), forcing skills to induce changes larger than the noise scale. Second, it restricts the empowerment context variables fed to the classifier (ball $x,y$ in AntSoccer, 3-cube positions in BuilderBench, and 12-dim inventory in Craftax-Classic—avoiding perverse incentives like intentionally lowering health) while still giving the policies and critics full observations. Finally, to prevent context overfitting in continuous settings, SEE defaults to a Joint MI classifier trained on sampled within-trajectory pairs, whereas in Craftax-Classic it copies switch states to roll out fresh skill branches for an unbiased Conditional MI (CMI) classifier.

**3. Inner Effective Empowerment & Annealed Reward: Balancing early exploration with a valid MI lower bound**

In theory, using the normalized log-likelihood ratio of the skill classifier as the intrinsic reward makes the expected skill value function a valid variational lower bound on effective empowerment. In practice, however, the log-partition normalization term acts as a skill-agnostic anti-exploration penalty that stalls early learning. SEE resolves this with an annealed effective-policy reward:

$$r_{\mathrm{eff}}(s, a, s'; s_0, z) = f_\phi(s_0, s', z) - \lambda \log \frac{1}{K}\left(e^{f_\phi(s_0, s', z)} + \sum_{j=1}^{K-1} e^{f_\phi(s_0, s', z_j)}\right)$$

using $K = 1024$ negative skills drawn from the uniform sphere prior. The weight $\lambda$ stays at $0$ for the first 30% of training to encourage broad exploration, anneals linearly to $1$ over 30%–80%, and remains at $1$ for the final 20% so that $Q_{\mathrm{eff}}$ converges to a calibrated empowerment lower bound.

Because the inner policy and critic condition on $(s, s_0, z)$, continuous SAC environments use Hindsight Experience Relabeling (HER)—resampling anchor states $s_0'$ geometrically backward in time and greedily relabeling $z'$ by Monte-Carlo return—to improve sample efficiency. In partially observed Craftax-Classic, SEE uses a recurrent PQN architecture with a 512-unit LSTM whose hidden state resets at every skill switch so each skill starts from a clean memory.

**4. Outer Potential Empowerment Optimization: Ascending expected skill value as an intrinsic reward**

Given the learned skill critic, SEE estimates the pointwise potential empowerment lower bound at any state $s$ via an 8-sample Monte-Carlo average over uniform skills launched from $s$ itself:

$$r_{\mathrm{pot}}(s) = \frac{1}{8} \sum_{k=1}^{8} Q_{\mathrm{eff}}(s, a_k; s, z_k), \qquad z_k \sim p(z),\; a_k \sim \pi_{\mathrm{eff}}(\cdot \mid s, z_k; s)$$

The outer potential policy $\pi_{\mathrm{pot}}(a \mid s)$ and its critic simply optimize $r_{\mathrm{pot}}(s)$ via standard RL, learning to seek and hold states with maximal future control. Because the variational bound is only tight when the classifier tracks the current policy, SEE maintains a smaller, recent-only replay buffer for classifier updates separate from the main actor-critic replay buffer.

### Loss & Training
- **Classifier Training**: InfoNCE loss over recent experience in a dedicated encoder buffer ($\tau = 0.1$, batch size 256/1,024 in continuous tasks and 4,096 in Craftax-Classic).
- **Continuous Control (Ant / AntSoccer / BuilderBench)**: SAC with twin 512-unit GELU + LayerNorm MLP critics, learning rate $3\times 10^{-4}$, discount $\gamma = 0.99$, trained for 500M steps (Ant, AntSoccer) or 100M steps (BuilderBench) across 5 seeds; classifier noise std 0.05 / 0.05 / 0.01.
- **Open-Ended Discrete Control (Craftax-Classic)**: GPU-accelerated PQN (512-unit FC + LayerNorm + ReLU + 512-unit LSTM), HER disabled, CMI branching rollouts (0.9 extra simulator steps per live step), discount $\gamma = 0.95$, trained for 2B live steps (reaching 7–8 achievements by 1B steps), with $\lambda$ annealed from 600M to 1.6B steps.

## Key Experimental Results

### Main Results
SEE is evaluated on three high-DoF continuous control tasks (Ant, AntSoccer, BuilderBench) and one large, partially observed discrete environment (Craftax-Classic), compared against deep empowerment baselines VIM and LatentGCE. Because MI magnitudes are not directly comparable across objectives, external task-grounded behavioral metrics are tracked alongside learned empowerment.

| Dataset | Empowerment DoFs | External Metric | Ours (SEE) | VIM | LatentGCE | Prev. Best Intrinsic Exploration |
|---------|------------------|-----------------|------------|-----|-----------|----------------------------------|
| Craftax-Classic | 12-dim inventory (1345-dim obs) | Achievements per rollout (out of 22, at 1B steps) | **7–8** | — | — | ~5.5 (Mohamed et al., 2026) |
| Ant | 42-dim full state | Distance to center & cell coverage (576 cells) | Reaches center & near-complete 576-cell coverage | Unstable, largely stationary | Stationary, misses center | — |
| AntSoccer | 2-dim ball $(x,y)$ | Distance to ball & ball cell coverage (576 cells) | Approaches ball & kicks in diverse directions (**539** cells) | Unstable, largely stationary | Inconsistent; often kicks ball into low-empowerment corner | — |
| BuilderBench | 9-dim 3-cube positions | Gripper distance to cubes & block displacement | Navigates behind cubes and stays close; pushes in all directions | Perturbs cubes but fails to stay close | Perturbs cubes but fails to stay close | — |

### Ablation Study

| Config | Continuous Control (Ant / AntSoccer / BuilderBench) | Discrete Control (Craftax-Classic) | Note |
|--------|-----------------------------------------------------|------------------------------------|------|
| Full SEE (Joint MI continuous, CMI Craftax) | Reliably reaches target & saturates coverage (539 cells in AntSoccer) | Steadily rising empowerment; 7–8 achievements | Full method balancing stability and valid lower bound |
| w/o Policy Switching (25% pot / 75% skill from reset) | Misses center in Ant, far from cubes in BuilderBench, far from ball in AntSoccer | Sharp drop in achievements | Skills fail to cover distant high-empowerment states |
| Swapped MI Variant (CMI in continuous / Joint MI in Craftax) | CMI overfits perturbations in Ant (barely moves); shorter kicks in AntSoccer | Joint MI collapses empowerment values despite high achievements | Joint MI prevents overfitting in continuous DoFs; CMI prevents collapse in Craftax |
| Pair Decoder ($z^\top g_\psi([s,s_+])/\tau$) | AntSoccer visitation drops **539 → 280** cells; ball barely moves | Worse stability and behavior | Over-expressive classifier invites policy overfitting |
| Fixed Reward Normalization ($\lambda=1$ or $\lambda=0$) | Minimal effect in continuous environments | $\lambda=1$ severely hurts achievements; $\lambda=0$ gets **>9** achievements but loses valid bound | Annealing is critical in Craftax for exploration plus bound validity |

### Key Findings
- **Policy switching and bilinear representation regularization are decisive**: Removing the two-stage switching rollout or replacing the bilinear difference-of-representations logit with a general pair decoder causes the sharpest collapse in behavior (halving AntSoccer visitation from 539 to 280 cells), confirming that out-of-the-box MISL does not directly yield potential empowerment maximization.
- **Clear division between accruing and spending power**: Trajectory traces across all four benchmarks show estimated empowerment rising monotonically during the potential phase ($\pi_{\mathrm{pot}}$ moving to the center, approaching the ball/cubes, or gathering materials) and dropping during the skill phase ($\pi_{\mathrm{eff}}$ fanning out, kicking the ball, moving blocks, or crafting/building), concretely illustrating the complementarity of potential and effective empowerment.
- **Emergent open-ended behaviors without extrinsic rewards**: In Craftax-Classic, SEE spontaneously learns (1) resource gathering and tool crafting (wood, crafting tables, wooden swords, pickaxes, furnaces), (2) environment modification (constructing a "house" of plants and crafting tables early in training to defend against nighttime enemies), and (3) survival (dodging and killing zombies and skeletons)—producing far richer behaviors than a naive survival reward ($r=1$ per step).

## Highlights & Insights
- **Clean reduction of empowerment maximization to skill learning plus outer ascent**: Rather than wrestling with intractable open-loop channel capacity optimization, SEE separates effective from potential empowerment and leverages MISL critics as closed-loop lower bounds, unlocking standard deep RL machinery (SAC/PQN) at billion-step scale.
- **High-signal engineering diagnosis of scaling bottlenecks**: The paper isolates the exact failure modes of high-dimensional empowerment—infinite continuous MI (noise bottleneck), meaningless variable exploitation (context restriction), classifier overfitting (bilinear difference encoder + recent-only buffer), and exploration vs. calibration tension ($\lambda$ annealing)—and backs each fix with targeted ablations.
- **Transferable two-policy probing recipe**: Pairing an outer positioning policy with an inner conditioned skill probe can transfer directly to hierarchical subgoal discovery, recoverable/safe state seeking, and pre-manipulation positioning in robotics.

## Limitations & Future Work
- **Sensitivity to hand-selected empowerment variables**: To prevent agents from controlling trivial or undesirable variables (such as health or hunger), the classifier's input degrees of freedom must be specified manually. Automatically learning what representations of the world are worth controlling remains an open problem.
- **Divergent recipes across continuous and discrete domains**: Continuous tasks rely on Joint MI, SAC, HER, and Gaussian noise bottlenecks, whereas Craftax-Classic requires CMI branching rollouts (which depend on simulator state copying), PQN, no HER, and $\lambda$ annealing. State copying limits direct deployment in non-resettable or real-world environments.
- **High sample complexity and HER bias**: Training requires 100M–500M steps in continuous tasks and 1B–2B steps in Craftax-Classic, and the authors note that HER introduces bias and partial skill collapse. Future work on unified parameterizations, world-model-assisted empowerment estimation, or pretrained representations could substantially improve sample efficiency.

## Related Work & Insights
- **vs VIM / LatentGCE**: VIM optimizes a variational lower bound on open-loop action-sequence empowerment via an inverse decoder, and LatentGCE fits a linear-Gaussian latent forward channel for closed-form open-loop empowerment; both fail to scale cleanly to high-DoF control. SEE shifts to closed-loop policy empowerment estimated via MISL critics, avoiding unstable action-sequence source optimization.
- **vs CSF / METRA / DIAYN (MISL)**: Standard MISL methods maximize effective empowerment from a fixed initial state distribution and never learn a policy to seek high-empowerment states. SEE adopts CSF's bilinear difference-of-representations classifier as its inner engine and upgrades it to potential empowerment maximization via two-stage switching and an outer critic.
- **vs VIC (Variational Intrinsic Control)**: VIC established the theoretical link between closed-loop empowerment and alternating variational policy improvement, but only in small-scale settings. SEE builds explicitly on VIC's theoretical foundation and contributes the practical algorithmic recipe needed to scale it to high-DoF continuous control and open-ended Craftax.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegant conceptual and algorithmic bridge turning modern MISL into scalable closed-loop potential empowerment maximization; builds on VIC's theory with strong original systems and algorithmic insight.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers high-DoF locomotion, manipulation, and open-ended discrete Craftax with solid baseline reimplementations and candid, comprehensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp distinction between potential vs. effective and open-loop vs. closed-loop empowerment, supported by intuitive figures and thorough appendix details.
- Value: ⭐⭐⭐⭐⭐ First compelling empirical demonstration of empowerment maximization emerging into house-building, tool crafting, and survival at "big world" scale, offering a strong open-source foundation for intrinsic motivation research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] PlatoLTL: Scaling LTL-Guided Multi-Task RL](platoltl_scaling_ltl-guided_multi-task_rl.md)
- [\[ICLR 2027\] GROW: Aligning GRPO with State-Action Modeling for Open-World VLM Agents](grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents.md)
- [\[ICLR 2026\] ComputerRL: Scaling End-to-End Online Reinforcement Learning for Computer Use Agents](../../ICLR2026/reinforcement_learning/computerrl_scaling_end-to-end_online_reinforcement_learning_for_computer_use_age.md)
- [\[ICLR 2027\] Measuring Empowerment from Offline Data for Intrinsically Motivated Exploration](measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration.md)
- [\[AAAI 2027\] Learning What to Activate: Combinatorial Capability Allocation for Long-Horizon Multimodal Agents](../../AAAI2027/reinforcement_learning/learning_what_to_activate_combinatorial_capability_allocation_for_long-horizon_m.md)

</div>

<!-- RELATED:END -->
