---
title: >-
  [Paper Note] Measuring Empowerment from Offline Data for Intrinsically Motivated Exploration
description: >-
  [ICLR 2027][Reinforcement Learning][Offline Empowerment] Estimates maximal empowerment purely from unlabeled offline data via TD-learned latent Gaussian occupancy measures to accelerate sparse-reward online RL exploration.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Offline Empowerment
  - Intrinsic Motivation
  - Goal-Conditioned RL
date: 2026-12-19
content_hash: b0d7f0082634cb46
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/) for clean math rendering, diagrams, and cross-venue search.

# Measuring Empowerment from Offline Data for Intrinsically Motivated Exploration

**Conference**: ICLR 2027  
**arXiv**: [2610.24461](https://arxiv.org/abs/2610.24461)  
**OpenReview**: [https://openreview.net/forum?id=9djgJUGgkg](https://openreview.net/forum?id=9djgJUGgkg)  
**Code**: [https://github.com/ishirgarg/offline-empowerment](https://github.com/ishirgarg/offline-empowerment)  
**Area**: Reinforcement Learning  
**Keywords**: Offline Empowerment, Intrinsically Motivated Exploration, Discounted State Occupancy Measure, Goal-Conditioned RL, Offline-to-Online RL  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/](https://en.papernotes.org/ICLR2027/reinforcement_learning/measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/)  

## TL;DR
This paper introduces the first method to estimate maximal (potential) empowerment in continuous control purely from unlabeled offline trajectories by jointly learning a skill-conditioned policy and its latent Gaussian discounted state occupancy measure via temporal differences, then using a trajectory-max empowerment bonus to guide online sparse-reward goal-conditioned RL.

## Background & Motivation
Online exploration remains a central bottleneck in sparse-reward reinforcement learning. Conventional exploration objectives often treat all states in the state space or prior dataset uniformly, forcing the agent to exhaustively visit low-value regions and inflating sample complexity. In practice, however, states differ sharply in how much leverage they grant over the future: standing at a maze junction or next to a soccer ball enables many distinct future trajectories, whereas sitting in a dead end or stepping into a random one-way teleporter leaves the agent with little control. Empowerment formalizes this notion as the maximum mutual information between a latent skill choice and the resulting future state distribution, offering a principled prior for where online exploration is most valuable.

Adapting empowerment to the offline-to-online setting—where large pools of unlabeled prior trajectories are available—breaks existing estimators. Prior empowerment methods such as DIAYN, DADS, and variational mutual-information approaches rely on rolling out a skill-conditioned policy online to measure whether achieved outcomes align with the policy's intended skills. On a static offline dataset collected by an unknown behavior policy, neither online rollouts nor the behavior policy's intentions are accessible. Simply porting online estimators to offline data via contrastive learning, flow-based behavior cloning, or offline RL regularization fails: they either estimate only the fixed behavior policy's action empowerment rather than the maximal achievable empowerment, or collapse due to distribution shift, high variance, and missing action constraints.

The paper starts from a clean structural observation: a policy's effective empowerment depends on the policy solely through its discounted state occupancy measure, which satisfies a Bellman recursion and can therefore be learned off-policy via temporal differences (TD) from static transitions. **Core idea: jointly learn a skill-conditioned policy and its latent Gaussian discounted state occupancy measure purely from unlabeled offline transitions via TD backups and local modified-empowerment gradients to approximate potential empowerment, then convert the frozen estimator into a trajectory-max exploration bonus for online sparse-reward RL.**

## Method

### Overall Architecture
The pipeline has two stages: offline empowerment pretraining and online empowerment-guided exploration. Offline, given only unlabeled transitions from an unknown behavior policy, the method learns skill-conditioned discounted state occupancy models $Q_\theta^z$ and $V_\theta^z$ via Bellman backups, parameterizes them in a shared latent space as isotropic Gaussians so future latents can be sampled directly, and updates a behavior-regularized skill-conditioned policy along the gradient of a locally modified empowerment objective; once converged, the frozen $V_\theta^z$ yields a state-level empowerment estimator $\hat{\mathcal{E}}(s)$. Online, rather than adding $\hat{\mathcal{E}}(s)$ as a per-step reward, the agent trains a network $B_\omega(s,a)$ to predict the maximum empowerment attained anywhere along the trajectory containing $(s,a)$ and adds it as an auxiliary policy objective on top of CRL, RND, or SUPE.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    D["Unlabeled Offline Dataset<br/>(s, a, s')"] --> OCC["TD Occupancy & Latent Gaussian Modeling<br/>Learn Q_theta^z and V_theta^z"]
    OCC --> POL["Modified-Empowerment Policy Optimization<br/>Importance sampling + BC-regularized pi(a|s,z)"]
    POL -->|Joint alternating updates| OCC
    OCC --> EST["Frozen Offline Empowerment Estimator<br/>Monte Carlo readout of E_hat(s)"]
    EST --> BONUS["Trajectory-Max Empowerment Bonus<br/>Train B_omega(s,a) on trajectory max E_hat"]
    BONUS --> ONLINE["Online Sparse-Reward Goal-Conditioned RL<br/>CRL / RND / SUPE policy optimization"]
```

### Key Designs

**1. TD Occupancy & Latent Gaussian Modeling: learning and sampling future-state distributions without rollouts**

Estimating effective empowerment offline requires both evaluating future-state occupancy under a newly optimized skill policy and drawing samples from it, neither of which is directly tractable in high-dimensional continuous spaces. The authors model the discounted state occupancy measures with neural approximators $Q_\theta^z(s^+\mid s,a)$ and $V_\theta^z(s^+\mid s)$ trained via Bellman TD targets on offline transitions $(s,a,s')$ paired with uniformly sampled future states $s^+$. Because a random $s^+$ almost never equals the current state $s$ in continuous spaces, the immediate $(1-\gamma)\mathbf{1}(s^+=s)$ term in the Bellman recursion would vanish; the authors fix this by splitting the $Q$ objective into two equally weighted losses—a bootstrapping loss on random $s^+$ and a self-transition loss with $s^+=s$ that restores the $(1-\gamma)$ boundary term. To make sampling tractable, non-linear encoders map $(s,a,z)$, $(s,z)$, and $s^+$ into a $d$-dimensional latent space, parameterizing log-occupancies as scaled negative squared Euclidean distances:

$$\log Q^z(s^+\mid s,a) = -\frac{1}{d}\|\phi_Q(s,a,z) - \psi(s^+)\|^2, \qquad \log V^z(s^+\mid s) = -\frac{1}{d}\|\phi_V(s,z) - \psi(s^+)\|^2$$

This parameterization induces an isotropic Gaussian $p(\psi\mid \phi) = \mathcal{N}(\phi, \frac{d}{2}I)$ directly in latent space. Even though raw states $s^+$ cannot be decoded from $\psi$, computing mutual information only requires evaluating $V_\theta^{z'}(\psi_{z,m}\mid s)$ at sampled latents $\psi_{z,m}$, enabling closed-form Monte Carlo estimation without a generative state decoder. Maintaining separate $Q$ and $V$ networks with Polyak-averaged targets further stabilizes training.

**2. Modified-Empowerment Policy Optimization: approaching potential empowerment via importance sampling and BC regularization**

Evaluating a fixed behavior policy yields only a loose lower bound on empowerment, yet optimizing a deterministic policy in deterministic continuous environments causes mutual information to saturate trivially at $\gamma\log K$ whenever distinct skill trajectories do not overlap. The authors therefore restrict the policy class to clipped Gaussians with a fixed action noise standard deviation $\sigma_a$ (and add matching noise to dataset actions when training $Q_\theta$ to avoid evaluation mismatch), spreading each skill's occupancy over a neighborhood so mutual information reflects genuine spatial separation between skills' futures.

To obtain policy gradients from a state-only quantity, the method defines a marginal modified occupancy $\mathcal{M}^{z'}(s^+\mid s,\pi,z)$ where only skill $z$ takes a one-step action from $\pi(\cdot\mid s,z)$ at state $s$ (evaluated via $\mathbb{E}_{a\sim\pi}[Q^z]$) while all other skills follow $V^{z'}$. The resulting $(\pi,z)$-modified empowerment $\mathcal{E}_\Delta(s;\pi,z)$ is rewritten via importance weighting over the easily sampled $V^{z'}$:

$$\mathcal{E}_\Delta(s;\pi,z) = \frac{1}{K}\sum_{z'\in\mathcal{Z}}\mathbb{E}_{s^+\sim V^{z'}(\cdot\mid s)}\left[\frac{\mathcal{M}^{z'}(s^+\mid s,\pi,z)}{V^{z'}(s^+\mid s)}\log\frac{\mathcal{M}^{z'}(s^+\mid s,\pi,z)}{\frac{1}{K}\sum_{z''\in\mathcal{Z}}\mathcal{M}^{z''}(s^+\mid s,\pi,z)}\right]$$

Because unconstrained maximization offline would exploit out-of-distribution actions with spurious occupancy predictions, the policy objective adds a quadratic behavioral constraint $-\frac{\alpha_{\text{bc}}}{2}\|a - \mu_\theta(s,z)\|^2$ and optimizes jointly with $Q_\theta$ and $V_\theta$ using reparameterized action samples. At convergence, substituting $V_\theta^z$ into the effective empowerment formula yields the final estimator $\hat{\mathcal{E}}(s)$.

**3. Trajectory-Max Empowerment Bonus: guiding agents toward high-empowerment hubs without trapping them**

Adding the frozen offline empowerment $\hat{\mathcal{E}}(s)$ directly as a per-step intrinsic reward creates a failure mode: the agent lingers in high-empowerment states (such as a maze junction or beside the ball) instead of leaving them to reach sparse goals. To encourage visiting high-empowerment states without penalizing departures, the authors train a twin-head regression network $B_\omega(s,a)$ on complete trajectories from both the online and offline buffers to predict the maximum empowerment achieved anywhere along the trajectory:

$$\min_\omega \;\mathbb{E}_{\tau,\,t}\Big[\big(B_\omega(s_t,a_t) - \max_{0\le k\le T}\hat{\mathcal{E}}(s_k)\big)^2\Big]$$

Taking the maximum over both past and future steps rewards actions that lead toward high-empowerment hubs while imposing no penalty for moving on afterward. In online RLPD-trained Contrastive RL (CRL), the actor simply maximizes $f(s,a,g) + \beta B_\omega(s,a) - \alpha_{\text{ent}}\log\pi(a\mid s,g)$ using the minimum of the two $B_\omega$ heads, with $\beta$ linearly annealed to zero halfway through training. Because it only appends a single term to the policy loss, it composes cleanly with RND and SUPE.

### Loss & Training
Because $Q_\theta$ and $V_\theta$ operate in log-space, regressing exponentiated targets with standard MSE risks gradient explosion. The authors use a clipped linear-exponential loss $\ell_{\text{linexp}}$ that switches to a linear branch when prediction minus target exceeds $t=5$, taking one joint gradient step on $\mathcal{L}_Q + \mathcal{L}_V + \mathcal{L}_\pi$ per iteration with Polyak target rate $\tau=0.005$. Offline pretraining uses $K=50$ discrete skills, latent dimension $d=256$, discount $\gamma=0.99$, action noise $\sigma_a=0.01$, behavioral constraint $\alpha_{\text{bc}}=0.001$, batch size 1024, and learning rate $3\times 10^{-4}$ for $10^6$ steps. Online agents sample 50/50 offline-online batches (RLPD), evaluate $\hat{\mathcal{E}}(s)$ with $M=64$ latent samples per skill shifted by the offline dataset mean, and perform 1 gradient update per environment step after a 1000-step warm-up.

## Key Experimental Results

### Main Results
Experiments span four sparse-reward, goal-conditioned OGBench tasks across 9 offline dataset pairings, evaluated qualitatively via offline empowerment maps/trajectories and quantitatively via 5-seed online success-rate curves (reported graphically in the paper without a numerical summary table).

| Task / Environment | Offline Datasets | Qualitative Offline Empowerment | Online Exploration Results (CRL / RND / SUPE) |
|---|---|---|---|
| `antmaze-medium` (25 goals, H=1000) | `navigate`, `stitch`, `explore` | Peaks at the two corridor junctions; drops sharply in dead ends and corners | Outperforms CRL on `navigate` and `stitch`; boosts both CRL + RND and SUPE; matches CRL on `explore` |
| `pointmaze-teleport` (41 goals, H=1000) | `navigate`, `stitch` | Collapses at one-way random teleporter entrances where control is lost | Improves over CRL on `stitch`; combining with RND outperforms RND alone |
| `cube-single` (30 goals, H=200) | `play`, `noisy` | High during approach/grasp and release; drops while lifted in mid-air as gripper must stay closed | Faster learning and higher success than CRL on both `play` and `noisy`; improves both RND and SUPE |
| `antsoccer-arena` (8 goals, H=500) | `navigate`, `stitch` | Peaks tightly around the ball; drops right after a kick and rises again during dribbling | Matches baseline CRL without hurting performance |

| Offline Empowerment Baseline | Mutual Information Form | Qualitative Map (`antmaze-medium` & `antsoccer-arena`) | Failure Mode |
|---|---|---|---|
| **Ours (Offline Empowerment)** | Skill empowerment $I(s^+;z\mid s)$ | Sharp peaks at junctions and around the ball; low in dead ends and uncontrollable regions | Off-policy TD occupancy + BC-constrained policy approaches potential empowerment |
| `DADS-Empowerment` | Skill empowerment $I(s^+;z\mid s)$ | Saturates near the $\log K$ ceiling almost everywhere | Lacks action/policy grounding; soft skill assignment degenerates offline |
| `CF-Empowerment` | Action empowerment $I(s^+;a\mid s)$ | Noisy and captures only coarse trends | Measures only fixed behavior-policy action MI using in-batch negatives |
| `CF-FlowBC-Empowerment` | Action empowerment $I(s^+;a\mid s)$ | Fails to recover meaningful structure | Compounding bias from learned flow-matching BC policy and dynamics model |
| `DV-Empowerment` | Action empowerment $I(s^+;a\mid s)$ | Virtually unbounded estimates | High variance of the Donsker-Varadhan bound amplified by offline model errors |

### Ablation Study
Appendix A.2 ablates the three key hyperparameters of the offline estimator and online bonus:

| Ablated Parameter | Sweep Range | Environment / Dataset | Key Observation |
|---|---|---|---|
| Action noise std $\sigma_a$ | $\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ | `antmaze-medium-navigate` | Converged validation empowerment is highly robust across three orders of magnitude |
| Behavioral constraint $\alpha_{\text{bc}}$ | $\{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 10^{-2}\}$ | `antsoccer-arena-stitch` | Stable up to $3\times 10^{-3}$; collapses at $10^{-2}$, creating an empowerment "hole" right at the ball |
| Online bonus weight $\beta$ | $\{0, 3, 10, 30\}$ | `cube-single-play`, `antmaze-medium-navigate` | All $\beta>0$ beat CRL on `antmaze`; non-monotonic on `cube-single` with $\beta=10$ best |

### Key Findings
- **Low-coverage offline data exposes a concrete BC failure mode**: On `antsoccer-arena-stitch`, trajectories near the ball are dominated by a single dribbling behavior. Setting $\alpha_{\text{bc}}=10^{-2}$ pulls all skills toward dribbling near the ball, preventing the policy from discovering distinguishable alternatives (e.g., moving away) and carving out an empowerment hole exactly at the ball. Across environments, well-behaved $\alpha_{\text{bc}}$ values span roughly one order of magnitude.
- **Action noise is structurally necessary yet insensitive to tuning**: While converged estimates barely change across $\sigma_a \in [10^{-4}, 10^{-1}]$, keeping fixed Gaussian action noise is essential to prevent continuous deterministic policies from trivially saturating mutual information at $\gamma\log K$.
- **Strong synergy with novelty- and skill-based exploration**: Empowerment captures state controllability rather than novelty, so combining it with RND or SUPE consistently yields further gains on `cube-single`, `antmaze-medium`, and `pointmaze-teleport`.

## Highlights & Insights
- **Bypassing unknown offline intentions via TD occupancy measures**: Rather than relying on error-prone dynamics rollouts or measuring only the behavior policy's mutual information, expressing effective empowerment purely as a functional of TD-learned state occupancy measures enables the first genuine offline approximation to maximal empowerment.
- **Latent negative-Euclidean parameterization makes density sampling trivial**: Parameterizing $\log V^z(s^+\mid s)$ as $-\frac{1}{d}\|\phi_V(s,z)-\psi(s^+)\|^2$ turns an intractable continuous state density into an isotropic Gaussian in latent space, supporting both Monte Carlo empowerment readout and importance-weighted policy gradients without a state decoder.
- **Trajectory-max regression avoids hub-lingering traps**: Regressing $B_\omega(s,a)$ onto $\max_{0\le k\le T}\hat{\mathcal{E}}(s_k)$ rewards reaching high-empowerment states while assigning zero penalty to leaving them afterward—a clean trick directly transferable to other state-prior exploration bonuses.
- **Physically grounded manipulation dynamics**: On `cube-single`, estimated empowerment drops while the arm lifts the block in mid-air (since the gripper must stay closed to keep control) and peaks right at grasp/release, demonstrating sensitivity to multi-step physical degrees of freedom rather than simple object proximity.

## Limitations & Future Work
- **No ground-truth quantitative validation of the estimator**: Because exact maximal empowerment is intractable in continuous control, offline evaluation relies on qualitative maps and trajectories; validating against exact solutions in discrete or linear-Gaussian benchmarks would strengthen calibration claims.
- **Sensitivity of $\alpha_{\text{bc}}$ on narrow offline datasets**: On low-coverage datasets such as `stitch`, overly strong behavioral regularization suppresses counterfactual skills within roughly a single order of magnitude, motivating adaptive or uncertainty-aware offline constraints.
- **Episode-completion delay and per-task bonus tuning**: Training $B_\omega(s,a)$ requires waiting until an online episode terminates to compute its maximum empowerment target, and $\beta$ still requires per-task tuning across $\{3,10,30\}$; online fine-tuning of $\hat{\mathcal{E}}$ or automatic $\beta$ scheduling would improve generality.
- **Low-dimensional state inputs only**: Experiments are restricted to state-based OGBench benchmarks, leaving visual observations, partial observability, and language-agent domains untested.

## Related Work & Insights
- **vs DADS / DIAYN (online skill discovery and empowerment)**: Prior skill-discovery methods require online environment rollouts to maximize variational mutual-information bounds; this paper trains entirely offline via TD occupancy backups and avoids the $\log K$ saturation observed in offline `DADS-Empowerment`.
- **vs EELMA / CF-Empowerment (contrastive offline empowerment)**: Contrastive estimators measure the effective or action empowerment $I(s^+;a\mid s)$ of the fixed data-collection policy; this paper jointly optimizes a skill-conditioned policy to approximate maximal empowerment $\max_\pi I^\pi(s^+;z\mid s)$, recovering high-control regions even when the behavior policy is narrow.
- **vs RND / SUPE (offline-to-online exploration)**: RND rewards state novelty via prediction error and SUPE extracts continuous skills from offline data for high-level SAC exploration; offline empowerment supplies an orthogonal controllability prior that stacks cleanly onto both CRL + RND and SUPE.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First purely offline estimator of maximal empowerment in continuous control, combining TD occupancy learning, latent Gaussian sampling, and modified-empowerment policy gradients cleanly.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 4 sparse-reward OGBench tasks, 9 offline datasets, 4 adapted empowerment baselines, and 3 online RL algorithms, though it lacks exact ground-truth quantitative benchmarks and summary tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical exposition, intuitive visualizations, and an unusually thorough appendix detailing all four adapted baselines and hyperparameters.
- Value: ⭐⭐⭐⭐☆ Provides a principled offline exploration prior for offline-to-online RL and a reusable trajectory-max bonus formulation for avoiding intrinsic-reward trapping.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)
- [\[ICML 2025\] Automatic Reward Shaping from Confounded Offline Data](../../ICML2025/reinforcement_learning/automatic_reward_shaping_from_confounded_offline_data.md)
- [\[ICML 2025\] Leveraging Skills from Unlabeled Prior Data for Efficient Online Exploration](../../ICML2025/reinforcement_learning/leveraging_skills_from_unlabeled_prior_data_for_efficient_online_exploration.md)
- [\[ICML 2026\] Trajectory-Level Data Augmentation for Offline Reinforcement Learning](../../ICML2026/reinforcement_learning/trajectory-level_data_augmentation_for_offline_reinforcement_learning.md)
- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)

</div>

<!-- RELATED:END -->
