---
title: >-
  [Paper Note] Rethinking GFlowNet Training: Negative Reinforce Dynamics
description: >-
  [ICLR 2027][Reinforcement Learning][GFlowNet] Derives Negative Reinforce Dynamics (NRD) by tying an adversarial GFlowNet-sampler game into a single-policy sign-selective score update, accelerating distribution matching and sparse-reward discovery with zero extra parameters.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - GFlowNet
  - Trajectory Balance
  - Adaptive Exploration
date: 2026-12-19
content_hash: 79c692afe510cbeb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/rethinking_gflownet_training_negative_reinforce_dynamics/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/rethinking_gflownet_training_negative_reinforce_dynamics/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking GFlowNet Training: Negative Reinforce Dynamics

**Conference**: ICLR 2027  
**arXiv**: [2610.38994](https://arxiv.org/abs/2610.38994)  
**OpenReview**: [https://openreview.net/forum?id=srUgGtPvXf](https://openreview.net/forum?id=srUgGtPvXf)  
**Area**: Reinforcement Learning  
**Keywords**: GFlowNet, Trajectory Balance, Adaptive Exploration, Adversarial Game, Negative Reinforce Dynamics  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/rethinking_gflownet_training_negative_reinforce_dynamics/](https://en.papernotes.org/ICLR2027/reinforcement_learning/rethinking_gflownet_training_negative_reinforce_dynamics/)  

## TL;DR
This paper reveals that the score term in the full gradient of the expected Trajectory Balance loss drives anti-exploratory error avoidance, and by tying an adversarial GFlowNet-sampler game into a single policy, introduces Negative Reinforce Dynamics (NRD)—a sign-selective score correction on negative-residual (under-allocated) trajectories that substantially accelerates distribution matching and sparse-reward discovery with no auxiliary networks or extra hyperparameters.

## Background & Motivation
Generative Flow Networks (GFlowNets) learn stochastic forward policies over directed acyclic state graphs to sample discrete structured objects with probability proportional to a nonnegative reward, with applications spanning biological sequence design, Bayesian structure learning, and LLM post-training. Standard GFlowNet training minimizes the expected squared Trajectory Balance (TB) log-residual loss under a sampling distribution. Because balance violations can only be corrected on trajectories actually visited during training, poorly explored regions remain uncorrected under finite budgets. Practitioners therefore rely on $\varepsilon$-greedy noise or explicitly train auxiliary exploration models—such as ACE's adversarial sampler, SA-GFN's novelty-seeking sibling policy, or Adaptive Teacher's discrepancy-driven teacher—to steer sampling toward unresolved high-error regions.

Beneath these workarounds lies a fundamental optimization tension. Although the sampling distribution adapts alongside the policy parameters during training, standard TB updates rely on a semi-gradient that treats the sampling distribution as fixed at every step, discarding how parameter changes reshape future observations. Differentiating through the adaptive sampler via the score-function identity exposes an additional score term; yet under ordinary minimization, this term lowers the expected loss by shifting probability mass away from high-error regions, reducing the surrogate objective without correcting global balance violations. Meanwhile, decoupling exploration into a separate auxiliary sampler avoids error avoidance but doubles policy-training overhead and introduces extra hyperparameters such as allocation thresholds and intrinsic reward weights.

This paper revisits the discarded score term from a game-theoretic perspective: viewing the single-policy full gradient as the parameter-tied version of a cooperative min-min game between the GFlowNet and a decoupled sampler immediately suggests replacing cooperation with an adversarial min-max game—where the sampler seeks high-error trajectories—and tying the two players' weights back into one policy. Crucially, blindly reversing the score term fails because the squared loss erases residual direction and amplifies over-allocated trajectories. **Core idea: introduce Negative Reinforce Dynamics (NRD), which augments the standard TB semi-gradient update with a detached, sign-selective score correction applied solely to negative-residual (under-allocated) trajectories, achieving adaptive single-policy exploration with zero extra parameters and zero new hyperparameters.**

## Method

### Overall Architecture
NRD is constructed through a four-step progression: decomposing the expected-loss gradient, mapping it to a two-player GFlowNet-sampler game, gating the adversarial sampler by residual sign, and tying the parameters back into a single policy. At training time, no auxiliary sampler is maintained: each step samples a batch of complete trajectories from the current policy $Q_\theta$, evaluates the TB log-residual and squared loss, applies the standard TB semi-gradient to correct balance errors, and adds a score-function reinforcement term exclusively for negative-residual (under-allocated) trajectories to form the combined single-policy update.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sample trajectories τ → x from current policy Q_θ"] --> B["Expected-Loss Gradient Decomposition & Two-Player Mapping<br/>Separate semi-gradient error correction from score-term sampling shift"]
    B --> C["Negative-Residual Gated Adversarial Sampling<br/>Apply positive score pressure only to under-allocated trajectories (δ_θ < 0)"]
    C --> D["Parameter-Tied Single-Policy Update (NRD)<br/>TB semi-gradient + negative-residual score correction"]
    D --> E["Update forward policy P_F, backward policy P_B, and normalizer Z"]
```

### Key Designs

**1. Expected-Loss Gradient Decomposition & Two-Player Mapping: Turning the score term into an exploratory bridge**

Standard GFlowNet training minimizes the expected TB loss $\mathbb{E}_{\tau \sim Q_\theta}[L_\theta(\tau)]$, where the log-ratio residual is $\delta_\theta(\tau) = \log \frac{Z_\theta P_F^\theta(\tau)}{R(x)P_B^\theta(\tau \mid x)}$ and $L_\theta(\tau) = \delta_\theta(\tau)^2$. Applying the score-function identity yields two distinct mechanisms:

$$\nabla_\theta \mathbb{E}_{\tau \sim Q_\theta}[L_\theta(\tau)] = \underbrace{\mathbb{E}_{Q_\theta}[\nabla_\theta L_\theta(\tau)]}_{\text{semi-gradient (error correction)}} + \underbrace{\mathbb{E}_{Q_\theta}[L_\theta(\tau)\nabla_\theta \log Q_\theta(\tau)]}_{\text{score term (sampling shift)}}$$

The semi-gradient shrinks residuals on observed trajectories (and in the strictly on-policy setting equals twice the gradient of the reverse KL divergence between the forward trajectory distribution and the target trajectory distribution). Under ordinary minimization, however, the score term moves probability mass away from high-loss regions, achieving error avoidance rather than error correction. The authors show that decoupling the GFlowNet parameters $\theta$ and sampler parameters $\phi$ in a cooperative min-min game $\min_{\theta,\phi}\mathbb{E}_{\tau \sim Q_\phi}[L_\theta(\tau)]$ and then tying $\phi=\theta$ reproduces the exact full gradient. Flipping this into an adversarial min-max game $\min_\theta \max_\phi \mathbb{E}_{\tau \sim Q_\phi}[L_\theta(\tau)]$ makes the sampler actively seek unresolved violations; tying $\phi=\theta$ yields Naive NRD, which adds $+\mathbb{E}_{Q_\theta}[L_\theta(\tau)\nabla_\theta \log Q_\theta(\tau)]$ to the TB semi-gradient descent update.

**2. Negative-Residual Gated Adversarial Sampling: Breaking the over-allocation feedback loop**

Directly tying the adversarial game into Naive NRD breaks consistency because the sampling policy and the evaluated forward policy are now the same object: increasing a trajectory's sampling probability simultaneously increases $P_F^\theta(\tau)$. When a trajectory has a negative residual ($\delta_\theta(\tau) < 0$, meaning $Z_\theta P_F^\theta(\tau) < R(x)P_B^\theta(\tau \mid x)$, or under-allocation), positive score pressure both exposes the under-visited region and moves probability mass toward balance. When a trajectory has a positive residual ($\delta_\theta(\tau) > 0$, over-allocation), the same update pushes an already excessive forward probability even higher, inflating its residual and attracting even more samples in a self-reinforcing loop. Because the squared loss $\delta_\theta(\tau)^2$ discards the sign of $\delta_\theta(\tau)$, Naive NRD admits spurious interior fixed points where Trajectory Balance remains violated (explicitly demonstrated on a two-trajectory instance with $p_1=1/4, p_2=3/4, \delta_1=3, \delta_2=-1$).

To retain error-seeking exploration without triggering over-allocation feedback, the authors isolate the negative-residual loss $L_\theta^-(\tau) = L_\theta(\tau)\mathbf{1}\{\delta_\theta(\tau) < 0\}$. In the modified two-player game, the GFlowNet still minimizes the full TB loss $L_\theta(\tau)$, while the adversarial sampler maximizes only $L_\theta^-(\tau)$. Consequently, under-allocated trajectories receive sampling reinforcement proportional to their squared error, whereas over-allocated trajectories contribute zero score pressure.

**3. Parameter-Tied Single-Policy Update (NRD): Zero-overhead convergence and acceleration guarantees**

Identifying $\phi = \theta$ in the sign-selective two-player dynamics yields Negative Reinforce Dynamics (NRD):

$$\dot{\theta}_{\mathrm{NRD}} = -\mathbb{E}_{Q_\theta}[\nabla_\theta L_\theta(\tau)] + \mathbb{E}_{Q_\theta}[L_\theta^-(\tau)\nabla_\theta \log Q_\theta(\tau)]$$

Theoretically, NRD shares the exact same first-order Jacobian as semi-gradient TB at any balanced solution $\theta^\star$ under arbitrary differentiable parameterizations (since $x \mapsto x^2\mathbf{1}\{x<0\}$ has zero value and zero derivative at the origin), proving that all speedup arises away from equilibrium. In the free-trajectory model with mixture sampler $Q_\varepsilon = (1-\varepsilon)p + \varepsilon\mu$, NRD and TB share the unique interior equilibrium $(p^\star, Z^\star)$, eliminating the spurious fixed points of both the full gradient and Naive NRD. Measuring progress by the log-ratio spread $D(p, p^\star) = \max_i r_i - \min_i r_i$, NRD satisfies the pointwise inequality $\dot{D}_{\mathrm{NRD}} \le \dot{D}_{\mathrm{TB}}$ at every common interior state and converges globally on-policy ($\varepsilon=0$). Moreover, in regular one-dimensional exponential families under on-policy sampling and fast normalization, NRD strictly beats TB in hitting time for every positive Jeffreys divergence threshold ($T_{\mathrm{NRD}}(\epsilon) < T_{\mathrm{TB}}(\epsilon)$), with an unbounded additive advantage $T_{\mathrm{TB}}(\epsilon) - T_{\mathrm{NRD}}(\epsilon) \to \infty$ in the two-trajectory Bernoulli specialization as the initial discrepancy grows.

### Loss & Training
In practice, NRD preserves the TB residual unchanged and requires neither auxiliary models nor new hyperparameters: per mini-batch, $L_\theta^-(\tau)$ is treated as a detached weight (stop-gradient), adding the score correction $+\mathbb{E}[L_\theta^-(\tau)\nabla_\theta \log Q_\theta(\tau)]$ to the standard TB semi-gradient update. Under action-wise $\varepsilon$-greedy exploration $Q_\varepsilon(a \mid s) = (1-\varepsilon)P_F(a \mid s) + \varepsilon U(a \mid s)$, the score term can differentiate either $\log Q_\varepsilon$ or $\log P_F$. For optimization, DiffusionGrid uses AdamW (policy LR $0.005$, normalizer LR $0.05$, weight decay $0.01$, $\varepsilon=0.1$, batch size $1024$); HyperGrid and structured tasks use Muon for matrix parameters and its Adam branch for non-matrix parameters (10% linear warmup + cosine decay from $0.01$ to $0.0001$, constant Adam LR $0.1$ for $\log Z$); peptide design uses AdamW (policy LR $0.05$, normalizer LR $0.1$, $\varepsilon=0.3$, batch size $4096$).

## Key Experimental Results

### Main Results
Experiments span three benchmark suites across four seeds (39–42), matching total GFlowNet policy-update budgets between single-policy and auxiliary-policy methods: (1) multimodal distribution learning on DiffusionGrid (Rings, Moons, 8 Gaussians) and $15\times 15$ HyperGrid, evaluated by estimated terminal Total Variation (Est. TV, lower is better); (2) sparse-reward peptide discovery (19 amino acids, max length 10, $19^{10}\approx 6.1\times 10^{12}$ full-length candidates, counting unique sequences with GRAMPA random-forest oracle probability $\ge 0.95$, geometric mean over 4 seeds); and (3) eight structured combinatorial tasks (Bags, Knapsack128, and autoregressive sequences), measuring the mean log-reward of the top 200 unique objects encountered during training (higher is better).

| Task / Metric | NRD (Ours) | TB | Linex(1) / CB | ACE | SA-GFN | Adaptive Teacher |
|---|---|---|---|---|---|---|
| Rings (Est. TV ↓) | **0.110** | 0.639 | Better than TB, behind NRD (Fig. 6) | Higher than NRD (Fig. 7) | Higher than NRD (Fig. 7) | Higher than NRD (Fig. 7) |
| Peptide Discovery (Unique Qualified ↑) | **11,637** | 111 | 953 / 107 | 2,674 | 81 | 218 |
| Bags18 (Top-200 log-R ↑) | **5.734 ± 0.008** | **5.748 ± 0.038** | — | 5.641 ± 0.049 | **5.726 ± 0.023** | **5.719 ± 0.070** |
| Bags24 (Top-200 log-R ↑) | **5.459 ± 0.020** | **5.468 ± 0.044** | — | 5.260 ± 0.075 | **5.395 ± 0.073** | **5.455 ± 0.077** |
| Knapsack128 (Top-200 log-R ↑) | **3.375 ± 0.093** | **3.219 ± 0.098** | — | **3.235 ± 0.070** | 3.137 ± 0.064 | 3.191 ± 0.081 |
| Binary32 (Top-200 log-R ↑) | 38.897 ± 0.073 | 38.483 ± 0.028 | — | **39.010 ± 0.497** | 38.488 ± 0.016 | **39.306 ± 0.292** |
| Seq24/V4 (Top-200 log-R ↑) | **31.667 ± 0.107** | 31.248 ± 0.040 | — | **32.105 ± 0.580** | 31.221 ± 0.037 | **31.582 ± 0.045** |
| Seq24/V6 (Top-200 log-R ↑) | **30.244 ± 0.199** | 29.781 ± 0.073 | — | **30.252 ± 0.265** | 29.781 ± 0.049 | **29.968 ± 0.020** |
| Seq32/V4 (Top-200 log-R ↑) | **40.751 ± 0.286** | 39.640 ± 0.048 | — | **42.011 ± 1.117** | 39.626 ± 0.083 | 39.865 ± 0.086 |
| Seq32/V6 (Top-200 log-R ↑) | **38.923 ± 0.577** | 37.504 ± 0.139 | — | **39.997 ± 0.913** | 37.537 ± 0.104 | 37.539 ± 0.130 |

Note: The paper reports Moons, 8 Gaussians, and HyperGrid via learning curves rather than a full numeric table, with Figures 6 and 7 showing NRD achieving the lowest mean final Est. TV on all four panels (overlapping seed variance with SA-GFN on 8 Gaussians). Bold entries in Table 2 indicate means whose $\pm 1$ SD intervals overlap that of the highest mean.

### Ablation Study
Appendix C ablates the score distribution used in the NRD correction under action-wise $\varepsilon$-greedy exploration, comparing exact $\nabla \log Q_\varepsilon$ against $\nabla \log P_F$ via the relative reduction in normalized error-curve area $\Delta_{\mathrm{AUC}} = 100(1 - A_{Q_\varepsilon}/A_{P_F})$ (positive values favor $Q_\varepsilon$; grids use Est. TV while structured tasks use the batch-normalized Flow Consistency in Subgraphs proxy, FCS).

| Environment | Metric | $\varepsilon=0.1$ | $\varepsilon=0.3$ | $\varepsilon=0.5$ | $\varepsilon=0.8$ | Note |
|---|---|---|---|---|---|---|
| Rings | Est. TV | -11.14% | +2.50% | +3.88% | -22.96% | Moderate noise favors $Q_\varepsilon$; extremes favor $P_F$ |
| Moons | Est. TV | -34.92% | -2.14% | -6.13% | -10.25% | All noise levels favor $P_F$ |
| 8 Gaussians | Est. TV | -13.93% | +14.03% | +31.43% | +3.71% | Clear transient gain for $Q_\varepsilon$ at $\varepsilon \ge 0.3$ |
| HyperGrid | Est. TV | +6.30% | +11.40% | -1.86% | -0.20% | Low-to-moderate noise favors $Q_\varepsilon$ |
| Bags18 / Bags24 | FCS | +1.44% / +0.87% | +5.89% / +8.67% | +14.12% / +10.89% | +20.75% / +15.24% | $Q_\varepsilon$ advantage grows with exploration noise |
| Knapsack128 | FCS | -1.06% | -1.88% | +2.85% | +8.00% | Slightly favors $P_F$ at low $\varepsilon$, $Q_\varepsilon$ at high $\varepsilon$ |
| Binary32 | FCS | +42.26% | +45.50% | +32.66% | +7.60% | Largest transient error reduction across all tasks |
| Seq32/V4 / Seq32/V6 | FCS | +23.08% / +16.71% | +33.09% / +25.06% | +25.95% / +21.83% | +8.60% / +6.41% | Consistently favors $Q_\varepsilon$ across all $\varepsilon$ |

### Key Findings
- **Single-policy exploration matches or outperforms auxiliary samplers**: Across all four distribution-learning tasks, NRD substantially improves over TB, Linex(1), and CB (e.g., cutting Est. TV on Rings from 0.639 to 0.110) and attains the lowest mean final Est. TV against ACE, SA-GFN, and Adaptive Teacher under matched policy-update budgets; wall-time plots in Appendix B confirm that the advantage on Rings and Moons persists across much of the shared wall-clock window.
- **Dramatic sparse-reward discovery gains without universal dominance**: On peptide design, NRD discovers a geometric mean of 11,637 distinct qualifying sequences—approximately $105\times$ TB (111) and $4.35\times$ ACE (2,674)—with tighter multiplicative spread across seeds than ACE. However, ACE still outperforms NRD on one of the four seeds, and ACE or Adaptive Teacher attain higher Top-200 mean log-rewards on several autoregressive sequence benchmarks.
- **Score-distribution choice is task-dependent**: Using exact $\nabla \log Q_\varepsilon$ reduces cumulative FCS error in 30 of 32 structured environment-noise pairs (up to +45.50% on Binary32 at $\varepsilon=0.3$), whereas grid TV results are mixed (only 7/16 favor $Q_\varepsilon$, and Moons favors $P_F$ across all $\varepsilon$), indicating no universal ordering between the two variants.

## Highlights & Insights
- **Reframing a pathological gradient term as a free exploration engine**: Prior GFlowNet training treated the score term in the full expected-loss gradient purely as a failure mode to suppress via stop-gradient. By linking it to a parameter-tied two-player game, this paper shows that flipping its sign with residual gating converts error avoidance into an effective built-in explorer.
- **Pinpointing the directional asymmetry hidden by squared loss**: The transition from Naive NRD to NRD is a single indicator $\mathbf{1}\{\delta_\theta(\tau) < 0\}$, yet it cleanly resolves the asymmetry between under-allocated exploration and over-allocated self-reinforcement—preserving local linearized stability while proving strict global hitting-time acceleration away from equilibrium.
- **Drop-in simplicity with broad transfer potential**: Requiring zero auxiliary networks and zero additional hyperparameters, NRD is trivial to integrate into existing TB pipelines and naturally suggests analogous sign-selective score corrections for other balance losses (e.g., Detailed Balance, SubTB, $f$-TB) or adaptive-sampler variational inference objectives.

## Limitations & Future Work
- **Theory relies on idealized population dynamics**: Fixed-point equivalence, pointwise discrepancy contraction, and hitting-time guarantees are proved under exact-expectation continuous-time flows with free trajectory logits or one-dimensional exponential families under fast normalization, leaving finite-batch stochasticity, neural function approximation, and jointly learned $P_B$ outside the formal guarantees.
- **Specialized auxiliary explorers still lead on some combinatorial reward peaks**: On Binary32 and the four non-binary sequence tasks, Adaptive Teacher or ACE achieve slightly higher Top-200 mean log-rewards (albeit with larger variance), and peptide discovery is evaluated strictly via a computational random-forest screening oracle rather than wet-lab biological validation.
- **Unexplored extensions to other balance losses and large-scale settings**: While the authors note NRD could be paired with other balance losses in principle, only TB is analyzed and evaluated here; extending NRD to SubTB/DB, replay-buffered LLM post-training, and adaptive switching between $\nabla \log Q_\varepsilon$ and $\nabla \log P_F$ remains open future work.

## Related Work & Insights
- **vs Linex(1) / $f$-TB / Contrastive Balance (single-policy loss redesigns)**: These approaches alter the residual penalty shape (e.g., asymmetric zero-avoiding losses) or pair trajectories to cancel $Z$, remaining entirely within the semi-gradient paradigm. NRD keeps the TB semi-gradient intact and injects explicit directional exploration through the policy's own score term, making it orthogonal to loss design.
- **vs ACE / SA-GFN / Adaptive Teacher (auxiliary exploration policies)**: These methods train an additional adversarial sampler, novelty-seeking sibling, or discrepancy-weighted teacher to expose unresolved regions, incurring extra model overhead and tuning hyperparameters. NRD collapses the adversarial two-player formulation into a single parameter-tied policy, retaining much of the adaptive exploration benefit at single-policy cost.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reinterpreting the discarded score term via a parameter-tied adversarial game and resolving its over-allocation loop with negative-residual gating is remarkably clean and original.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers multimodal distribution learning, sparse-reward peptide discovery, eight structured benchmarks, wall-time comparisons, and score-distribution ablations, though non-TB losses and large-scale settings like LLM post-training are not yet tested.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear progression from intuition and two-trajectory counterexamples to formal proofs, with candid and transparent reporting of statistical protocols and caveats.
- Value: ⭐⭐⭐⭐⭐ Zero extra parameters, zero new hyperparameters, and a minimal code change make NRD immediately practical for GFlowNet training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Beyond the Proxy: Trajectory-Distilled Guidance for Offline GFlowNet Training](../../ICML2026/reinforcement_learning/beyond_the_proxy_trajectory-distilled_guidance_for_offline_gflownet_training.md)
- [\[ICLR 2027\] Defeating the Training-Inference Mismatch via FP16](defeating_the_training-inference_mismatch_via_fp16.md)
- [\[ICLR 2027\] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control](bilinear_world_models_learning_representations_with_structured_dynamics_for_effi.md)
- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)
- [\[ICLR 2027\] Hierarchical Cooperative GFlowNets](hierarchical_cooperative_gflownets.md)

</div>

<!-- RELATED:END -->
