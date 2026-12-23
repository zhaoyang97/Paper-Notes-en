---
title: >-
  [Paper Note] Mastering Atari 2600 Games With Discovered Options
description: >-
  [ICLR 2027][Reinforcement Learning][Option Discovery] Wayfarer couples online agent-centric Laplacian representation learning, multi-head eigenoption discovery, and option-augmented IQN-Rainbow control to achieve SOTA single-stream performance on the Atari 2600 challenging set.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Option Discovery
  - Laplacian Representation
  - Hierarchical RL
  - Atari 2600
date: 2026-12-19
content_hash: fb10ed18c004f692
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/mastering_atari_2600_games_with_discovered_options/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/mastering_atari_2600_games_with_discovered_options/) for clean math rendering, diagrams, and cross-venue search.

# Mastering Atari 2600 Games With Discovered Options

**Conference**: ICLR 2027  
**arXiv**: [2610.03604](https://arxiv.org/abs/2610.03604)  
**OpenReview**: [https://openreview.net/forum?id=MUlcXzyThE](https://openreview.net/forum?id=MUlcXzyThE)  
**Area**: Reinforcement Learning  
**Keywords**: Option Discovery, Laplacian Representation Learning, Hierarchical RL, Sparse-Reward Exploration, Atari 2600  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/mastering_atari_2600_games_with_discovered_options/](https://en.papernotes.org/ICLR2027/reinforcement_learning/mastering_atari_2600_games_with_discovered_options/)  

## TL;DR
Wayfarer is a domain-agnostic, single-stream online deep RL agent that couples agent-centric Laplacian representation learning, parallel eigenoption discovery, and option-value control in one closed loop, setting a new single-stream model-free state of the art on the Atari 2600 challenging set with major gains on Montezuma's Revenge and Private Eye.

## Background & Motivation
Temporal abstractions formalized as options have long promised three simultaneous benefits in reinforcement learning (RL): coherent exploration that replaces single-step dithering, faster temporal credit assignment over fewer high-level decisions, and zero-shot skill generalization to unseen states. Yet in high-dimensional pixel domains, general option-discovery methods that deliver on these promises from raw experience remain elusive. Approaches grounded in task rewards (such as Option-Critic and FeUdal Networks) stall whenever extrinsic rewards are sparse, whereas methods built around designer-specified subgoals (such as h-DQN) hard-code what ought to be discovered and sacrifice generality.

Deriving eigenoptions from the Laplacian representation of the environment's transition graph offers a reward-free alternative, because the smoothest eigenfunctions capture large-scale topological structure and naturally highlight bottleneck transitions between weakly connected regions. Prior Laplacian option methods, however, suffer from two structural gaps. First, they typically demonstrate exploration, credit assignment, or transfer in isolation and rely on offline pre-collected datasets—implicitly assuming the very state coverage that good exploration is meant to produce—while online exceptions like Deep Covering Eigenoptions (DCEO) restrict options to random exploration without learning their task values. Second, running Laplacian discovery online from raw pixels introduces an exogenous distractor trap (slowly varying uncontrollable elements such as timers or background traffic hijack the smoothest eigenfunctions) alongside severe non-stationarity as both the replay distribution and option policies continuously drift.

Wayfarer closes this gap by coupling representation learning, skill acquisition, and extrinsic control inside a single online, off-policy loop from one stream of experience, filtering out uncontrollable variation while smoothly consolidating evolving skills into primitive control. **Core idea: jointly train an agent-centric Laplacian representation network regularized by multi-step inverse dynamics, a unified multi-head skill network driven by eigenfunction differences, and an IQN-Rainbow main network over primitive actions and options that distills frontier option trajectories into fine-grained primitive policies via fixed $n$-step replay updates.**

## Method

### Overall Architecture
Wayfarer consists of three disjoint neural networks—an agent-centric Laplacian representation network, a unified skill network, and an option-augmented main network—all trained off-policy in the same update step from a shared experience replay buffer $\mathcal{D}$. At each decision point without an active option, the main network chooses from the augmented option set $\mathcal{O} = \mathcal{A} \cup \{o_1, \dots, o_K\}$; choosing an option delegates primitive action selection to the corresponding skill head until it terminates stochastically with fixed probability $P_{\mathrm{term}}$. Together they close the representation-driven option discovery (ROD) cycle: the main network's choices expand the agent's experience, that experience refines the controllable spectral representation, the updated eigenfunctions reshape intrinsic rewards for the skill network, and the improved options empower the main network to push further into unexplored regions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    ENV["Single-Stream Environment<br/>Pixel Observations & Task Rewards"] --> BUF["Shared Replay Buffer D"]
    BUF --> REP["Agent-Centric Laplacian Representation<br/>Inverse Dynamics + Stabilized ALLO"]
    REP -->|Eigenfunction-Difference Intrinsic Rewards| SKILL["Unified Multi-Head Eigenoption Learning<br/>Shared Encoder + K IQN Skill Heads"]
    BUF --> SKILL
    BUF --> MAIN["Option-Augmented Control & Distillation<br/>Main IQN-Rainbow Network"]
    SKILL -->|K Option Policies| MAIN
    MAIN -->|Execute Selected Option<br/>or Primitive Action| ENV
```

### Key Designs

**1. Agent-Centric Laplacian Representation: Filtering Exogenous Distractors and Stabilizing Online Spectral Learning**

Learning Laplacian eigenfunctions directly from raw Atari frames is vulnerable to slowly moving exogenous features—such as passing cars in Freeway or a countdown timer—that change predictably regardless of what the agent does, yielding useless option rewards. Wayfarer avoids this by sharing a convolutional encoder $\psi$ between two heads: a Laplacian head $\phi$ predicting $d$ eigenfunctions and a multi-step inverse-dynamics head $\chi$ that concatenates features from two observations separated by $\Delta$ steps (sampled geometrically via $P(\Delta) \propto \gamma_{\mathrm{rep}}^{\Delta - 1}$) to predict the initial action $a_t$. Minimizing the inverse-dynamics cross-entropy loss biases the shared encoder toward endogenous, control-relevant state factors while leaving the main network's separate encoder free to still observe exogenous cues like timers or traffic for extrinsic decision making.

To approximate the Laplacian eigenfunctions without arbitrary basis rotations, Wayfarer optimizes the Augmented Lagrangian Laplacian Objective (ALLO), whose asymmetric stop-gradient orthonormality constraints make the true eigenfunctions the unique stable equilibrium. Because online exploration continuously exposes novel observations that can trigger large feature outputs and constraint violations, Wayfarer stabilizes ALLO with two targeted modifications: keeping the quadratic barrier coefficient $b$ fixed rather than growing it, and passing the Laplacian outputs through a symmetric log transformation to compress extreme values. The joint representation objective is:

$$\max_{\bm{\beta}}\;\min_{\psi,\,\phi,\,\chi}\;\mathcal{L}_{\mathrm{lap}}(\psi,\phi;\bm{\beta},b) + w_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{inv}}(\psi,\chi)$$

where only the shared encoder $\psi$ receives gradients from both terms.

**2. Unified Multi-Head Eigenoption Learning: Parallel Skill Evolution From Telescoping Intrinsic Rewards**

Discarding the constant first eigenfunction $u_1$, each remaining eigenfunction $u_i$ ($i \in \{2,\dots,d\}$) defines two opposite-direction intrinsic rewards—one rewarding increases in $u_i$ and the other rewarding decreases—producing $K = 2(d-1)$ eigenoptions in total. To align with the main network's $n$-step horizon, each option's intrinsic return over $n$ steps is computed directly as the endpoint eigenfunction difference:

$$r^{i+}(x_t, x_{t+n}) := u_i(x_{t+n}) - u_i(x_t), \qquad r^{i-}(x_t, x_{t+n}) := -\big(u_i(x_{t+n}) - u_i(x_t)\big)$$

Because intermediate one-step differences telescope, this equals the undiscounted $n$-step sum of eigenfunction changes. Intrinsic rewards are recomputed on the fly using the latest representation network so option policies continually adapt to the expanding frontier. Rather than maintaining $K$ separate networks, the skill network pairs one shared convolutional encoder with $K$ IQN action-value heads, updating all heads synchronously on uniformly sampled replay batches with $n$-step Q-learning and averaging their gradients into the shared encoder.

**3. Option-Augmented Control & Distillation: Handling Non-Stationary Option Values With Fixed $n$-Step Replay**

The main network combines Rainbow components (Double Q-learning, prioritized experience replay, dueling streams, $n$-step returns, and NoisyNet layers) with Implicit Quantile Networks (IQN) to estimate return distributions over both primitive actions and options $\mathcal{O}$. Instead of reward clipping, targets are transformed through $h(z) = \operatorname{sign}(z)(\sqrt{|z|+1}-1) + \varepsilon z$ and inverted back before computing the risk-neutral expectation across $N_{\mathrm{sel}}$ sampled quantiles. NoisyNet layers provide local state-dependent exploration while options provide temporally extended exploration, avoiding the forced long-horizon commitments of $\epsilon$-greedy schedules.

Because the representation and option policies evolve throughout online training, an option that once reached a rewarding state may later drift. Wayfarer resolves this non-stationarity without complex variable-length SMDP updates through a simple replay-distillation rule: when the main network initiates an option, the replay transition records that option; on every subsequent step while the option executes, the buffer records the primitive action actually emitted by the skill network. Both option initiations and primitive actions are then updated with the exact same fixed $n$-step bootstrapped target regardless of whether the option has terminated. Empirically, this encourages the agent to invoke options heavily when entering unfamiliar rooms to sketch out a coarse policy, and then distill those trajectories via replay planning into a sharper, more reliable policy over primitive actions.

### Loss & Training
All three networks perform one gradient step every 4 environment steps using Adam with global gradient-norm clipping at 30. The main network samples batches of size $B=32$ from proportional PER ($\alpha=0.2$, $\beta_{\mathrm{PER}}: 0.4 \to 1.0$) and minimizes the quantile-Huber loss ($\kappa=1$) with $n=3$, $\gamma=0.99$, $N=N'=64$, $N_{\mathrm{sel}}=32$, and a target sync every 10,000 environment steps. The skill network updates $K=10$ heads ($d=6$ eigenfunctions, $P_{\mathrm{term}}=0.2$ for expected duration 5) from uniform replay with $B=32$ and $n=3$. The representation network uses batch size $B_{\mathrm{rep}}=512$, $w_{\mathrm{aux}}=1.0$, $\gamma_{\mathrm{rep}}=0.9$, ALLO dual initialization $\bm{\beta}_0=-2.0$, fixed barrier $b=0.5$, and a decaying learning rate ($3\times 10^{-4} \to 3\times 10^{-5}$), while main and skill IQN step sizes stay at $5\times 10^{-5}$. A single hyperparameter configuration is used across all 10 games over 200M frames ($5\times 10^7$ environment steps) with replay capacity $10^6$.

## Key Experimental Results

### Main Results
Wayfarer is evaluated on the 10-game Atari 2600 challenging set in ALE under the strict protocol (sticky actions, full 18-action set, no life information) for 200M frames across 5 seeds per game (4–6 published seeds for DreamerV3), measuring mean episodic return over the final 10% of training. In aggregate human-normalized scores (HNS), Wayfarer achieves **Mean 0.54, IQM 0.65, and Median 0.69**, substantially outperforming single-stream model-free baselines (Rainbow, IQN) and matching parallel, model-based DreamerV3; when evaluated by full-training AUC, Wayfarer matches or exceeds DreamerV3 on every aggregate metric. The table below reports per-game IQM returns across seeds (Table 3):

| Game | Human | DQN | Rainbow | IQN | DreamerV3 | Wayfarer (Ours) |
|------|-------|-----|---------|-----|-----------|-----------------|
| Montezuma's Revenge | 4753.3 | 0.0 | 0.0 | 0.0 | 1998.2 | **4326.7** (Median 5107.9) |
| Private Eye | 69571.3 | 119.4 | 100.0 | 171.2 | 28538.7 | **38749.9** (Median 40468.4) |
| Venture | 1187.5 | 48.4 | 0.0 | 471.8 | 0.0 | **1622.5** (Median 1625.2) |
| Beam Rider | 16926.5 | 6059.9 | 17023.1 | 18890.5 | **34681.6** | 5086.0 |
| Freeway | 29.6 | 27.9 | **34.0** | 33.6 | 33.5 | 33.7 |
| Pong | 14.6 | 17.1 | **21.0** | 20.6 | 20.5 | 20.2 |
| Surround | 6.5 | -9.4 | 9.0 | 5.4 | **9.5** | 6.6 |
| Solaris | 12326.7 | 1753.6 | 2091.4 | 1931.6 | **5858.7** | 1933.6 |
| Pitfall! | 6463.7 | -245.6 | **0.0** | -41.7 | -0.1 | -2.9 |
| Skiing | -4336.9 | -18060.3 | **-14708.0** | -15905.6 | -29957.3 | -29723.9 |

Notably, the DQN Zoo baselines (DQN, Rainbow, IQN) use more favourable settings (minimal action sets, no sticky actions, and life signals), making Wayfarer's advantage even stronger. Furthermore, in Appendix I, adding Normalize-and-Project (NaP) to keep effective step sizes constant in LayerNorm layers pushes Wayfarer's mean episodic return on Montezuma's Revenge past **7,000** within 200M frames.

### Ablation Study
Ablations are run across all 10 games for 100M frames with 3 seeds per configuration (reported via bootstrapped CI aggregate plots in Figure 7 and per-game curves in Figure 15):

| Config | Relative Performance (100M frames) | Note |
|--------|------------------------------------|------|
| Wayfarer (Full) | Best overall (baseline) | Full three-network loop: options + inverse dynamics + option values + NoisyNet |
| w/o options | $2.51\times$ lower Median, $1.44\times$ lower IQM, $1.21\times$ lower Mean | Options removed (NoisyNet scale retuned); confirms options drive the main gains over IQN-Rainbow |
| w/o agent-centric | Clearly below full model in aggregate | Drops multi-step inverse dynamics; Freeway attribution shows the smoothest eigenfunction collapses onto uncontrollable cars instead of agent position |
| w/o option values (DCEO-style) | Competitive on hardest exploration games, worse overall | Uses options only inside $\epsilon$-greedy exploration with primitive-only main Q-values, confirming credit-assignment gains from option values |
| w/o noisy networks | Worse overall than full model | Replaces NoisyNet with linear $\epsilon$-greedy ($1.0 \to 0.01$ over 4M frames) while keeping option values; can force unnecessary long-horizon option execution |

### Key Findings
- **Options drive the largest gains and deliver all three promises at once**: At 100M frames, discovered options improve Median HNS by $2.51\times$, IQM by $1.44\times$, and Mean by $1.21\times$. Qualitative rollouts show a single Private Eye option reaching the gun milestone at just 6% of training (roughly 600 sequential primitive decisions), and Pitfall! options learning to cross deadly puddles, jump holes, and traverse underground passages by 20% of training.
- **Frontier option usage followed by primitive distillation**: Empirical option-selection rate (EOSR, uniform baseline $10/28 \approx 0.36$) heatmaps in Montezuma's Revenge show strong preference for options immediately upon entering a newly discovered room, which gradually shifts back to primitive actions as the room becomes familiar; in Room 1, options stitch together a path to the key in a handful of decisions versus roughly 70 primitive steps.
- **Zero-shot skill transfer and bottleneck sensitivity**: Two options taken from a 0.4% checkpoint—when the agent has only ever seen Room 1—transfer without further learning to unseen rooms in Montezuma's Revenge (Option #9 moves right and descends ladders; Option #8 moves left using ropes and rope-like poles while avoiding lethal skulls). Basis-invariant feature attribution confirms that learned eigenfunctions focus on progress-gating bottlenecks such as keys, doors, skulls, laser gates, and HUD changes.
- **Task-dependent trade-offs**: Wayfarer excels on long-horizon exploration and strategic navigation games (Montezuma's Revenge, Private Eye, Venture), but trails Rainbow/IQN and DreamerV3 on fast-reflex arcade shooting (Beam Rider) and extreme delayed-penalty tasks (Skiing), and like all single-stream agents has yet to score positively in Pitfall!.

## Highlights & Insights
- **Simple non-stationary option-value learning via replay distillation**: Instead of brittle SMDP variable-length updates or two-phase pretraining, logging the option at initiation and primitive actions during execution under a uniform fixed $n$-step target lets the agent exploit evolving options as exploration scaffolding while continuously distilling their discoveries into primitive control.
- **Clean fixes for online visual spectral representation learning**: Pairing multi-step inverse dynamics with a fixed-barrier, symmetric-log-stabilized ALLO objective directly resolves the two classic failure modes of online pixel Laplacian learning—exogenous distractors and distribution-shift gradient explosions—and is backed by clear feature-attribution diagnostics.
- **Transferable modular blueprint**: Decoupling controllable spectral representation learning, shared-encoder multi-head skill acquisition, and option-augmented distributional control around a single replay buffer requires zero Atari-specific priors and naturally transfers to visual robot navigation, open-world games (e.g., Crafter or Minecraft), and long-horizon embodied exploration.

## Limitations & Future Work
- **No long-term memory beyond frame stacking**: Relying solely on stacked frames limits performance under strong partial observability and ultra-long delayed rewards (such as Pitfall!, Solaris, and Skiing); integrating recurrent or sequence memory is explicitly noted as a key next step.
- **Plasticity loss during continual exploration**: As diagnosed in Appendix I, growing LayerNorm weight norms implicitly decay the effective step size and cause early plateaus in continual-exploration games; while NaP pushes Montezuma's Revenge past 7,000, it has not yet been integrated and benchmarked across the full suite.
- **Negative transfer on reflex games and fixed termination**: Wayfarer underperforms IQN and Rainbow substantially on Beam Rider (5086.0 vs. 18890.5 and 17023.1), suggesting that an expanded option set with a fixed geometric termination probability ($P_{\mathrm{term}}=0.2$) can add decision overhead when fine-grained reactive control suffices; state-dependent termination and non-stationary Laplacian objectives like AGDO are promising improvements.
- **Benchmark scope and ablation reporting**: Main evaluations cover the 10-game challenging subset rather than the full Atari-57 suite, leaving overall trade-offs on dense-reward games less clear; additionally, 100M-frame ablation aggregates are presented primarily via plots rather than complete numerical tables.

## Related Work & Insights
- **vs Deep Covering Eigenoptions (DCEO, Klissarov & Machado 2023)**: Both instantiate the online pixel ROD cycle, but DCEO uses GGDO and C51 and only invokes options randomly during $\epsilon$-greedy exploration without learning option values; Wayfarer introduces inverse-dynamics-regularized ALLO, a unified multi-head skill network, and IQN-Rainbow option-value learning with primitive distillation, outperforming the DCEO-style ablation overall.
- **vs Hierarchical Novel Eigen Options (HNEO, Vijayan et al. 2026) & NEO**: NEO/HNEO bias the Laplacian toward visitation-count novelty and use SMDP updates, with HNEO relying on PQN and many parallel environment instances; Wayfarer learns from a single stream, regularizes toward agent-centric controllability rather than novelty counts, and replaces SMDP updates with fixed $n$-step replay distillation.
- **vs METRA / Contrastive Successor Features (CSF)**: Unsupervised skill methods like METRA and CSF separate reward-free skill pretraining from downstream hierarchical controller training; Wayfarer merges both into one online loop so task-driven behaviour shapes the state distribution from which representations and options are learned.
- **vs Option-Critic / FeUdal Networks (FuN) / h-DQN**: Option-Critic and FuN rely on extrinsic task rewards to shape options or manager goals and therefore struggle under sparse rewards, while h-DQN requires handcrafted subgoals; Wayfarer derives options purely from controllable environment structure before informative task rewards ever appear.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First single-stream online deep RL agent to unify agent-centric Laplacian representation learning, parallel eigenoption discovery, and option-value distillation from raw pixels while simultaneously realizing exploration, credit assignment, and generalization gains.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong 200M-frame multi-seed evaluation on the Atari challenging set with a single hyperparameter configuration, solid ablations, EOSR diagnostics, zero-shot room transfer, and feature attribution; full Atari-57 results and systematic NaP evaluation would make it even more complete.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, well-motivated design choices, and compelling qualitative visualizations across Pitfall!, Private Eye, Montezuma's Revenge, and Freeway.
- Value: ⭐⭐⭐⭐⭐ A landmark empirical milestone for online hierarchical RL and option discovery, offering clean, reusable mechanisms for agent-centric spectral learning and replay-based option distillation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Normal-Form Correlation in Markov Games](normal-form_correlation_in_markov_games.md)
- [\[ICLR 2027\] Independent Reinforcement Learning in Discounted Markov Games](independent_reinforcement_learning_in_discounted_markov_games.md)
- [\[ICLR 2027\] Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games](solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto.md)
- [\[ICLR 2026\] LongWriter-Zero: Mastering Ultra-Long Text Generation via Reinforcement Learning](../../ICLR2026/reinforcement_learning/longwriter-zero_mastering_ultra-long_text_generation_via_reinforcement_learning.md)
- [\[ICML 2025\] Mastering Massive Multi-Task Reinforcement Learning via Mixture-of-Expert Decision Transformer](../../ICML2025/reinforcement_learning/mastering_massive_multi-task_reinforcement_learning_via_mixture-of-expert_decisi.md)

</div>

<!-- RELATED:END -->
