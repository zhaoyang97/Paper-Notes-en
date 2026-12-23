---
title: >-
  [Paper Note] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL
description: >-
  [ICLR 2027][Reinforcement Learning][Contrastive RL] Extends contrastive reinforcement learning to condition on H-step action chunks, improving offline OGBench manipulation by +31.7% and online JaxGCRL by +93.1% by increasing critic mutual information about future goals.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Contrastive RL
  - Action Chunking
  - Representation Learning
date: 2026-12-19
content_hash: 4ae0fb2c6d227658
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast/) for clean math rendering, diagrams, and cross-venue search.

# Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL

**Conference**: ICLR 2027  
**arXiv**: [2608.30640](https://arxiv.org/abs/2608.30640)  
**OpenReview**: [https://openreview.net/forum?id=hR6UurFESW](https://openreview.net/forum?id=hR6UurFESW)  
**Code**: [https://github.com/M-Korniak/action-chunked-contrastive-rl](https://github.com/M-Korniak/action-chunked-contrastive-rl)  
**Area**: Reinforcement Learning  
**Keywords**: contrastive reinforcement learning, action chunking, representation learning, goal-conditioned reinforcement learning, self-supervised reinforcement learning  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast/](https://en.papernotes.org/ICLR2027/reinforcement_learning/three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast/)  

## TL;DR
This paper extends contrastive reinforcement learning (CRL) so the critic and actor operate over $H$-step action chunks (default $H=3$) rather than single atomic actions, yielding +31.7% average gains on offline OGBench manipulation and +93.1% on online JaxGCRL benchmarks while demonstrating that action chunks directly improve critic representations by carrying more mutual information about future goals.

## Background & Motivation
Self-supervised reinforcement learning enables agents to acquire diverse behaviors from unlabeled trajectories without reward engineering. Contrastive reinforcement learning (CRL) is a prototypical example: it frames goal-conditioned value estimation as a contrastive classification problem asking whether a candidate goal will be visited in the future after taking an action from the current state. Standard CRL, however, operates exclusively at the granularity of single atomic actions. In continuous control or noisy suboptimal datasets, an isolated one-step action carries very little signal about long-horizon future outcomes, leaving the critic to rely mostly on state information rather than action-conditioned intent.

Action chunking (AC)—modeling sequences of $H$ consecutive actions—has recently delivered major gains in imitation learning and temporal-difference (TD) RL. Prior work attributes these improvements to three mechanisms: capturing non-Markovian demonstrations, propagating unbiased multi-step returns, and enabling temporally extended exploration or execution. Yet CRL is a Monte Carlo contrastive method without TD bootstrapping, and offline benchmarks involve no online exploration, leaving open whether action chunking helps CRL and whether a distinct mechanism underlies its effect.

This paper systematically evaluates action-chunked CRL across offline and online benchmarks and designs diagnostic experiments that strip away the three conventional explanations. **Core idea: condition the CRL critic and actor on an $H$-step action chunk (CRL + AC), leveraging the higher mutual information that action sequences carry about future goals to directly sharpen critic representations, with gains that compound with network depth and intensify on noisy data.**

## Method

### Overall Architecture
CRL + AC requires minimal changes to standard CRL: trajectories are stored in the replay buffer identically, and only at sampling time are $H$ consecutive actions concatenated into a flattened chunk $a_{1:H} \in \mathcal{A}^H$, paired with a future positive goal $g^+$ sampled geometrically along the same trajectory (independently of $H$). The state-action and goal encoders train under the standard contrastive objective, an extraction-agnostic actor outputs full action chunks to maximize the critic score, and test-time control supports configurable replanning intervals $H_{\text{exec}} \le H$ as well as Decoupled Q-Chunking (DQC) distillation for very long horizons.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Replay Buffer Sampling<br/>State s, H-step action chunk, geometric future goal"] --> B["Action-Chunked Contrastive Critic<br/>Encode state-chunk and goal for contrastive scoring"]
    B --> C["Extraction-Agnostic Chunk Policy<br/>Actor outputs H-step chunk maximizing critic score"]
    C --> D["Configurable Replanning & DQC Horizon Decoupling<br/>Execute H_exec steps or distill to shorter critic"]
    D --> E["Environment Rollout / Offline & Online Evaluation"]
```

### Key Designs

**1. Action-Chunked Contrastive Critic: Enriching state-action representations with multi-step goal information**

In standard CRL, conditioning the state-action encoder on a single action provides weak discriminative signal whenever actions are noisy or only affect distant states over multiple steps. CRL + AC keeps the MLP backbone and goal encoder untouched and simply feeds the flattened $H$-step action chunk into the state-action encoder, defining the critic compatibility score as:

$$f(s, a_{1:H}, g) = \phi(s, a_{1:H})^\top \psi(g)$$

Crucially, positive goals are still sampled geometrically along the entire future trajectory rather than fixed at step $t+H$, preserving the discounted successor measure interpretation of CRL. By the data-processing inequality, conditioning on a chunk can only increase mutual information with the goal, $I(s, a_{1:H}; g) \ge I(s, a; g)$, allowing the critic to separate true future states from negatives more accurately—confirmed empirically by validation categorical accuracy rising monotonically with $H$ up to $H=30$.

**2. Extraction-Agnostic Chunk Policy: Optimizing full action chunks across arbitrary policy extractors**

Because the critic scores entire $H$-step chunks, the actor is modified only at its output layer to predict a flattened chunk $a_{1:H} \in \mathcal{A}^H$, trained with the same policy-improvement objective as standard CRL:

$$\mathcal{L}(\pi) = -\mathbb{E}_{s, g \sim p^\beta(g),\, a_{1:H} \sim \pi(\cdot \mid s, g)}\big[f(s, a_{1:H}, g)\big]$$

Keeping the modification strictly at the critic-input and actor-output interface makes CRL + AC compatible with any policy extraction method. In offline experiments, it pairs directly with a flow-matching actor and Flow Q-Learning (FQL), tuning the behavioral-cloning trade-off $\alpha \in \{1, 3, 10\}$ per environment; in online experiments, it uses a DDPG-style actor with entropy regularization where the target entropy is scaled proportionally to the chunk dimensionality.

**3. Configurable Replanning & DQC Horizon Decoupling: Isolating representation gains and recovering long-chunk performance**

At test time, the agent executes the first $H_{\text{exec}} \le H$ actions of each predicted chunk before requerying the policy, spanning full open-loop execution ($H_{\text{exec}} = H$, the main default) to per-step closed-loop replanning ($H_{\text{exec}} = 1$). More importantly, while critic validation accuracy keeps improving up to $H=30$, direct policy success peaks at $H=5$ and collapses to near zero at $H=30$ and $H=50$ because modeling a high-dimensional long-chunk distribution overwhelms policy extraction.

To diagnose and resolve this bottleneck, the authors apply Decoupled Q-Chunking (DQC), distilling the long-chunk critic into a shorter-horizon state-action encoder $\phi'(s, a_{1:H_\pi})$ via expectile regression while sharing the goal encoder $\psi$ and applying stop-gradient to the teacher critic:

$$\mathcal{L}_\kappa(\phi') = \mathbb{E}\Big[\ell_\kappa\Big(\texttt{sg}\big[\phi(s, a_{1:H})^\top \psi(g)\big] - \phi'(s, a_{1:H_\pi})^\top \texttt{sg}\big[\psi(g)\big]\Big)\Big]$$

This serves two roles: distilling an $H=5$ critic into a single-step critic ($H_\pi = 1, \kappa = 0.95$) removes non-Markovian modeling, multi-step returns, and open-loop execution yet still beats standard CRL, isolating a pure representational gain; distilling $H=30$ and $H=50$ critics into $H_\pi = 5$ ($\kappa = 0.9$) recovers success from ~0% to ~50%, proving that long-chunk collapse is a policy-extraction failure rather than critic degradation.

### Loss & Training
Offline OGBench runs use Sigmoid binary cross-entropy (Sigmoid BCE) contrastive loss with dot-product logits, discount $\gamma = 0.95$ (ablated to outperform $0.99$), batch size 1024, $6 \times 512$ MLPs with LayerNorm, learning rate $3 \times 10^{-4}$, 1M training steps, 10-step flow-matching FQL actors, and 3 seeds per environment. Online JaxGCRL runs use InfoNCE loss with $L_2$ energy (logsumexp penalty 0.1), $\gamma = 0.99$, batch size 256, 512 parallel environments, 2-layer 256-wide networks (64-D representations), 60M environment steps, DDPG-style actors with chunk-scaled target entropy, and 5 seeds. All aggregate metrics and 95% stratified confidence intervals are computed with RLiable.

## Key Experimental Results

### Main Results
Across 21 offline state-based OGBench environments (18 manipulation + 3 AntMaze explore) and 11 online JaxGCRL locomotion and navigation tasks, CRL + AC with a fixed short chunk length ($H=3$, open-loop $H_{\text{exec}}=3$) consistently outperforms standard CRL without sacrificing performance on clean play datasets:

| Benchmark / Task Group | Metric | CRL ($H=1$) | CRL + AC ($H=3$) | Relative Gain / Highlights |
|---|---|---|---|---|
| OGBench Manipulation (18 envs, 90 tasks) | Agg. Success Rate | Baseline | **CRL + AC** | **+31.7%** relative gain |
| OGBench Suboptimal (noisy + explore, 12 envs) | Agg. Success Rate | Baseline | **CRL + AC** | **+69.4%** relative gain |
| Cube (play avg.) | Success Rate (%) | **29 ± 2** | **28 ± 1** | Tied within 95% CI (GCBC 2, GCIQL 28) |
| Cube (noisy avg.) | Success Rate (%) | **24 ± 1** | **26 ± 1** | `cube-double-noisy`: 10±1 → **25±3** |
| Puzzle (play avg.) | Success Rate (%) | **29 ± 4** | **28 ± 4** | Tied within 95% CI (GCIQL 37, GCIVL 9) |
| Puzzle (noisy avg.) | Success Rate (%) | 9 ± 3 | **34 ± 2** | +278% (`puzzle-4x4-noisy`: 1±1 → **42±3**) |
| Scene (avg.) | Success Rate (%) | 24 ± 7 | **44 ± 6** | +83% (`scene-play`: 33±9 → **54±2**; `scene-noisy`: 17±4 → **30±3**) |
| AntMaze (explore avg.) | Success Rate (%) | **8 ± 2** | **9 ± 4** | `antmaze-teleport-explore`: 19±3 → **25±3** |
| JaxGCRL Online Locomotion & Nav (11 envs, 5 seeds) | Success Rate / Time-at-Goal | Baseline | **CRL + AC** | Success **+93.1%**; Time-at-Goal **+111.2%** |

### Ablation Study

| Ablation / Diagnostic | Config | Key Result | Takeaway |
|---|---|---|---|
| Critic Information (`cube-single-noisy`, $\sigma=1.0$, $H_{\text{exec}}=1$) | $H=0$ (state-only) / $H=1$ / $H=30$ / $H=50$ | Val categorical accuracy over $H=0$ (~57%): $H=1$ +4.5 pp, $H=30$ peak **+9.5 pp**, $H=50$ drops (overfitting) | Chunking nearly doubles action-driven goal discrimination |
| Long-Chunk Collapse (same env, $H_{\text{exec}}=1$) | $H=5$ / $H=30, 50$ direct / $H=30, 50$ + DQC ($H_\pi=5$) | Success: $H=5$ peaks at **~72%**; $H=30, 50$ direct **~0%**; DQC recovers **~50%** | Collapse stems from policy extraction, not critic quality |
| Representational Isolation (3 noisy offline datasets) | $H=5$ critic → DQC single-step policy ($H_\pi=1$) | Beats standard CRL throughout training by **~30%–100%** | Critic representation gains survive without any standard AC mechanism |
| Network Depth Scaling (Humanoid, Ant Hardest Maze) | Depths $\{2, 4, 8, 16\}$, CRL vs CRL + AC ($H=3$) | Matches or beats CRL at every depth; **2-layer** CRL + AC matches **16-layer** CRL on Ant Hardest Maze | Compounds with depth scaling; 8x depth compute savings |
| Replanning Interval ($H=3$) | Open-loop ($H_{\text{exec}}=3$) vs Replan ($H_{\text{exec}}=1$) | Offline OGBench comparable (~+30% vs +32%); Online JaxGCRL drops below standard CRL | Offline gains do not rely on open-loop; online is entangled with it |
| Noise Sweep (`cube-single-noisy`, `puzzle-3x3-noisy`) | Expert action noise $\sigma$ swept, $H \in \{3, 5\}$ | Consistent gains for $\sigma \ge 0.3$, reaching **+100%** relative gain at highest noise | Higher action noise amplifies the value of multi-step chunks |
| Other Self-Supervised RL (`cube-single-play-v0`) | TD-JEPA + AC ($H=3$) / Forward-Backward + AC ($H=3$) | Success improves by **~30%** (TD-JEPA) and **~50%** (FB) | Action chunking transfers to broader self-supervised RL families |

### Key Findings
- **A distinct representational benefit compounds with standard AC mechanisms**: Distilling an $H=5$ chunked critic into a single-step policy ($H_\pi=1$) still beats standard CRL by ~30%–100% across three noisy datasets even when non-Markovian modeling, multi-step returns, and open-loop execution are all removed, while the full-chunk policy adds further gains on top.
- **Chunk length trades off critic information against policy extraction difficulty**: Short horizons ($H=3$) are the most reliable default across offline and online tasks ($H=5$ is close behind; $H=10$ often degrades online). Very long horizons ($H=30$) maximize critic validation accuracy but break direct policy extraction, and $H=50$ begins to overfit.
- **Offline and online settings respond oppositely to per-step replanning**: Replanning every step ($H_{\text{exec}}=1$) matches open-loop execution on offline OGBench, confirming that offline gains are not an artifact of open-loop commitment; on online JaxGCRL, however, per-step replanning drops performance below standard CRL, showing that online representation gains remain entangled with open-loop execution.
- **Noisy data magnifies small critic accuracy gains**: Across noise levels, the critic's categorical accuracy advantage from chunking stays roughly constant, yet downstream success gains widen almost monotonically with noise, indicating that sharper action ranking at a fixed state matters disproportionately when individual actions are corrupted.

## Highlights & Insights
- **Minimal modification with disproportionate compute efficiency**: Changing only the critic input and actor output interfaces delivers +31.7% offline and +93.1% online gains while enabling a 2-layer CRL + AC network to match a 16-layer standard CRL network on Ant Hardest Maze.
- **Clean diagnostic methodology**: Pairing a state-only critic ($H=0$) baseline for measuring action mutual information with DQC single-step distillation cleanly separates representational improvements from non-Markovian modeling and open-loop execution, and pinpoints policy extraction as the failure mode at large $H$.
- **Transferable asymmetric-horizon recipe**: When long action sequences enrich representation learning but hurt actor optimization, training a long-horizon contrastive critic and distilling it into a short-horizon policy via expectile regression offers a practical template for continuous control and robotics.

## Limitations & Future Work
- **Fixed manual chunk length**: Performance depends on picking an appropriate horizon; while $H=3$ works well across most benchmarks, selecting $H$ automatically offline or adapting it per state remains unsolved.
- **Unresolved online replanning degradation**: Because per-step replanning hurts online JaxGCRL performance, the paper cannot cleanly disentangle online representational gains from open-loop execution, leaving closed-loop reactivity with chunked critics as open future work.
- **State-based scope and open noise-amplification mechanism**: Offline evaluations exclude pixel-observation OGBench tasks, and while action noise clearly amplifies the downstream benefit of chunking, the exact mechanism linking constant critic accuracy gains to widening success gaps—as well as comparisons to conditioning on past history or future states—remains to be studied.

## Related Work & Insights
- **vs Standard Contrastive RL (Eysenbach et al., 2022)**: Both share geometric future-state sampling and contrastive successor-measure estimation, but standard CRL conditions only on single-step actions; CRL + AC enriches the action input with multi-step sequences, markedly improving representation quality on noisy and long-horizon tasks.
- **vs Q-Chunking / DQC (Li et al., 2025; 2026)**: Prior action-chunking RL methods operate in TD-based Q-learning where unbiased $H$-step returns and non-Markovian fitting dominate; this work demonstrates strong gains in bootstrap-free contrastive RL and repurposes DQC as a diagnostic tool to isolate critic representation quality and rescue long-chunk extraction.
- **vs 1000-Layer Self-Supervised RL (Wang et al., 2026)**: Rather than scaling capacity through extreme network depth alone, CRL + AC improves the temporal structure of the critic's action input, compounding with depth scaling at every tested layer count.

## Rating
- Novelty: ⭐⭐⭐⭐☆ The algorithmic change is deliberately simple, yet uncovering the mutual-information synergy between action chunking and contrastive RL is a crisp, compelling insight.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 21 offline OGBench and 11 online JaxGCRL tasks with RLiable CIs, backed by DQC isolation, depth scaling, noise sweeps, and cross-method checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear hypothesis-driven narrative with well-structured diagnostic ablations and transparent discussion of failure modes (large-$H$ collapse and online replanning).
- Value: ⭐⭐⭐⭐⭐ Near-zero implementation overhead for large empirical and compute-efficiency gains, with immediate relevance to self-supervised RL and embodied representation learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL](outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl.md)
- [\[ICLR 2027\] Taylor Representations for Model-Free RL in Networked MDPs](taylor_representations_for_model-free_rl_in_networked_mdps.md)
- [\[ICLR 2027\] Learning Commute-Time-Preserving World Models for Planning](learning_commute-time-preserving_world_models_for_planning.md)
- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)
- [\[ICLR 2027\] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control](bilinear_world_models_learning_representations_with_structured_dynamics_for_effi.md)

</div>

<!-- RELATED:END -->
