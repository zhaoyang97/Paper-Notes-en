---
title: >-
  [Paper Note] GROW: Aligning GRPO with State-Action Modeling for Open-World VLM Agents
description: >-
  [ICLR 2027][Reinforcement Learning][GRPO] Decomposes multi-turn open-world VLM rollouts into discounted state-action samples for group-relative optimization, reaching SOTA across 800+ Minecraft tasks and Language Table.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Open-World VLM Agents
  - GRPO
  - State-Action Modeling
date: 2026-12-19
content_hash: d15b9d91d0f676bb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/) for clean math rendering, diagrams, and cross-venue search.

# GROW: Aligning GRPO with State-Action Modeling for Open-World VLM Agents

**Conference**: ICLR 2027  
**arXiv**: [2605.20246](https://arxiv.org/abs/2605.20246)  
**OpenReview**: [https://openreview.net/forum?id=UTxsBmHmKL](https://openreview.net/forum?id=UTxsBmHmKL)  
**Area**: Reinforcement Learning  
**Keywords**: VLM agents, open-world reinforcement learning, GRPO, state-action decomposition, Minecraft  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/](https://en.papernotes.org/ICLR2027/reinforcement_learning/grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/)  

## TL;DR
GROW adapts Group Relative Policy Optimization (GRPO) to open-world vision-language model (VLM) agents by decomposing multi-turn rollout trajectories into discounted state-action samples and normalizing advantages within each rollout group, achieving SOTA success rates and step efficiency across over 800 Minecraft tasks and simulated Language Table manipulation.

## Background & Motivation
Open-world environments such as Minecraft require VLM agents to interpret raw visual observations and emit low-level keyboard and mouse actions over hundreds of turns. Most existing open-world VLM agents, including JARVIS-VLA and Game-TARS, rely primarily on supervised fine-tuning (SFT) over expert demonstrations. While effective for bootstrapping basic behaviors, imitation learning depends on costly expert data collection and consistently lags behind reinforcement learning (RL) in dynamic, interactive settings. Meanwhile, GRPO has emerged as an attractive RL algorithm for foundation models because it computes group-wise relative advantages without training a separate value model.

Directly applying standard GRPO to open-world multi-turn control, however, runs into a structural mismatch. Standard GRPO treats an entire rollout trajectory conditioned on the same prompt as a single optimization sample. In open-world visual tasks, trajectories span hundreds of steps with high-resolution frames, so full-trajectory inputs rapidly exceed context limits and accumulate irrelevant historical noise that corrupts policy gradient estimates. At the same time, open-world VLM policies actually operate via short-horizon state-action modeling at inference time, making full-trajectory optimization both wasteful and misaligned with how the agent makes decisions.

To bridge this gap, GROW decomposes each collected rollout trajectory into individual state-action transitions, propagates sparse episodic rewards backward with temporal discounting, and computes relative advantages across all state-action samples within the same rollout group. **Core idea: replace full-trajectory GRPO with trajectory decomposition into discounted state-action samples normalized within each rollout group, preserving trajectory-level relative preference while adding step-level credit assignment without a critic network.**

## Method

### Overall Architecture
GROW follows a three-part workflow consisting of cold-start SFT initialization, parallel multi-turn rollout collection with trajectory decomposition, and state-action-level GRPO policy updates. For each task instruction, the framework runs $G$ parallel environments to gather multi-turn trajectories and binary outcome rewards from a built-in verifier, splits those trajectories into short-horizon state-action transitions with temporally discounted returns, and normalizes rewards across the entire group of decomposed samples to drive clipped policy optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Cold-Start Policy Initialization<br/>World knowledge + balanced state-action SFT"] --> B["Parallel Environment Rollouts<br/>Sample G trajectories per task"]
    B --> C["Trajectory Decomposition & Discounted Returns<br/>Split into state-action steps with backward discounting"]
    C --> D["State-Action Group Advantage Normalization<br/>Compute relative advantages & clipped policy update"]
    D -->|Surrogate objective split| E["Surrogate Analysis of Optimization Signal<br/>Trajectory preference + step-level credit assignment"]
    E -->|Iterate policy| B
```

### Key Designs

**1. Trajectory Decomposition & Discounted Returns: Converting long multi-turn rollouts into short-horizon state-action units**

To eliminate context overflow and historical noise in multi-turn open-world interaction, GROW decomposes the $G$ trajectories $\{\tau_i\}_{i=1}^G$ collected for a task into individual step-level transitions rather than feeding full histories into the VLM. Each decomposed state contains only the current visual observation (or a brief observation window) paired with the task instruction, while the action represents primitive keyboard and mouse controls (predicted as 4-step action chunks at inference time). This keeps training inputs identical to the short-horizon state-action format used during deployment.

Because open-world tasks only provide a sparse, verifiable binary episode reward $\mathcal{R}(\tau_i) \in \{0, 1\}$, naive decomposition would leave intermediate steps without differentiated supervision. GROW propagates the episodic reward backward along each trajectory using a discount factor $\gamma \in (0, 1)$:

$$r_{i,t} = \gamma^{H_i - t} \mathcal{R}(\tau_i)$$

where $H_i$ is the length of trajectory $\tau_i$. Decisions closer to task completion receive stronger learning signals, reflecting their higher causal relevance to success, while converting the rollout group into a set of state-action tuples $G_s = \{(s_{i,t}, a_{i,t}, r_{i,t})\}$.

**2. State-Action Group Advantage Normalization: Critic-free policy optimization over local states**

Instead of computing relative advantages across full trajectories as in standard GRPO, GROW computes the mean $\mu$ and standard deviation $\sigma$ over all discounted state-action rewards belonging to the same rollout group $G_s$, producing the normalized advantage:

$$A_{i,t} = \frac{r_{i,t} - \mu}{\sigma}$$

The policy is then updated with a clipped probability-ratio objective (with clipping parameter $\epsilon = 0.2$), averaged over trajectories and their constituent steps. This preserves GRPO's main computational advantage—eliminating the costly and unstable value network—while refining gradient updates down to individual visual-motor decisions.

**3. Surrogate Analysis of Optimization Signal: Justifying relative advantages across non-identical local states**

Decomposing trajectories introduces a theoretical departure from standard GRPO: grouped state-action samples are conditioned on different local states $s_{i,t}$ rather than an identical prompt context. Under the mild approximation that parallel rollouts for the same task have roughly uniform length $H_i \approx H$ (supported empirically by step-count histograms in Appendix B), the authors derive a surrogate decomposition of the objective.

Defining the average within-trajectory discount coefficient $C_\gamma = \frac{1 - \gamma^H}{H(1 - \gamma)}$ and the group-average trajectory return $S = \frac{1}{G}\sum_{i=1}^G \mathcal{R}(\tau_i)$, the group sample mean simplifies to $\mu \approx C_\gamma S$. Omitting the positive group-wide scaling factor $\sigma$ and clipping, the objective cleanly splits into two components:

$$\mathcal{J} = C_\gamma \mathcal{J}_{\mathrm{traj}} + \mathcal{J}_{\mathrm{step}}$$

Here, $\mathcal{J}_{\mathrm{traj}}$ weights steps by $\mathcal{R}(\tau_i) - S$, directly preserving standard GRPO's trajectory-level preference for successful rollouts over failed ones. Meanwhile, $\mathcal{J}_{\mathrm{step}}$ weights steps by $(\gamma^{H_i - t} - C_\gamma)\mathcal{R}(\tau_i)$, activating exclusively on successful trajectories to emphasize late-stage decisive actions over earlier less-relevant steps. Thus, state-action grouping retains a valid relative optimization signal while adding fine-grained temporal credit assignment.

### Loss & Training
Training proceeds in three progressive stages (centered on `Qwen2-VL-7B-Instruct` for Minecraft):
- **Stage 1 (World Knowledge Learning)**: Full-parameter SFT on the JARVIS-VLA world-knowledge dataset (25k VQA, 225k grounding, 9k captioning samples) using AdamW, learning rate $1\times 10^{-5}$, cosine schedule, 0.1 warm-up ratio, and global batch size 32.
- **Stage 2 (Imitation Learning Cold Start)**: Instruction-annotated state-action data constructed from VPT human gameplay trajectories by filtering redundant idle sequences (>3 consecutive idle frames), grouping actions into 4-step chunks, and downsampling overrepresented tasks (e.g., mining stone accounted for 39.45% of raw data). This yields roughly 3M–4M samples (Section 4.2 specifies 3M samples for initialization; Appendix C notes ~4M processed samples total); only the language model parameters are updated for ~3 days on 8 H200 GPUs.
- **Stage 3 (Multi-Turn RL)**: Built on `verl` and trained on just 8 Minecraft tasks spanning all three categories (2 embodied, 4 GUI, 2 combat) in world seeds disjoint from evaluation. All parameters are updated with AdamW, learning rate $1\times 10^{-6}$, global batch size 8, group size $G=8$, discount factor $\gamma=0.995$, and clipping $\epsilon=0.2$ for 240 iterations (~5 days on 8 H200 GPUs).
- **Cross-Domain Extension (Language Table)**: In Appendix E, `Qwen2.5-VL-7B-Instruct` is initialized via SFT on 1M real-robot state-action samples, with continuous 2D end-effector displacements discretized via $\mu$-law encoding into 21 bins per axis (42 action tokens), followed by 200 GROW RL steps ($G=8, \gamma=0.995, \epsilon=0.2$, global batch size 16) on 2 H200 GPUs.

## Key Experimental Results

### Main Results
Evaluated on over 800 tasks from the Minecraft MCU benchmark using strictly pixel-only $640 \times 360$ RGB inputs, GROW sets new SOTA in both average success rate (ASR) and execution efficiency (Steps) across all three categories (Table 1):

| Model | Size | Embodied Steps ↓ | Embodied ASR (%) ↑ | GUI Steps ↓ | GUI ASR (%) ↑ | Combat Steps ↓ | Combat ASR (%) ↑ |
|-------|------|------------------|--------------------|-------------|---------------|----------------|------------------|
| VPT | 248M | 377 | 6.0 ± 11.4 | 398 | 0.8 ± 3.3 | 396 | 3.6 ± 7.7 |
| STEVE-1 | 248M | 384 | 8.0 ± 17.0 | 391 | 3.2 ± 8.4 | 395 | 3.9 ± 12.0 |
| ROCKET-1 | 72B | 392 | 18.9 ± 24.3 | N/A | 0.0 | 320 | 27.9 ± 29.3 |
| JARVIS-VLA | 7B | 305 | 30.0 ± 35.4 | 339 | 25.1 ± 23.9 | 352 | 18.5 ± 22.7 |
| UI-TARS-1.5 | 7B | 290 | 42.1 ± 20.4 | 320 | 36.7 ± 17.2 | 346 | 31.0 ± 16.4 |
| OpenHA | 7B | 287 | 30.1 ± 13.9 | 314 | 32.5 ± 9.2 | 316 | 31.9 ± 13.7 |
| Game-TARS | 7B | 373 | 50.4 ± 20.7 | 406 | 39.1 ± 27.5 | 372 | 38.1 ± 4.6 |
| MAIN-VLA | 7B | 263 | 32.8 ± 15.4 | 291 | 34.4 ± 14.4 | 248 | 39.2 ± 16.2 |
| **GROW (Ours)** | **7B** | **128** | **59.6 ± 37.2** | **248** | **68.4 ± 29.0** | **172** | **49.0 ± 35.7** |

On RL-unseen Minecraft tasks (Table 2), GROW improves over the initialized SFT policy from 41.9% to 59.2% on embodied tasks, 21.3% to 68.2% on GUI tasks, and 19.8% to 47.5% on combat tasks (while boosting RL-trained tasks from 35.0%/10.0%/45.0% to 90.0%/92.5%/85.0%). On the simulated Language Table continuous-control benchmark (Appendix E), GROW raises the 5-family average success rate from 65.02% (PPO) to 79.41% (versus 0.02%–18.8% for the SFT policy), reaching 100.00% on `separate`.

### Ablation Study
Under identical training tasks and step budgets, Table 3 compares GROW against a PPO baseline and sweeps the discount factor $\gamma$:

| Config | $\gamma$ | Embodied Steps ↓ | Embodied ASR (%) ↑ | GUI Steps ↓ | GUI ASR (%) ↑ | Combat Steps ↓ | Combat ASR (%) ↑ | Note |
|--------|----------|------------------|--------------------|-------------|---------------|----------------|------------------|------|
| PPO | 0.995 | 177 | 58.2 ± 30.3 | 580 | 43.9 ± 24.3 | 181 | 45.4 ± 32.2 | Slow convergence and long GUI episodes |
| GROW | 0.90 | 142 | 42.0 ± 35.2 | 292 | 34.9 ± 34.4 | 170 | 45.1 ± 37.8 | Over-discounting hurts long-horizon steps |
| GROW | 0.95 | 122 | 59.0 ± 25.9 | 309 | 62.0 ± 20.6 | 167 | 46.6 ± 34.5 | Slightly fewer embodied steps, -6.4% GUI |
| **GROW (Full)** | **0.995** | **128** | **59.6 ± 37.2** | **248** | **68.4 ± 29.0** | **172** | **49.0 ± 35.7** | Best overall success rate and efficiency |

### Key Findings
- **Faster, stronger optimization than PPO**: Across all three categories under equal compute, GROW outperforms PPO—most dramatically on multi-step GUI tasks (+24.5 points ASR and less than half the steps, 248 vs. 580). Learning curves show PPO frequently stalling on low-success plateaus while GROW climbs steadily.
- **Horizon-efficiency trade-off via $\gamma$**: An overly small discount factor ($\gamma=0.90$) starves early prerequisite actions in multi-step GUI crafting/smelting, collapsing GUI ASR to 34.9%; $\gamma=0.995$ balances long-range credit propagation with concise execution.
- **Strong transfer from 8 RL tasks to emergent skills**: Diagnostic experiments reveal qualitative capabilities absent from baselines—stable target fixation on *Mine Obsidian with Iron Pickaxe* (63.3% vs. 0% for baselines), active target reacquisition on *Kill Witch Out of Sight* (50.0% vs. 0%), and distractor-robust GUI operation on *Craft Cake with Distractions* (50.0% vs. 40.0% for JARVIS-VLA and 2.0% for the initialized policy).

## Highlights & Insights
- **Minimalist structural alignment**: Rather than bolting complex auxiliary modules onto GRPO, the paper isolates the exact conflict between full-trajectory RL and short-horizon visual control, resolving it cleanly through step-level decomposition within standard `verl` infrastructure.
- **Clean theoretical justification**: The surrogate split $\mathcal{J} = C_\gamma \mathcal{J}_{\mathrm{traj}} + \mathcal{J}_{\mathrm{step}}$ directly answers why grouping heterogeneous local states does not collapse GRPO's learning signal, showing that temporal discounting naturally adds step-level credit assignment atop trajectory-level preference.
- **Transferable recipe for embodied and GUI post-training**: Combining balanced state-action SFT with sparse-verifier backward discounting and state-action GRPO requires no Minecraft-specific heuristics; the Language Table results via $\mu$-law action discretization demonstrate direct applicability to tabletop robotics and general GUI agents.

## Limitations & Future Work
- **No explicit memory mechanism**: As acknowledged by the authors, the agent handles atomic short-horizon tasks without a memory module; scaling to long-horizon composite tasks that require recalling earlier exploration will likely need periodic history summarization or compact episodic memory.
- **Assumptions in surrogate analysis and reward verification**: The theoretical derivation assumes roughly uniform trajectory lengths ($H_i \approx H$) and relies on clean, built-in binary environment verifiers; environments with highly variable episode lengths or noisy automated verifiers may introduce advantage bias.
- **Missing direct trajectory-level GRPO baseline**: Ablations focus on PPO and $\gamma$ sensitivity without a direct comparison against context-truncated trajectory-level GRPO or state-dependent value baselines, leaving room for tighter empirical isolation of the decomposition gain.

## Related Work & Insights
- **vs AgentGym-RL / AGENTRL / ColorAgent**: Prior multi-turn GRPO frameworks retain trajectory- or dialogue-level optimization units, which work for text-heavy interactions but suffer severe context growth under raw visual frames; GROW shifts the optimization unit to individual state-action pairs.
- **vs JARVIS-VLA / Game-TARS / MAIN-VLA**: Existing open-world Minecraft VLM agents rely heavily on large-scale imitation learning, which struggles with covariate shift and dynamic combat; GROW adds online RL on just 8 tasks to unlock substantial gains across 800+ unseen tasks.
- **vs PPO**: PPO requires learning a value function alongside a 7B VLM under sparse delayed rewards, often leading to slow plateaus; GROW's group-relative state-action normalization eliminates the critic and yields markedly faster convergence and stronger generalization.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Reformulating GRPO at the state-action level with a clean trajectory/step surrogate decomposition directly addresses a central bottleneck in multi-turn VLM RL.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 800+ Minecraft tasks, unseen-task generalization, diagnostic skill analysis, and continuous-control Language Table validation; a direct context-truncated GRPO baseline would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem framing, accessible derivation, and informative behavioral case studies.
- Value: ⭐⭐⭐⭐⭐ Offers a simple, reproducible post-training recipe for open-world VLM and VLA agents that is straightforward to adopt in practice.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Scaling Empowered Agents](scaling_empowered_agents.md)
- [\[ICLR 2026\] The State of Reinforcement Finetuning for Transformer-based Agents](../../ICLR2026/reinforcement_learning/the_state_of_reinforcement_finetuning_for_transformer-based_agents.md)
- [\[ICLR 2026\] R4: Nested Reasoning-Retrieval for Reward Modeling in Role-Playing Agents](../../ICLR2026/reinforcement_learning/r4_nested_reasoning-retrieval_for_reward_modeling_in_role-playing_agents.md)
- [\[CVPR 2026\] Specificity-aware Reinforcement Learning for Fine-grained Open-world Classification](../../CVPR2026/reinforcement_learning/specificity-aware_reinforcement_learning_for_fine-grained_open-world_classificat.md)
- [\[ICLR 2027\] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)

</div>

<!-- RELATED:END -->
