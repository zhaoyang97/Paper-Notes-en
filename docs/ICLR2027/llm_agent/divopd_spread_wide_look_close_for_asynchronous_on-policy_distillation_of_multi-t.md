---
title: >-
  [Paper Note] DivOPD: Spread Wide, Look Close for Asynchronous On-Policy Distillation of Multi-turn Agents
description: >-
  [ICLR 2027][LLM Agent][On-Policy Distillation] Learner-side batch composer that filters unscored rows, caps first-pass turns per rollout, and focuses on high-disagreement turns, lifting mean peak SR from 77.4% to 84.4% with 1.87x trainer GPU speedup.
tags:
  - ICLR 2027
  - LLM Agent
  - On-Policy Distillation
  - Multi-turn Agents
  - Asynchronous Training
date: 2026-12-19
content_hash: 149c573e564874b2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t/) for clean math rendering, diagrams, and cross-venue search.

# DivOPD: Spread Wide, Look Close for Asynchronous On-Policy Distillation of Multi-turn Agents

**Conference**: ICLR 2027  
**arXiv**: [2609.34838](https://arxiv.org/abs/2609.34838)  
**OpenReview**: [https://openreview.net/forum?id=UVPZsieErl](https://openreview.net/forum?id=UVPZsieErl)  
**Code**: [https://github.com/HanyangWang0418-oss/DivOPD](https://github.com/HanyangWang0418-oss/DivOPD)  
**Area**: LLM Agent  
**Keywords**: on-policy distillation, asynchronous multi-turn agents, batch composition, rollout coverage, bounded teacher recovery  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t/](https://en.papernotes.org/ICLR2027/llm_agent/divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t/)  

## TL;DR
To stop arrival-order batching in asynchronous multi-turn on-policy distillation from letting a few long rollouts monopolize updates while valid trajectories expire unused, DivOPD introduces a learner-side batch composer that filters dead rows, caps per-rollout first-pass slots, and prioritizes high-disagreement turns without altering the loss or optimizer, raising mean peak success rate across six settings from 77.4% to 84.4% with 1.84x trained-token and 1.87x trainer-GPU speedups (and 82.4% final-five SR with optional teacher recovery).

## Background & Motivation
On-policy distillation (OPD) trains student agents on states they actually visit during environment interaction while a frozen teacher scores every response token, avoiding the exposure mismatch of offline sequence distillation. As agent post-training moves toward long-horizon reasoning and tool use with highly variable step latencies, synchronous rollout-update barriers become a major bottleneck, motivating asynchronous explorer-learner pipelines with periodic weight sync and a bounded policy-staleness window. Yet asynchronous multi-turn OPD quietly creates a learner-side allocation problem: unlike independent single-turn prompts, agent turns arrive in correlated, variable-length rollout groups tied to one policy version, whereas vanilla OPD flattens every trajectory into individual rows and fills each fixed-size batch strictly in arrival order.

Training logs reveal how severe this allocation failure is under a finite staleness window. Across six teacher-student settings, vanilla OPD batches draw on only 3.9–8.3 effective rollouts, with the single largest rollout taking 24%–40% of batch tokens; on ALFWorld and WebShop, 5.0%–27.8% of selected slots are dead rows with zero valid teacher-scored tokens; and shared-buffer replays show that 49%–59% of valid rollouts expire without ever entering an optimizer step. Existing agentic OPD approaches (such as TCOD, TurnOPD, or Guided-OPD) modify rollout horizons, per-turn supervision, or explorer-side intervention, while asynchronous OPD methods (such as AsyncOPD and Open-MOPD) focus on policy-lag correction or domain-level token balance. None directly tackles how correlated, expiring rollouts compete for a fixed learner batch budget inside the queue.

This paper reframes learner batch construction as online slot allocation over correlated, expiring trajectories using only cached teacher-student log probabilities, leaving rollout generation, per-turn loss, and the optimizer intact. **Core idea: compose each asynchronous OPD batch via three sequential stages — a validity gate to drop dead rows, rollout-first coverage to spread slots across waiting trajectories under a first-pass cap, and within-rollout disagreement focus to pick the highest-signal turns — plus an optional bounded teacher recovery extension (DivOPD++R) for stalled rollouts.**

## Method

### Overall Architecture
DivOPD operates solely at the interface where the asynchronous OPD learner consumes turns from the experience queue. Before each update, the sampler evicts turns older than the staleness limit $\delta$, merges pending unselected turns from prior steps with newly arrived turns up to a candidate pool of size $cB$, and runs three deterministic stages — Validity Gate, Rollout-First Coverage, and Within-Rollout Disagreement Focus — to assemble $B$ valid turn rows for the unchanged OPD update. When an explorer rollout repeatedly fails to make progress, the optional DivOPD++R extension temporarily hands control to the teacher before returning subsequent student turns to the same composer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Async Queue + Pending Turns<br/>Pool up to cB & drop stale rows"] --> B["Validity Gate<br/>Drop truncated & unscored dead rows"]
    B --> C["Rollout-First Coverage<br/>Group by rollout, oldest-first, cap k"]
    C --> D["Within-Rollout Disagreement Focus<br/>Rank turns by cumulative s(u)"]
    D --> E["Batch of B Valid Turns<br/>Unchanged OPD Loss & Optimizer"]
    D -.->|Keep unselected valid turns up to W steps| A
    F["Explorer Stalls for p Turns"] -->|Optional ++R| G["Bounded Teacher Recovery<br/>Teacher acts up to m turns"]
    G -->|Student resumes & enqueues| A
```

### Key Designs

**1. Validity Gate: Eliminate zero-gradient dead rows before slot allocation**

Standard OPD averages valid token advantages within each row and then averages across all $N=B$ rows, so any turn lacking usable teacher log probabilities (for example, due to prompt truncation or misaligned masks) contributes zero gradient while remaining in the denominator. This wastes finite batch slots, shrinks effective gradient magnitude, and inflates variance. The validity gate checks every candidate row upfront for an untruncated prompt, valid token sequence, teacher log probabilities, and non-empty overlap between the action mask and teacher-valid mask, permanently discarding failing rows since waiting will never restore missing supervision. In four audited ALFWorld replay buffers, every rejected turn came from a truncated-prompt failure rollout; removing them restores the effective batch size from $(1-d)B$ back to the full $B$.

**2. Rollout-First Coverage: Break long-rollout dominance with a first-pass turn cap**

Because all turns from a rollout enter the queue together, arrival-order consumption lets a single long trajectory consume a large chunk of the batch while later arrivals sit idle until they expire. DivOPD groups surviving valid turns by rollout ID and orders groups from oldest to newest by first-seen update. On the first pass across groups, each rollout may contribute at most $k$ turns, guaranteeing at least $\lceil B/k \rceil$ distinct rollouts per update whenever enough valid groups are queued (e.g., 16 rollouts for $B=64, k=4$). If the first pass does not fill all $B$ slots, subsequent passes increment the cap by one until the batch is full, so $k$ governs first-pass breadth rather than acting as a rigid hard cutoff. Unselected valid turns remain in the pending buffer for up to $W$ updates (within the $\delta$-version staleness bound), shifting the update away from turn-uniform sampling toward rollout-uniform coverage.

**3. Within-Rollout Disagreement Focus: Rank turns via cached cumulative teacher-student gap**

Coverage determines how many slots each rollout receives, while focus decides which turns inside a rollout deserve those slots. Rather than sampling turns uniformly, DivOPD sorts each rollout's valid turns in descending order of cumulative teacher-student disagreement over its valid token set $V_u$:

$$s(u) = \sum_{i \in V_u} \left[ \log \pi_{\theta_{v(u)}}(y_i \mid h_{u,<i}) - \log \pi_{\phi}(y_i \mid h_{u,<i}) \right]$$

where $\theta_{v(u)}$ is the student policy version that generated turn $u$ and $\phi$ is the frozen teacher. Because both log probabilities are already cached during exploration, ranking adds zero GPU forward passes. With a full response mask, the expectation of $s(u)$ equals the sequence-level reverse KL at the generating policy, naturally capturing both per-token divergence and response length. Crucially, focus only orders turns within a rollout's pre-allocated quota, so it never steals slots from other rollouts or alters per-turn loss weights. Offline lag audits confirm that within the two-version staleness window, cached scores correlate tightly with recomputed learner scores (Spearman 0.984–0.997) with 93.5%–99.6% top-$k$ turn overlap.

**4. Bounded Teacher Recovery: Optional explorer-side intervention for no-progress rollouts**

Batch selection alone cannot rescue a student trapped in repeated invalid actions or static loops because no informative states are being visited. The optional DivOPD++R extension monitors consecutive no-progress turns during exploration (an invalid action, or a repeated action with an unchanged admissible action set). After $p$ consecutive stalled turns, the teacher takes over for at most $m$ turns to move the episode into a productive state and then hands control back to the student. Teacher actions receive zero distillation weight, subsequent student turns flow through the exact same DivOPD batch composer, and recovery is completely disabled at evaluation time.

### Loss & Training
DivOPD keeps the vanilla OPD per-turn objective, reduction, and optimizer completely unchanged, with no importance weights, entropy bonus, KL penalty, or critic. For valid response token $i \in V_t$ of turn $t$, the stopped advantage is:

$$A_{t,i} = \beta \, \operatorname{sg}\!\left[\log \pi_{\phi}(y_{t,i} \mid h_{t,<i}) - \log \pi_{\theta_{\mathrm{old}}}(y_{t,i} \mid h_{t,<i})\right], \qquad i \in V_t$$

where $\theta_{\mathrm{old}}$ is the current learner snapshot recomputed right before the update; each batch takes a single optimizer step so the PPO ratio evaluates to 1 and clipping is inactive. The loss uses seq-mean-token-mean reduction with $\beta=1$ and unit row weights. Although the per-turn loss is fixed, the paper proves via a selection-induced shift identity that gating, coverage, and focus reshape the expected batch gradient by changing turn inclusion probabilities. Shared hyperparameters are $B=64$, pool multiplier $c=4$ (up to 256 turns), max staleness $\delta=2$ model versions, max pending age $W=8$ updates, initial cap $k \in \{4, 5\}$ (4 on ALFWorld 1.7B/4B, WebShop 7B, ScienceWorld 1.5B; 5 on WebShop 3B, ScienceWorld 3B), and AdamW with constant learning rate $10^{-6}$, weight decay $0.01$, and gradient clipping $1.0$ on 2 trainer GPUs.

## Key Experimental Results

### Main Results
Experiments span six teacher-student pairs across three simulated agent benchmarks: ALFWorld (teacher GiGPO-Qwen2.5-7B, 87.86% SR), WebShop (teacher GiGPO-Qwen2.5-7B, 85.94% SR), and ScienceWorld (teacher Embodied-Planner-R1, 93.75% SR, evaluated on 13 held-out task types disjoint from the 17 training types). Reported metrics are Peak SR, Final-5 mean SR ($\pm$ std over the last five checkpoints), and learner-side speedup ratios in cumulative training tokens (Tok.) and trainer GPU-hours (GPU) to first reach target SR $\tau$ relative to Vanilla OPD (`–` indicates failure to reach $\tau$).

| Environment & Student ($\tau$) | Method | Peak (%)↑ | Final-5 (%)↑ | Tok.↑ | GPU↑ |
|---|---|---|---|---|---|
| ALFWorld Qwen3-1.7B (70) | Vanilla OPD | 77.86 | 74.00 ± 3.18 | 1.00× | 1.00× |
| ALFWorld Qwen3-1.7B (70) | TCOD-F2B | 72.86 | 68.43 ± 3.09 | 1.62× | 1.63× |
| ALFWorld Qwen3-1.7B (70) | TurnOPD | 78.57 | 75.71 ± 2.72 | 1.77× | 1.76× |
| ALFWorld Qwen3-1.7B (70) | DivOPD-base | 74.29 | 72.86 ± 1.43 | 1.35× | 1.35× |
| ALFWorld Qwen3-1.7B (70) | DivOPD | 79.29 | 71.86 ± 7.29 | 2.05× | 2.07× |
| ALFWorld Qwen3-1.7B (70) | DivOPD++R | **82.86** | **78.29 ± 1.20** | **2.17×** | **2.19×** |
| ALFWorld Qwen3-4B (80) | Vanilla OPD | 86.43 | 84.57 ± 1.48 | 1.00× | 1.00× |
| ALFWorld Qwen3-4B (80) | TCOD-F2B | 87.14 | 83.00 ± 1.28 | 1.49× | 1.51× |
| ALFWorld Qwen3-4B (80) | TurnOPD | 87.14 | 86.43 ± 0.51 | 1.57× | 1.59× |
| ALFWorld Qwen3-4B (80) | DivOPD-base | **92.14** | 88.86 ± 2.29 | 1.27× | 1.27× |
| ALFWorld Qwen3-4B (80) | DivOPD | 91.43 | 88.00 ± 2.74 | **1.92×** | **1.94×** |
| ALFWorld Qwen3-4B (80) | DivOPD++R | **92.14** | **89.00 ± 2.51** | 1.90× | 1.91× |
| WebShop Qwen2.5-3B (60) | Vanilla OPD | 60.94 | 43.44 ± 13.02 | 1.00× | 1.00× |
| WebShop Qwen2.5-3B (60) | TCOD-F2B | 67.19 | 61.72 ± 4.42 | 1.64× | 1.64× |
| WebShop Qwen2.5-3B (60) | TurnOPD | 68.75 | 58.59 ± 8.80 | 1.86× | 1.84× |
| WebShop Qwen2.5-3B (60) | DivOPD-base | 78.12 | 73.12 ± 4.64 | 1.88× | 1.88× |
| WebShop Qwen2.5-3B (60) | DivOPD | 78.12 | 67.81 ± 3.96 | 2.22× | 2.22× |
| WebShop Qwen2.5-3B (60) | DivOPD++R | **79.69** | **76.41 ± 4.04** | **2.60×** | **2.61×** |
| WebShop Qwen2.5-7B (85) | Vanilla OPD | 87.50 | 82.50 ± 3.11 | 1.00× | 1.00× |
| WebShop Qwen2.5-7B (85) | TCOD-F2B | 89.06 | 83.59 ± 3.79 | 1.27× | 1.40× |
| WebShop Qwen2.5-7B (85) | TurnOPD | 89.84 | 85.94 ± 2.47 | 1.30× | 1.41× |
| WebShop Qwen2.5-7B (85) | DivOPD-base | 88.28 | 78.44 ± 4.37 | 1.11× | 1.22× |
| WebShop Qwen2.5-7B (85) | DivOPD | **90.62** | 82.66 ± 5.25 | **1.77×** | **1.92×** |
| WebShop Qwen2.5-7B (85) | DivOPD++R | 89.84 | **88.28 ± 2.71** | 1.52× | 1.67× |
| ScienceWorld Qwen2.5-1.5B (65) | Vanilla OPD | 66.02 | 63.75 ± 2.49 | 1.00× | 1.00× |
| ScienceWorld Qwen2.5-1.5B (65) | TCOD-F2B | 71.88 | 66.33 ± 3.77 | 1.21× | 1.27× |
| ScienceWorld Qwen2.5-1.5B (65) | TurnOPD | 71.48 | 68.75 ± 3.65 | 1.49× | 1.54× |
| ScienceWorld Qwen2.5-1.5B (65) | DivOPD-base | 70.31 | 67.50 ± 2.20 | 1.00× | 0.99× |
| ScienceWorld Qwen2.5-1.5B (65) | DivOPD | **78.91** | 76.09 ± 2.23 | **1.54×** | **1.54×** |
| ScienceWorld Qwen2.5-1.5B (65) | DivOPD++R | 78.12 | **77.42 ± 0.75** | 1.29× | 1.30× |
| ScienceWorld Qwen2.5-3B (85) | Vanilla OPD | 85.55 | 80.78 ± 4.09 | 1.00× | 1.00× |
| ScienceWorld Qwen2.5-3B (85) | TCOD-F2B | 87.89 | 83.98 ± 2.58 | 1.21× | 1.20× |
| ScienceWorld Qwen2.5-3B (85) | TurnOPD | 83.20 | 80.86 ± 2.72 | – | – |
| ScienceWorld Qwen2.5-3B (85) | DivOPD-base | 86.72 | 82.66 ± 1.50 | 1.00× | 0.99× |
| ScienceWorld Qwen2.5-3B (85) | DivOPD | 88.28 | **85.47 ± 2.49** | **1.62×** | **1.63×** |
| ScienceWorld Qwen2.5-3B (85) | DivOPD++R | **90.23** | 85.08 ± 2.92 | 1.03× | 1.07× |

Averaged across all six settings, DivOPD raises mean peak SR from 77.4% to 84.4% and final-five SR from 71.5% to 78.6%, reaching every target $\tau$ with geometric-mean speedups of 1.84× in trained tokens and 1.87× in trainer GPU-hours. Adding bounded teacher recovery (DivOPD++R) lifts final-five mean SR further to 82.4% while maintaining ~1.7× trainer-GPU speedup (excluding explorer-side teacher generation). Under target-free nAUC over a shared learner-update budget, DivOPD also outperforms vanilla OPD in five of six settings.

### Ablation Study
To isolate the first-pass cap $k$ from expanded candidate access and focus, the authors compare finite-$k$ DivOPD-base against an uncapped ($k=\infty$) control sharing the exact same $cB=256$ pool, validity gate, oldest-first ordering, pending buffer, and uniform within-rollout sampling. A separate producer-load stress test on ALFWorld 1.7B varies explorer rollout batch size over 150 updates to measure behavior under growing queue pressure.

| Matched-Access Cap Control (Uniform Within-Rollout) | ALF 1.7B Peak / Final-5 | ALF 4B Peak / Final-5 | WS 3B Peak / Final-5 | WS 7B Peak / Final-5 | SciW 1.5B Peak / Final-5 | SciW 3B Peak / Final-5 |
|---|---|---|---|---|---|---|
| $k=\infty$ (no cap) | 73.57 / 65.14 | 90.00 / 87.71 | 75.00 / 65.47 | 87.62 / **81.09** | 67.97 / 62.89 | 83.33 / 80.67 |
| Finite $k$ (DivOPD-base) | **74.29** / **72.86** | **92.14** / **88.86** | **78.12** / **73.12** | **88.28** / 78.44 | **70.31** / **67.50** | **86.72** / **82.66** |

| Asynchronous Load Stress Test (ALFWorld 1.7B, 150 steps) | Reader | Rollout bs | Arrival/drain | Final SR (%)↑ | nAUC@150 (%)↑ | Stale rows↓ |
|---|---|---|---|---|---|---|
| Low | Vanilla OPD | 2 | 0.77 | **52.1** | 25.0 | 240 |
| Low | DivOPD-base | 2 | 0.55 | 52.0 | **25.4** | **53** |
| Medium | Vanilla OPD | 6 | 1.35 | 53.6 | 25.3 | 8,035 |
| Medium | DivOPD-base | 6 | 0.88 | **56.5** | **26.0** | **4,237** |
| High | Vanilla OPD | 16 | 2.27 | 49.3 | 26.9 | 30,175 |
| High | DivOPD-base | 16 | 0.89 | **59.3** | **27.8** | **9,766** |

### Key Findings
- **Coverage and focus play distinct, complementary roles**: With candidate access held fixed, a finite cap $k$ beats $k=\infty$ on peak SR in all six settings (+2.1 points mean) and on Final-5 in five (+3.4 points mean), slashing never-selected valid rollouts in shared-buffer replays from 49%–59% down to 7%–14%. Adding focus on top of identical rollout allocations raises mean peak SR by another 2.8 points and delivers an extra 1.38×–1.60× trainer-GPU speedup over DivOPD-base across datasets by picking earlier, higher-gradient-norm turns (improving projection onto the pool gradient in all 24 audited updates).
- **Gains scale with asynchronous producer pressure**: Under light load (arrival/drain < 1), DivOPD-base and vanilla OPD tie in final SR (52.0% vs 52.1%). At medium and high explorer throughput, DivOPD-base pulls ahead by +2.9 and +10.0 final SR points while cutting raw expired stale rows by more than half (30,175 down to 9,766 at high load), directly validating the queue-allocation hypothesis.
- **Learner speedup does not automatically translate to wall-clock speedup, and $k$ requires tuning**: While trainer GPU time improves by 1.87× geometrically, trainer-loop wall time including experience reads improves by only 1.14× (0.99× on WebShop 3B and 0.83× on WebShop 7B) because faster learner steps shift the bottleneck to rollout generation and I/O. Moreover, sweeping $k \in \{3,4,5,6\}$ shifts peak SR by up to 7.9 points within one setting (e.g., 87.14% at $k=3$ vs 79.29% at $k=4$ on ALFWorld 1.7B).

## Highlights & Insights
- **Elevating queue consumption to a first-class algorithmic choice**: Asynchronous RL and OPD systems typically treat batching as neutral plumbing; the authors' diagnostic logs show arrival-order reading wastes roughly half of valid trajectories, and fixing batch composition alone yields a 7-point peak SR jump without changing the loss or architecture.
- **Zero-forward-overhead decoupled knobs**: Separating rollout breadth (first-pass cap $k$) from turn informativeness (cached cumulative reverse KL $s(u)$) yields clean, orthogonal control with no extra model passes. This "cap per entity first, rank within entity by cached signal" pattern transfers directly to asynchronous multi-turn GRPO/PPO, agentic coding, and long-horizon tool-use training.
- **Transparent accounting of efficiency boundaries**: Rather than conflating trainer GPU-hours with end-to-end throughput, the paper separates trained tokens, trainer GPU time, wall time, and explorer-side teacher scoring redundancy (2.44× teacher tokens scored per trained token under DivOPD), giving practitioners a realistic picture of system bottlenecks.

## Limitations & Future Work
- **Narrow benchmark and model scope**: All evaluations run on simulated text environments (ALFWorld, WebShop, ScienceWorld) using Qwen2.5/Qwen3 1.5B–7B students; validation on real software engineering, open-web agents, and larger or non-Qwen backbones remains open.
- **Incomplete end-to-end cost accounting and manual cap tuning**: Reported speedups focus on learner-side compute and exclude explorer GPUs, teacher scoring overhead (~59.1% of teacher-scored tokens still go unused under DivOPD), and DivOPD++R teacher generation cost. Since the optimal cap $k$ varies noticeably across settings, future work could adapt $k$ dynamically to live arrival/drain pressure and explore deferred on-demand teacher scoring after turn selection.
- **Unnormalized length preference and late-training variance**: Because $s(u)$ sums disagreement over valid tokens without length normalization, it favors longer responses in fully valid environments like ScienceWorld; comparing length-normalized scores or mild importance weighting could also help stabilize late-checkpoint variance (such as Final-5 fluctuations on ALFWorld 1.7B).

## Related Work & Insights
- **vs TCOD / TurnOPD**: Both act on rollout length or turn-level weighting (temporal curricula or turn-aware loss rebalancing), whereas DivOPD leaves rollout generation and the per-turn loss untouched and solves learner-side trajectory allocation; DivOPD outperforms both in overall accuracy and trainer speedup and can be combined with them orthogonally.
- **vs AsyncOPD / Near-Policy / f-OPD / Open-MOPD**: Prior asynchronous and multi-teacher OPD methods address policy-lag correction, sample freshness filtering, or cross-domain token balance; DivOPD exposes and solves the orthogonal within-queue competition among variable-length multi-turn rollouts even when staleness is tightly bounded.
- **vs Guided-OPD / FutureBridge-OPD**: Those methods actively alter visited states via scheduled or look-ahead teacher intervention; core DivOPD preserves pure student exploration, reserving lightweight teacher takeover strictly for stalled trajectories in the optional DivOPD++R extension.

## Rating
- Novelty: ⭐⭐⭐⭐ Pinpoints an overlooked systems-algorithmic bottleneck in asynchronous multi-turn OPD and addresses it cleanly at the batch-composition layer.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Strong coverage across three benchmarks, six scales, matched-access ablations, queue-load stress tests, gradient-projection audits, and honest wall-time breakdowns.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and transparent about where gains come from and where learner-side speedups hit system bottlenecks.
- Value: ⭐⭐⭐⭐⭐ Minimal implementation footprint with zero extra GPU forward cost, making it immediately practical for modern asynchronous agent post-training pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Beyond On-Policy vs. Off-Policy: At What Level Should LLM Agent Distillation Follow the Student?](beyond_on-policy_vs_off-policy_at_what_level_should_llm_agent_distillation_follo.md)
- [\[NeurIPS 2026\] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](../../NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents.md)
- [\[ICLR 2027\] Agent-Reflex: Teaching Language Agents to Act Reflectively](agent-reflex_teaching_language_agents_to_act_reflectively.md)
- [\[ACL 2026\] When Agents Look the Same: Quantifying Distillation-Induced Similarity in Tool-Use Behaviors](../../ACL2026/llm_agent/when_agents_look_the_same_quantifying_distillation-induced_similarity_in_tool-us.md)
- [\[ICLR 2027\] Scaling Multi-Agent Intelligence with Substrate-Centric Coordination](scaling_multi-agent_intelligence_with_substrate-centric_coordination.md)

</div>

<!-- RELATED:END -->
