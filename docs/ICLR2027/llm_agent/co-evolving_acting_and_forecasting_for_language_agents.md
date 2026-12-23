---
title: >-
  [Paper Note] Co-Evolving Acting and Forecasting for Language Agents
description: >-
  [ICLR 2027][LLM Agent][Multi-Step Action Forecasting] CoPE jointly trains a single LLM backbone for GRPO acting and success-filtered multi-step action forecasting, improving sample efficiency up to 2.0x with zero inference overhead.
tags:
  - ICLR 2027
  - LLM Agent
  - Reinforcement Learning
  - Multi-Step Action Forecasting
  - GRPO
date: 2026-12-19
content_hash: c531ddb77083b16b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/co-evolving_acting_and_forecasting_for_language_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/co-evolving_acting_and_forecasting_for_language_agents/) for clean math rendering, diagrams, and cross-venue search.

# Co-Evolving Acting and Forecasting for Language Agents

**Conference**: ICLR 2027  
**arXiv**: [2610.20597](https://arxiv.org/abs/2610.20597)  
**OpenReview**: [https://openreview.net/forum?id=cESlRJI2Yk](https://openreview.net/forum?id=cESlRJI2Yk)  
**Code**: [https://github.com/ulab-uiuc/CoPE](https://github.com/ulab-uiuc/CoPE)  
**Area**: LLM Agent  
**Keywords**: Language Agents, Reinforcement Learning, Multi-Step Action Forecasting, GRPO, Sample Efficiency  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/co-evolving_acting_and_forecasting_for_language_agents/](https://en.papernotes.org/ICLR2027/llm_agent/co-evolving_acting_and_forecasting_for_language_agents/)  

## TL;DR
This paper introduces CoPE, which trains a single LLM policy backbone to jointly act via GRPO and forecast future multi-step action chunks on successful on-policy rollouts, enabling acting and forecasting to co-evolve through trajectory collection and implicit temporal ensembling with zero inference overhead (achieving up to 2.0x sample efficiency and +8.0 points success rate over GRPO on ScienceWorld).

## Background & Motivation
LLM-based autonomous agents can tackle long-horizon interactive tasks such as web navigation, agentic coding, and scientific experimentation, yet training them is severely bottlenecked by rollout cost because each episode involves dozens of tool calls and lengthy environment feedback. Standard agentic reinforcement learning (RL) methods such as GRPO learn only from a single terminal binary reward, assigning the same group-normalized advantage to every step in a trajectory and leaving rich intermediate supervision largely unused. Prior work attempts to recover stepwise supervision through two main types of auxiliary targets: value targets (e.g., process reward models or step-level credit assignment) and observation targets (e.g., world-model objectives such as RWML and ECHO that predict the next environment observation).

Both families of targets struggle in realistic agentic environments. Value targets are still derived from the same shared terminal outcome, so the signal at an intermediate step is confounded by the stochasticity of later actions and observations unless extra step-level annotations or intermediate rollouts are collected. Observation targets, meanwhile, must reconstruct verbose and noisy text such as HTML DOM trees or terminal logs where most tokens are irrelevant to decision-making; worse, they cover only a single environment transition, so looking further ahead requires chaining predictions with compounding errors.

Instead of fitting noisy values or observations, this paper introduces a third category of intermediate supervision: multi-step action targets. Actions are concise and directly decision-relevant, and the realized action sequence following a history in a successful trajectory is already an exact sample from the hindsight action distribution with intervening observations marginalized out, eliminating the need for an explicit world model. **Core idea: jointly optimize GRPO with a success-filtered, group-normalized multi-step action forecasting loss on a shared LLM backbone, allowing the policy to absorb an implicit multi-delay temporal ensemble during training while still acting one step at a time at inference with no overhead.**

## Method

### Overall Architecture
CoPE instantiates both the acting policy $\pi_\theta$ and the autoregressive action forecaster $p_\theta$ on a single LLM backbone $\theta$, optimizing them jointly at every on-policy RL iteration. The policy first rolls out a group of $G$ trajectories to compute the standard GRPO loss. From the same group, CoPE filters out only the successful trajectories ($Y=1$), appends a synthetic planning instruction to each history $h_t$, and trains the shared backbone to predict the realized $(K+1)$-step action chunk $a_{t:t+K}$ while skipping intervening observations, normalized by the number of successes in the group. As training progresses, better acting supplies richer successful trajectories to forecasting, while forecasting feeds multi-horizon planning structure back into acting through shared parameters; at test time, the planning instruction is omitted and $\pi_\theta$ executes one action per turn.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Input & History h_t"] --> B["Shared-Backbone Acting & Forecasting<br/>Policy π_θ samples G rollouts"]
    B --> C["GRPO Policy Gradient Loss<br/>Group advantage from binary reward"]
    B -->|Filter successful rollouts Y=1| D["Success-Filtered, Group-Normalized<br/>Multi-Step Action Forecasting L_AF"]
    C --> E["Co-Evolution of Acting & Forecasting<br/>Jointly update shared backbone θ"]
    D -->|Implicit temporal ensembling| E
    E -->|Improved policy collects rollouts| B
    E -->|Drop forecasting prompt at test time| F["Single-Step Zero-Overhead Acting"]
```

### Key Designs

**1. Shared-Backbone Acting and Forecasting: injecting multi-step foresight with no extra model or inference cost**

Training a separate world model or external planner increases memory and serving complexity while severing the direct gradient path into the policy's decision representation. CoPE shares a single LLM backbone $\theta$ between the acting policy $\pi_\theta(a_t \mid h_t)$ and the action forecaster $p_\theta(a_{t:t+K} \mid h_t)$, separating the two modes solely by appending a synthetic planning instruction after history $h_t$ (asking the model to list the next several actions starting from the current step). For $\tau^2$-bench, which uses a native tool-calling protocol, CoPE serializes the target chunk across separate assistant turns interleaved with a fixed `"Next action?"` user turn, computes loss only on assistant action turns, and discards windows that contain no tool calls at all.

Because of the appended planning instruction, $p_\theta$ and $\pi_\theta$ remain distinct distributions even at offset $k=0$, avoiding direct interference with the acting distribution while writing multi-step action structure directly into the shared representation. At inference time, the agent runs $\pi_\theta$ alone without the forecasting prompt, adding zero extra forward passes or latency over a standard GRPO policy.

**2. Success-Filtered, Group-Normalized Multi-Step Action Forecasting: extending GRPO from single-step to multi-step hindsight targets**

The authors first establish a clean connection between GRPO and hindsight distributions: under binary terminal rewards, the expected idealized GRPO update aligns with minimizing the cross-entropy between $\pi_\theta(a_t \mid h_t)$ and the single-step hindsight marginal $q(a_t \mid h_t) \triangleq \Pr^+(a_t \mid h_t)$ conditioned on episode success ($Y=1$). Although conditioning on $Y=1$ carries long-horizon credit, GRPO supervises each history $h_t$ only with its immediate next action ($K=0$). CoPE generalizes this target to the hindsight action chunk $q(a_{t:t+K} \mid h_t) \triangleq \Pr^+(a_{t:t+K} \mid h_t)$: any action sequence $a_{t:t+K}$ observed after $h_t$ in a successful rollout is automatically an exact sample from this multi-step target with intermediate observations marginalized out, making maximum-likelihood fitting tractable without modeling environment transitions.

Two safeguards are required to keep this auxiliary loss aligned and stable. First, success filtering restricts forecasting exclusively to successful rollouts $\mathcal{S}_x = \{\tau \in \mathcal{G}_x : Y(\tau)=1\}$; fitting failed trajectories would learn the unconditional rollout distribution and conflict directly with GRPO (causing reward to collapse to zero within a few steps). Second, group normalization divides the summed loss by $\max(1, |\mathcal{S}_x|)$: without it, the forecasting gradient would scale linearly with the rising number of successful rollouts as the policy improves, overwhelming policy optimization and inducing gradient-norm spikes. Averaging over successes removes this scaling while preserving the exact per-history minimizer $q(a_{t:t+K} \mid h_t)$ up to a task-dependent positive scalar.

$$\hat{\mathcal{L}}_{\mathrm{AF}}(\theta) = -\,\mathbb{E}_{x,\,\mathcal{G}_{x}}\!\left[\sum_{\tau\in\mathcal{G}_{x}}\frac{Y(\tau)}{\max(1,|\mathcal{S}_{x}|)}\sum_{t}\log p_{\theta}(a_{t:t+K}\mid h_{t})\right]$$

**3. Co-Evolution of Acting and Forecasting: absorbing multi-delay temporal ensembling during training**

CoPE creates a bidirectional feedback loop between acting and forecasting. In the acting-to-forecasting direction, Bayes' rule shows that the optimal hindsight chunk satisfies $q(a_{t:t+K} \mid h_t) \propto \Pr_\pi(a_{t:t+K} \mid h_t)\Pr_\pi(Y=1 \mid h_t, a_{t:t+K})$. Success filtering acts as rejection sampling that reweights proposed action chunks by their success probability, keeping the forecasting target ahead of the current rollout policy while an improving policy supplies progressively more successful trajectories.

In the forecasting-to-acting direction, viewing the loss per target action rather than per history reveals that every action $a_t$ in a successful trajectory is supervised not only at $h_t$ (delay $0$) but also as a delay-$k$ forecast from each of the $K$ preceding histories $h_{t-1}, \dots, h_{t-K}$. Because all of these forecasts are conditionals of the same hindsight distribution $\Pr^+$, they do not conflict with acting; instead, earlier delayed forecasts look past transient detours or invalid attempts toward the recovery actions that actually drive completion. This mirrors the delayed-prediction explanation of action chunking in robot learning, except CoPE absorbs the multi-delay ensemble implicitly into $\pi_\theta$ through shared parameters during training rather than averaging predictors at test time.

### A Worked Example
Consider a successful ScienceWorld episode executing actions $a_0, a_1, a_2, a_3$ with forecast horizon $K=2$ (3 actions per chunk). Across histories, CoPE supervises $h_0 \to (a_0, a_1, a_2)$, $h_1 \to (a_1, a_2, a_3)$, and $h_2 \to (a_2, a_3, \text{EOS})$. Suppose $a_1$ is a suboptimal detour or invalid attempt from which the agent recovers via $a_2$: a delay-0 imitation objective ($K=0$) only teaches $h_1$ to reproduce the detour $a_1$, whereas CoPE supervises the decisive recovery action $a_2$ from three temporal perspectives—$h_0$ (delay 2), $h_1$ (delay 1), and $h_2$ (delay 0)—guiding the shared representation toward goal-directed plans early in the episode.

### Loss & Training
The shared backbone $\theta$ is optimized jointly with:

$$\mathcal{L}(\theta) = \hat{\mathcal{L}}_{\mathrm{GRPO}}(\theta) + \lambda\,\hat{\mathcal{L}}_{\mathrm{AF}}(\theta)$$

Across all benchmarks, CoPE fixes $\lambda = 10^{-2}$ and $K=2$. All tasks train strictly on binary terminal rewards $Y(\tau) \in \{0, 1\}$ (e.g., exact score $1.0$ on WebShop and raw score $\ge 100$ on ScienceWorld; graded scores are logged only for evaluation). Training builds on `verl` with Qwen2.5-7B-Instruct on the three simulated environments and $\tau^2$-bench, and Qwen2.5-14B-Instruct on AppWorld. Shared hyperparameters include learning rate $1\times 10^{-6}$, group size $G=8$, batch size $16$, rollout temperature $1.0$, entropy coefficient $10^{-3}$, and KL coefficient $10^{-3}$ ($10^{-2}$ on AppWorld).

## Key Experimental Results

### Main Results
On the three simulated agent benchmarks (ALFWorld, WebShop, and ScienceWorld, all using Qwen2.5-7B-Instruct), CoPE achieves the strongest aggregate performance over GRPO and observation-prediction auxiliary RL baselines (RWML and ECHO):

| Method | ALFWorld All (%) | WebShop Score | WebShop Succ. (%) | ScienceWorld Score | ScienceWorld Succ. (%) |
|--------|-----------------|---------------|-------------------|--------------------|------------------------|
| Qwen2.5-7B (Prompting) | 34.00 | 25.28 | 2.50 | -13.34 | 2.50 |
| GPT-5.5 (Prompting) | 93.50 | 66.10 | 56.50 | 66.77 | 79.00 |
| RFT | 77.00 | 51.40 | 16.00 | -11.00 | 4.50 |
| GRPO | 90.50 | 84.07 | 64.50 | 52.78 | 64.50 |
| GRPO + EMPG | 89.50 | 84.33 | 67.50 | 48.17 | 46.50 |
| RWML + GRPO | 92.00 | 81.16 | 64.00 | 39.35 | 65.00 |
| ECHO | 94.50 | 85.00 | 71.50 | 44.77 | 67.50 |
| **CoPE (Ours)** | **95.50** | **89.40** | **77.00** | **53.40** | **72.50** |

On the two realistic application benchmarks—$\tau^2$-bench (Qwen2.5-7B-Instruct, Avg@4) and AppWorld (Qwen2.5-14B-Instruct)—CoPE improves overall metrics under controlled runs (note: published AppWorld baselines use a smaller difficulty-1/2 subset, so the direct controlled comparison is against GRPO (ours)):

| Benchmark & Metric | GRPO (ours) | CoPE (Ours) | Gain |
|--------------------|-------------|-------------|------|
| $\tau^2$-bench Telecom (%) | 38.8 | **40.6** | +1.8 |
| $\tau^2$-bench Retail (%) | 17.5 | **29.4** | +11.9 |
| $\tau^2$-bench Airline (%) | **26.2** | 16.2 | -10.0 |
| $\tau^2$-bench Overall (%) | 27.5 | **28.7** | +1.2 |
| AppWorld Test Normal (%) | 41.67 | **55.36** | +13.69 |
| AppWorld Test Challenge (%) | 18.71 | **22.54** | +3.83 |

### Ablation Study
Comparison of action forecasting variants on ScienceWorld (Qwen2.5-7B-Instruct) isolates the role of distribution separation and multi-delay supervision:

| Config / Variant | ScienceWorld Succ. (%) | Gain vs. GRPO | Note |
|------------------|------------------------|---------------|------|
| GRPO (baseline) | 64.5 | 0.0 | no auxiliary forecasting |
| GRPO + success-filtered SFT | 57.0 | -7.5 | delay-0 imitation directly on $\pi_\theta$, hurt by detours |
| $K=0$ (no invalid-action filter) | 66.5 | +2.0 | forecasting prompt separates $p_\theta$ from $\pi_\theta$, delay-0 only |
| $K=0$ (invalid-action filter) | 69.5 | +5.0 | replaces invalid targets with next valid action (single delay) |
| **CoPE ($K=2$)** | **72.5** | **+8.0** | full multi-delay ensemble ($k=0,1,2$) without env-specific signals |

To test implicit temporal ensembling directly, the authors train a separate LoRA forecaster on ScienceWorld trajectories and use it to rerank 8 candidate actions at test time ($\eta=0.75$ vs. $\eta=0$). Explicit ensembling boosts GRPO checkpoints at steps 150 and 250 by **+7.5** (62.5% $\to$ 70.0%) and **+3.0** (69.0% $\to$ 72.0%) points, respectively, while adding nothing to CoPE (**-0.5**, 73.5% $\to$ 73.0%), confirming that CoPE's single-step policy already internalizes the forecasting signal. Across model families, swapping the backbone to Qwen3-8B preserves strong gains on both WebShop (64.0% $\to$ 72.5%) and ScienceWorld (61.5% $\to$ 71.5%).

### Key Findings
- **Sample and wall-clock efficiency**: On ScienceWorld, CoPE is up to $2.0\times$ more sample-efficient than GRPO and $1.7\times$–$1.9\times$ more efficient than ECHO, reaching 0.6 reward at step 86 (which neither baseline reaches within 150 steps); on AppWorld it is $1.6\times$ more sample-efficient than GRPO. Although the forecasting pass adds 11% per-step training time on average, shorter rollouts reduce measured end-to-end step time by 9% relative to GRPO.
- **Robustness to horizon $K$ and weight $\lambda$**: Every $K \in \{1, 2, 4\}$ outperforms GRPO and $K=0$, with $K=2$ peaking and $K=4$ dipping slightly as distant actions become noisier due to unobserved environment responses. Every tested $\lambda \in [10^{-4}, 10^{-1}]$ beats GRPO, with $\lambda=10^{-2}$ yielding the strongest learning curve.
- **Diagnosis of the $\tau^2$-bench Airline regression**: In Airline, 38% of tasks expect the database to remain unchanged (vs. 4.4% in Retail), so simple refusals succeed 52% of the time early in training compared with 8.9% for state-modifying tasks. Because success-filtered forecasting learns only from rewarded episodes and refusal vs. action histories look nearly identical, CoPE over-generalizes refusals, causing a 10.0-point drop on Airline despite a 11.9-point gain on Retail.

## Highlights & Insights
- **Bypassing noisy observation modeling via hindsight action chunks**: By supervising multi-step sequences in compact action space rather than reconstructing verbose web pages or logs, CoPE avoids wasting capacity on decision-irrelevant tokens and naturally marginalizes intermediate transitions without compounding single-step world-model errors.
- **Importing the delayed-prediction view of action chunking into LLM RL**: Reframing multi-step action forecasting as an implicit ensemble of delayed predictors—and verifying it cleanly with the separate LoRA reranking experiment—provides a compelling mechanistic explanation for why shared-backbone auxiliary forecasting improves single-step test-time acting.
- **Drop-in generality across agentic RL pipelines**: Because CoPE needs no step-level rewards, environment resets, or invalid-action heuristics, it can be attached to virtually any on-policy sparse-reward RL setup for tool-use, coding, or web agents at negligible engineering cost.

## Limitations & Future Work
- **Easy-task over-representation under success filtering**: As exposed by the $\tau^2$-bench Airline failure mode, conditioning purely on binary success over-weights easy task types (such as refusals) when easy and hard tasks share similar histories. Reweighting successful trajectories by task difficulty or action diversity, or incorporating contrastive negative supervision, is a natural remedy.
- **Horizon ceiling in highly stochastic environments**: In settings with unpredictable user responses or dynamic external APIs, future actions quickly become high-entropy given $h_t$, limiting useful forecast horizons to small $K$ (e.g., $K=2$). Uncertainty-aware adaptive horizon truncation could extend applicability.
- **Cold-start exploration dependence**: Because $\hat{\mathcal{L}}_{\mathrm{AF}}$ produces non-zero gradients only once successful trajectories appear, tasks where the initial policy has near-zero success still rely on base RL exploration to discover the first successes; combining CoPE with curriculum scheduling or offline warm-starting could address this bottleneck.

## Related Work & Insights
- **vs ECHO / RWML (observation-prediction auxiliary RL)**: These methods predict the next environment observation to obtain dense supervision, but suffer from verbose irrelevant tokens and single-step horizons; CoPE shifts supervision to multi-step action chunks, outperforming both on aggregate simulated benchmarks without RWML's separate pretraining stage.
- **vs GRPO / EMPG (outcome-only RL)**: GRPO supervises only the single-step hindsight marginal ($K=0$) and EMPG modulates step gradients by policy entropy; CoPE is orthogonal and enriches the shared representation with multi-horizon action planning.
- **vs ACT / Diffusion Policy (robotic action chunking)**: Robotic chunking methods predict action sequences during offline imitation and execute chunks or explicitly ensemble delayed predictions at test time; CoPE brings the same multi-delay ensemble principle into online LLM RL strictly as a training-time objective, preserving reactive single-step execution.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces multi-step action targets as a clean third axis of intermediate supervision alongside value and observation targets, backed by strong theoretical and mechanistic grounding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates five diverse simulated and realistic benchmarks, two model families, thorough ablations, and a sharp explicit-ensembling control experiment, while candidly diagnosing the Airline failure case.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, concise derivations, and well-structured analyses that make both the mechanism and its failure boundaries easy to understand.
- Value: ⭐⭐⭐⭐⭐ Minimal implementation complexity, no extra models, and zero inference overhead make CoPE immediately practical for sample-efficient agentic RL.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] The Red Queen Gödel Machine: Co-Evolving Agents and Their Evaluators](the_red_queen_gödel_machine_co-evolving_agents_and_their_evaluators.md)
- [\[ICLR 2027\] Context Language Models](context_language_models.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)
- [\[ICLR 2026\] K²-Agent: Co-Evolving Know-What and Know-How for Hierarchical Mobile Device Control](../../ICLR2026/llm_agent/k²-agent_co-evolving_know-what_and_know-how_for_hierarchical_mobile_device_contr.md)
- [\[AAAI 2026\] Co-EPG: A Framework for Co-Evolution of Planning and Grounding in Autonomous GUI Agents](../../AAAI2026/llm_agent/co-epg_a_framework_for_co-evolution_of_planning_and_groundin.md)

</div>

<!-- RELATED:END -->
