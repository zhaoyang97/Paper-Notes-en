---
title: >-
  [Paper Note] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][Memory Policy] Introduces Belief Entropy as a self-supervised metacognitive proxy to mitigate belief deviation in recursive memory agents, achieving stable reasoning up to 3.5M context tokens via MMPO.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Memory Policy Optimization
  - Belief Entropy
  - Reinforcement Learning
date: 2026-10-30
content_hash: 8677b88022584263
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30159](https://arxiv.org/abs/2605.30159)  
**OpenReview**: [https://openreview.net/forum?id=26CTl3jZo9](https://openreview.net/forum?id=26CTl3jZo9)  
**Paper**: [https://arxiv.org/abs/2605.30159](https://arxiv.org/abs/2605.30159)  
**Code**: None  
**Area**: LLM Agent  
**Keywords**: Memory Policy Optimization, Belief Entropy, Long-Horizon Agents, POMDP, Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents/)  

> *English edition: standardized via technical glossary, expert peer review, and structural consistency checks.*

## TL;DR
Addressing ambiguous credit assignment and compounding semantic noise in recursive memory agents under sparse outcome rewards, MMPO formulates long-horizon reasoning as a POMDP, introduces Belief Entropy via dual-probe anchor questions to quantify cognitive uncertainty, and injects dense sub-trajectory supervision through group-relative advantage estimation to sustain robust reasoning up to 3.5M tokens.

## Background & Motivation
In complex multi-step reasoning and autonomous tool-use environments, maintaining reliable internal memory enables large language model agents to bypass fixed context window constraints and circumvent severe lost-in-the-middle degradation. Leading agent frameworks deploy recursive summarization policies that compress long interaction trajectories into bounded textual memory representations, allowing downstream action planning to operate within a constant token budget. However, autoregressive recursive summarization suffers from cascading error accumulation: intermediate summaries inevitably discard task-critical evidence and introduce hallucinations or semantic noise, which amplify over successive turns and trigger long-horizon reasoning collapse.

Contemporary methods predominantly rely on Reinforcement Learning with Verifiable Rewards (RLVR) to tune memory policies using terminal outcome success or failure. Such sparse scalar feedback introduces a severe credit assignment bottleneck: outcome rewards evaluate only full trajectory completion without localizing intermediate degradation steps, providing no explicit gradient signal to suppress noise propagation. Consequently, agents continue accumulating irrelevant details and contaminated memories, causing context explosion and sharp performance decay.

Viewed through Partially Observable Markov Decision Processes (POMDPs), long-horizon failure stems from progressive belief deviation—the drift between the agent's internal state estimate and the underlying latent task state. In summary-based architectures, textual memory constitutes the sole operational context for action selection, directly inducing the agent's posterior belief distribution. Thus, sound intermediate memory optimization requires minimizing the conditional entropy of the latent task state given the summary. **The core idea is to shift intermediate memory optimization from delayed terminal feedback to summary-induced belief preservation, introducing a self-supervised "Belief Entropy" metric via dual-probe anchor questions and structuring dense sub-trajectory process rewards under group-relative advantage estimation (MMPO).**

## Method

### Overall Architecture
MMPO (Metacognitive Memory Policy Optimization) augments memory policy training with dense belief-clarity feedback without altering the underlying agent inference workflow. In each training iteration, the policy generates multiple candidate trajectories per task. At each turn, upon recursive generation of summary $m_t$, a task-state anchor question $q$ probes the model under the current memory, calculating average token predictive entropy across greedy decoding to establish Belief Entropy $\mathcal{H}_{\text{BE}}(m_t)$. A Sigmoid transformation bounds this entropy reward and combines it with terminal outcome success into sub-trajectory rewards. Finally, advantages are standardized across rollouts at matching depths and aggregated across overlapping future horizons to drive clipped PPO parameter updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-Horizon Interaction Input<br/>Previous Memory Summary & Current Observation"] --> B["Summary-Induced Belief Formulation<br/>Minimizing Conditional Entropy under POMDP"]
    B --> C["Metacognitive Probing & Belief Entropy<br/>Dual-Probe Anchor Question for Epistemic Uncertainty"]
    C --> D["Sub-Trajectory Dense Reward Construction<br/>Sigmoid Self-Supervised Reward + Terminal Outcome"]
    D --> E["Group Relative Advantage & Horizon Aggregation<br/>Critic-Free Standardization & Future Turn Credit Assignment"]
    E --> F["Output: Robust Low-Drift Memory Policy<br/>Suppressing Semantic Noise Cascades in Long Horizons"]
```

### Key Designs

**1. Summary-induced belief formulation and belief-preservation objective: establishing intermediate memory criteria via POMDP and information theory**

Conventional memory pipelines treat summarization as heuristic text compression devoid of decision-theoretic groundings. MMPO formalizes multi-turn agent execution as a POMDP $\mathcal{M}=\langle\mathcal{S},\mathcal{A},\Omega,\mathcal{T},\mathcal{O},\mathcal{R},\gamma\rangle$, where true task states $s_t \in \mathcal{S}$ remain latent. Since conditioning on the unbounded history $h_t$ is intractable, the policy compresses history into bounded memory $m_t = \pi_{\text{mem}}(m_{t-1}, a_{t-1}, o_t)$, and actions condition exclusively on memory $a_t \sim \pi_{\text{act}}(\cdot \mid m_t)$. This defines the Markov chain $s_t \rightarrow h_t \rightarrow m_t$, forcing the agent's operational belief to be summary-induced: $b_t^M(s) \triangleq P(s_t \mid m_t)$. By the Data Processing Inequality, $I(s_t; m_t) \le I(s_t; h_t)$, lossy compression inevitably discards state information; ambiguous summaries cause mixture over divergent full histories and induce severe belief deviation. Consequently, intermediate memory optimization must maximize mutual information with the latent state, equivalent to minimizing conditional entropy:

$$\max_{\pi_{\text{mem}}} \mathbb{E}_{s_t, m_t}[\log P(s_t \mid m_t)] \Longleftrightarrow \min_{\pi_{\text{mem}}} H(s_t \mid m_t)$$

**2. Metacognitive probe and belief entropy estimator: dual-probe anchor questions exposing latent state uncertainty**

Because the latent state $s_t$ is unobservable in open-ended language environments, directly minimizing $H(s_t \mid m_t)$ is mathematically intractable. Drawing upon metacognitive monitoring and feeling-of-knowing principles from cognitive science, MMPO introduces an anchor question $q$ as a diagnostic probe, using response uncertainty under the current memory as a proxy for belief clarity. Belief Entropy is defined as the conditional entropy of anchor response $y$: $\mathcal{H}_{\text{BE}}(m_t) \triangleq H(y \mid m_t, q)$. Decomposing this via the chain rule yields:

$$H(y \mid m_t, q) = H(y \mid m_t, q, s_t) + I(y; s_t \mid m_t, q)$$

The first term represents residual verbalization noise once the state is fixed, while the second term is bounded by residual state uncertainty $H(s_t \mid m_t, q)$. To ensure reliable probing, MMPO designs a **dual-probe question** tracking both current state progression and remaining information gaps (e.g., in QA: "Based on current memory, what is our task progress and what information is still needed?"). In practice, the empirical estimator $\widehat{\mathcal{H}}_{\text{BE}}(m_t)$ computes the length-normalized mean of token-level predictive entropies over the greedy output sequence $y^*$.

**3. Sub-trajectory dense rewards and group-relative advantage aggregation: stabilized credit assignment across overlapping horizons**

Direct linear combinations like $-\alpha \mathcal{H}_{\text{BE}} + r_{\text{final}}$ create numerical instability due to scale mismatch between unbounded entropy and bounded $[0, 1]$ outcomes. MMPO applies a Sigmoid transformation to construct a smooth bounded process reward for each sub-trajectory $\tau_{\leq k}^{(i)}$ up to depth $k$:

$$R_k^{(i)} = \alpha \cdot \sigma\left(-\mathcal{H}_{\text{BE}}(m_k^{(i)})\right) + r_{\text{final}}^{(i)}$$

To eliminate brittle learned value networks (Critics), rewards are standardized across a sampled group of $G$ trajectories at matching depth $k$, isolating the relative contribution of each path. Since summary $m_t$ serves as the reasoning premise for all future steps $k \in \{t, \dots, T\}$, MMPO aggregates standardized sub-trajectory advantages $\hat{A}_k^{(i)}$ across future steps into an overlapping turn-level advantage:

$$A_t^{(i)} = \frac{1}{T - t + 1} \sum_{k=t}^T \hat{A}_k^{(i)}$$

This provides principled multi-step credit assignment: summaries producing consistently clearer and successful subsequent trajectories receive reinforced positive advantage, while corruptive summaries that derail later steps are penalized even if final success is spuriously achieved.

### Loss & Training
The turn advantage $A_t^{(i)}$ applies to all $L$ tokens $\{w_1, \dots, w_L\}$ constituting summary $m_t$. Parameters $\theta$ are optimized using clipped PPO with reference model KL regularization:

$$\mathcal{J}_{\text{MMPO}}(\theta) = \mathbb{E}\left[\sum_{t=1}^T \sum_{j=1}^L \min\left(\rho_{t,j}(\theta)A_t^{(i)}, \text{clip}(\rho_{t,j}(\theta), 1-\epsilon, 1+\epsilon)A_t^{(i)}\right)\right] - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$

Training hyperparameters: group size $G=16$, sampling 16 trajectories per task across 8-task batches (128 trajectories total); AdamW optimizer with learning rate $1 \times 10^{-6}$ and linear warmup; KL coefficient $\beta = 1 \times 10^{-3}$; Belief Entropy reward weight $\alpha = 0.5$; policy entropy loss disabled.

## Key Experimental Results

### Main Results
Evaluation spans RULER-HotpotQA across context lengths from 7K to 3.5M tokens, Multi-objective QA (scaling from 2 to 16 concurrent information goals), and WebShop interactive decision-making. Backbones include Qwen2.5-7B and Qwen2.5-14B compared against long-context LLMs, DeepSeek reasoning models, and RL memory baselines RL-MemAgent and MEM1.

Table 1: RULER-HotpotQA accuracy across context lengths (%)

| Model | 7K | 56K | 224K | 896K | 1.75M | 3.5M |
|---|---|---|---|---|---|---|
| QwenLong-L1-32B | 72.66 | 60.94 | 17.19 | 11.72 | N/A | N/A |
| Qwen2.5-14B-1M | 60.16 | 57.03 | 37.50 | 0.00 | N/A | N/A |
| DS-Qwen-14B | 64.06 | 40.62 | 8.59 | 6.25 | N/A | N/A |
| RL-MemAgent-7B | 81.25 | 80.47 | 75.78 | 74.22 | 77.34 | 71.88 |
| **MMPO-7B (Ours)** | **82.38** | **82.98** | **79.56** | **79.69** | **78.91** | **75.22** |
| RL-MemAgent-14B | 80.47 | 83.59 | 77.34 | 75.78 | 78.91 | 71.09 |
| **MMPO-14B (Ours)** | **82.16** | **83.75** | **80.59** | **80.69** | **79.77** | **76.47** |

Table 2: Multi-objective QA and WebShop interactive benchmark performance

| Benchmark | Metric | Qwen2.5 Base | MEM1 Baseline | **MMPO (Ours)** | Relative Gain |
|---|---|---|---|---|---|
| Multi-Obj QA (2-Obj) | EM / F1 | 0.268 / 0.366 (7B) | 0.709 / 0.838 | **0.725 / 0.852** | +0.016 / +0.014 |
| Multi-Obj QA (8-Obj) | EM / F1 | 0.870 / 1.100 (7B) | 1.870 / 2.310 | **2.150 / 2.630** | +0.280 / +0.320 |
| Multi-Obj QA (16-Obj) | EM / F1 | 0.165 / 0.213 (7B) | 1.970 / 2.390 | **2.430 / 2.840** | +0.460 / +0.450 |
| WebShop Environment | Avg. Reward | 18.42 (7B) | 70.87 | **77.25** | **+6.38** |

### Ablation Study
Ablations on RULER-HotpotQA (56K context, Qwen2.5-7B) assess anchor probe architectures and alternative proxy reward signals:

Table 3: Anchor question probe ablation (RULER-HQA 56K)

| Probe Configuration | Accuracy (%) | Pearson Correlation ($r$) with Accuracy | Note |
|---|---|---|---|
| Outcome Only | 80.47 | – | Standard RLVR without intermediate supervision |
| Direct-answer probe | 78.17 | -0.54 | Rewards premature certainty, inducing hallucinations |
| Gap-only probe | 82.02 | -0.62 | Probes missing evidence only, neglecting progress tracking |
| **Progress + Gap (Ours)** | **82.98** | **-0.68** | **Full design balancing known state and remaining gaps** |

Table 4: Intermediate proxy signal comparison (56K context)

| Candidate Proxy Signal | Correlation with Accuracy ($|r|$) | Task Accuracy (%) | Note |
|---|---|---|---|
| Selected-token NLL (no anchor $q$) | 0.41 | 79.12 | Reflects generation fluency rather than state uncertainty |
| Memory Length | 0.22 | 79.84 | Heuristic length penalty discards critical information |
| Random-question entropy | 0.31 | 80.05 | Cannot ground to task-specific trajectory semantics |
| **Belief Entropy $\widehat{\mathcal{H}}_{\text{BE}}$ (Ours)** | **0.68** | **82.98** | **Highest correlation and strongest policy guidance** |

### Key Findings
- **Superior Long-Context Stability**: In the extreme 224K–3.5M context range, MMPO improves accuracy over RL-MemAgent by an average of +3.14% on Qwen2.5-7B and +3.12% on Qwen2.5-14B. At 3.5M tokens, MMPO-14B achieves 76.47% accuracy (+5.38% over baseline), retaining 93.1% of its 7K performance and proving effective noise suppression.
- **Amplified Returns on Multi-Goal Horizons**: On Multi-objective QA, expanding horizons from 2 to 16 objectives widens MMPO's F1 margin over MEM1 from +0.014 to +0.450, confirming that dense belief supervision is especially critical when tracking complex unresolved constraints.
- **Preventing Premature Confidence**: Directly rewarding low entropy on a final-answer probe degrades accuracy from 80.47% to 78.17%, as it encourages unjustified certainty before sufficient evidence is accumulated. In contrast, the dual progress+gap probe exposes unresolved uncertainty, steering the agent toward disciplined evidence aggregation.

## Highlights & Insights
- **Grounding Agent Memory in POMDP Belief Preservation**: Transcends heuristic summarization by demonstrating mathematically that long-horizon memory degradation arises from posterior mixture and belief drift, providing a principled mutual-information objective.
- **Lightweight Self-Supervised Metacognitive Probing**: Requires no expensive step-level human annotations or auxiliary Critic networks, extracting dense learning signals purely through token predictive entropy on a dedicated anchor question.
- **Favorable Compute Profile**: Incurs only ~12% wall-clock overhead during training backpropagation with identical peak GPU memory, and introduces zero computational overhead during standard inference decoding.

## Limitations & Future Work
- **Authors' Stated Limitations**: Belief Entropy acts as an empirical proxy rather than an exact measurement of latent state entropy; its efficacy depends on probe quality and model calibration under distribution shifts.
- **Task-Specific Anchor Prompts**: The anchor phrasing differs across QA and tool-use environments; designing dynamic, task-adaptive anchor prompts for arbitrary open-ended domains remains an open challenge.
- **Future Directions**: Exploring contrastive memory perturbations or cross-trajectory consistency to heighten sensitivity to catastrophic forgetting in non-stationary environments.

## Related Work & Insights
- **vs MemAgent / MEM1**: Prior memory-augmented agents train recurrent memory policies using terminal outcome RLVR, leaving intermediate summarization vulnerable to drift; MMPO preserves existing execution architectures while injecting intermediate belief-entropy supervision to resolve credit assignment.
- **vs PRMs (Process Reward Models)**: Traditional step-level verifiers require expensive step annotations or external teacher models that generalize poorly across domains; MMPO generates self-supervised intrinsic rewards directly via the policy model itself.
- **vs Policy Entropy Regularization**: Standard entropy regularization applies uniform penalties across all action tokens to balance exploration; MMPO targets cognitive uncertainty specifically within memory summaries via Sigmoid-scaled advantages.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates agent memory collapse through POMDP belief deviation and introduces metacognitive Belief Entropy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 7K–3.5M tokens, multi-objective horizons, and real-world WebShop environments.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations connecting information theory to practical RL algorithms.
- Value: ⭐⭐⭐⭐⭐ Delivers an efficient, plug-and-play training recipe for mitigating lost-in-the-middle degradation in long-horizon LLM agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen.md)
- [\[NeurIPS 2026\] PROBE: Learning to Audit Policy Compliance in Tool-Using LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/probe_learning_to_audit_policy_compliance_in_tool_using_llm_agents/)
- [\[NeurIPS 2026\] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents](trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents.md)

</div>

<!-- RELATED:END -->
