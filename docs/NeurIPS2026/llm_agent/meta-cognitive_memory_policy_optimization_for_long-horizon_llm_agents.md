---
title: >-
  [Paper Note] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents
description: >-
  [NeurIPS 2026][llm_agent][Belief Entropy] Addresses belief deviation and credit assignment challenges in memory-augmented LLM agents via meta-cognitive Belief Entropy process rewards.
tags:
  - NeurIPS 2026
  - llm_agent
  - Belief Entropy
  - Process Supervision
  - POMDP
date: 2026-12-01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/meta-cognitive_memory_policy_optimization_for_long-horizon_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/meta-cognitive_memory_policy_optimization_for_long-horizon_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30159](https://arxiv.org/abs/2605.30159)  
**Area**: LLM Agent  
**Keywords**: Long-Horizon LLM Agents, Memory Policy Optimization, Belief Entropy, Process Supervision, POMDP  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/meta-cognitive_memory_policy_optimization_for_long-horizon_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/meta-cognitive_memory_policy_optimization_for_long-horizon_llm_agents/)  

## TL;DR
To tackle credit assignment issues and belief deviation caused by semantic noise accumulation in recursive memory summarization, this paper proposes Metacognitive Memory Policy Optimization (MMPO), introducing a self-supervised Belief Entropy signal as fine-grained intermediate supervision to stabilize reasoning across context lengths up to 3.5M tokens.

## Background & Motivation
Large Language Models (LLMs) deployed in long-horizon interactive environments face severe constraints from physical context windows and the pervasive "lost-in-the-middle" attention degradation. To overcome these limitations, memory-augmented agents have emerged as a dominant architecture, continuously compressing unbounded interaction histories into compact, bounded textual summaries. However, current memory policies are almost exclusively trained using Reinforcement Learning with Verifiable Rewards (RLVR) based solely on terminal task success or failure. This sparse outcome-based feedback creates a severe credit assignment bottleneck: it cannot localize intermediate points where memory fidelity breaks down, allowing recursive summaries to progressively discard critical details and accumulate semantic noise, ultimately triggering cascading hallucinations and long-horizon reasoning collapse.

The fundamental root of this failure lies in belief deviation under a Partially Observable Markov Decision Process (POMDP) formulation. In summary-based agent workflows, the bounded textual memory replaces the full historical trajectory as the sole decision-making context, thereby inducing an internal probabilistic estimate over latent environment states—termed the summary-induced belief. When recursive compression introduces ambiguities, entity confusions, or omitted observations, this summary-induced belief drifts sharply away from the ground-truth task state. Sparse terminal outcomes fail to supervise the clarity and fidelity of these intermediate beliefs, making long-horizon stability impossible to ensure.

The key to resolving this dilemma is shifting intermediate memory optimization from coarse trajectory success toward intermediate belief preservation, which formally equates to minimizing the conditional entropy of the unobservable latent task state given the summary. Because latent states cannot be directly observed in open-ended agent tasks, this paper draws inspiration from cognitive metacognitive monitoring to probe the model's intrinsic state uncertainty through its memory. **Core idea: introduce Belief Entropy—measured via the token-level predictive entropy of responses to a dual-probe task-state anchor question—as a practical self-supervised proxy for summary-induced belief clarity, and optimize memory policies via Metacognitive Memory Policy Optimization (MMPO) with Sigmoid-normalized dense sub-trajectory rewards and group-relative advantage estimation.**

## Method

### Overall Architecture
MMPO introduces dense process supervision at the level of intermediate textual summaries without modifying the underlying memory workflow or downstream execution policies. At each turn, the memory policy takes the prior summary and the latest environment observation to produce an updated compact summary. During training, the framework queries the model with an anchor question grounded in the current memory, calculating the token-level predictive entropy across the generated answer to yield the Belief Entropy proxy. Sub-trajectory rewards combine normalized Belief Entropy penalties with the final verifiable outcome, and turn-level advantages are aggregated across overlapping sub-trajectories via group-relative estimation (GRPO) to update the memory policy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Input & Multi-Turn Observations"] --> B["Metacognitive Anchor Probing<br/>Prompt memory with dual-probe question"]
    B --> C["Belief Entropy Proxy Estimation<br/>Compute token-level predictive entropy"]
    C --> D["Sigmoid-Normalized Sub-Trajectory Reward<br/>Fuse intermediate belief reward with terminal outcome"]
    D --> E["Turn-Level Advantage Aggregation<br/>Average group-standardized advantages across sub-trajectories"]
    E --> F["Policy Update<br/>Clipped PPO objective with KL penalty"]
```

### Key Designs
**1. Metacognitive Anchor Probing: Mapping Unobservable Latent State Uncertainty to Observable Response Entropy**

Because true environmental states $s_t$ in open-ended POMDPs are unobservable, directly minimizing the state conditional entropy $H(s_t \mid m_t)$ is intractable. MMPO solves this by introducing a state-probing anchor question $q$. Based on the conditional entropy chain rule $H(y \mid m_t, q) = H(y \mid m_t, q, s_t) + I(y; s_t \mid m_t, q)$, the second term directly reflects the residual state uncertainty exposed through the response. A dual-probe design is adopted: for question answering, asking "Based on current memory, what is our task progress and what information is still needed?"; for tool-use tasks, asking "Based on current memory, what is our task progress and what steps remain?" The progress query tests the current state estimate, while the gap query probes unresolved uncertainty. When memory is informative and complete, the response distribution sharply concentrates; when memory is ambiguous, response entropy increases significantly.

**2. Belief Entropy Proxy Estimation: Efficient Self-Supervised Token-Level Predictive Entropy**

To quantify response uncertainty with minimal overhead, the model greedily generates an answer sequence $y^* = (y^*_1, \dots, y^*_L)$ to the anchor probe, computing the empirical Belief Entropy estimator across the candidate vocabulary token set $\mathcal{V}_\ell$:

$$\widehat{\mathcal{H}}_{\mathrm{BE}}(m_t) = \frac{1}{|y^*|} \sum_{\ell=1}^{|y^*|} \left[ -\sum_{v \in \mathcal{V}_\ell} \tilde{\pi}_{\mathrm{LLM}}(v \mid m_t, q, y^*_{<\ell}) \log \tilde{\pi}_{\mathrm{LLM}}(v \mid m_t, q, y^*_{<\ell}) \right]$$

This self-supervised signal requires no ground-truth annotations or external critic models. Empirical validation demonstrates that total entropy reduction across a trajectory exhibits a strong negative correlation ($r = -0.684$) with final task accuracy, validating it as a reliable indicator of memory quality.

**3. Sigmoid-Normalized Sub-Trajectory Dense Rewards: Mitigating Scale Mismatch and Anchoring to Task Success**

Directly adding unbounded negative entropy to bounded outcome rewards ($-\alpha \cdot \mathcal{H}_{\mathrm{BE}} + r_{\mathrm{final}}$) leads to numerical instability and reward scale imbalance across tasks. MMPO applies a Sigmoid transformation to constrain the negative entropy term within $(0, 1)$, combining it with the terminal outcome reward $r_{\mathrm{final}} \in [0, 1]$ (e.g., token-level F1 score or success indicator):

$$R_k^{(i)} = \alpha \cdot \sigma\big(-\mathcal{H}_{\mathrm{BE}}(m_k^{(i)})\big) + r_{\mathrm{final}}^{(i)}$$

This formulation explicitly penalizes summaries that induce high epistemic uncertainty while keeping optimization anchored to final task success, preventing the policy from settling into ungrounded low-entropy degenerate states.

**4. Turn-Level Advantage Aggregation: Group-Relative Normalization without Value Models**

To avoid the training instability of a learned critic network, MMPO employs Group Relative Advantage Estimation across $G$ sampled trajectories per task at identical depth $k$, standardizing sub-trajectory rewards to obtain $\hat{A}_k^{(i)} = (R_k^{(i)} - \text{mean}(R_k)) / \text{std}(R_k)$. Because summary $m_t$ serves as the shared context for all subsequent steps $k \in \{t, \dots, T\}$, its cumulative quality is captured by averaging the advantages of all overlapping future sub-trajectories:

$$A_t^{(i)} = \frac{1}{T - t + 1} \sum_{k=t}^{T} \hat{A}_k^{(i)}$$

This aggregation provides precise credit assignment: a memory summary is positively reinforced only if it consistently sustains clearer, lower-entropy beliefs and promotes higher goal attainment across subsequent steps compared to alternatives in the group.

### Loss & Training
The memory policy $\pi_\theta$ is optimized using the clipped PPO surrogate objective distributed over summary tokens $w_j \in m_t$, regularized by a KL divergence penalty against reference policy $\pi_{\mathrm{ref}}$:

$$\mathcal{J}_{\text{MMPO}}(\theta) = \mathbb{E}\left[\sum_{t=1}^{T}\sum_{j=1}^{L} \min\Big(\rho_{t,j}(\theta)A_t^{(i)},\, \text{clip}(\rho_{t,j}(\theta), 1-\epsilon, 1+\epsilon)A_t^{(i)}\Big)\right] - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$

Training hyperparameters use group size $G=16$, rollout batch size of 128 trajectories (8 prompts $\times$ 16 samples), AdamW optimizer with learning rate $1 \times 10^{-6}$, KL coefficient $\beta = 1 \times 10^{-3}$, and Belief Entropy reward weight $\alpha = 0.5$. Calculating Belief Entropy introduces only one additional forward pass per turn during training (adding ~12% wall-clock training overhead with zero increase in peak GPU memory), and can be entirely omitted during inference.

## Key Experimental Results

### Main Results
On the RULER-HotpotQA benchmark spanning extreme context scaling from 7K to 3.5M tokens, MMPO is compared against native long-context models and the outcome-based RL-MemAgent baseline.

| Model | 7K | 56K | 224K | 896K | 1.75M | 3.5M |
|---|---|---|---|---|---|---|
| QwenLong-L1-32B | 72.66 | 60.94 | 17.19 | 11.72 | N/A | N/A |
| Qwen2.5-14B-1M | 60.16 | 57.03 | 37.50 | 0.00 | N/A | N/A |
| RL-MemAgent-7B | 81.25 | 80.47 | 75.78 | 74.22 | 77.34 | 71.88 |
| **MMPO-7B (Ours)** | **82.38** | **82.98** | **79.56** | **79.69** | **78.91** | **75.22** |
| RL-MemAgent-14B | 80.47 | 83.59 | 77.34 | 75.78 | 78.91 | 71.09 |
| **MMPO-14B (Ours)** | **82.16** | **83.75** | **80.59** | **80.69** | **79.77** | **76.47** |

Evaluation on multi-objective QA and WebShop interactive environments under the MEM1 evaluation protocol:

| Benchmark / Setting | Metric | MMPO (Ours) | Strong Baseline (MEM1 Series) | Gain / Observation |
|---|---|---|---|---|
| Multi-objective QA (2-Objective) | EM / F1 | **0.725 / 0.852** | 0.709 / 0.838 (MEM1-QA) | Steady gains on basic tracking |
| Multi-objective QA (8-Objective) | EM / F1 | **2.15 / 2.63** | 1.87 / 2.31 (MEM1-QA) | Substantial gains over longer horizons |
| Multi-objective QA (16-Objective) | EM / F1 | **2.43 / 2.84** | 1.97 / 2.39 (MEM1-QA) | Strongest robustness against information loss |
| WebShop (Tool Use / Interactive) | Avg. Reward | **77.25** | 70.87 (MEM1-WebShop) | +6.38 reward points in complex actions |

### Ablation Study
Ablation of anchor question designs and proxy signals on RULER-HotpotQA (Qwen2.5-7B, 56K context length):

| Reward Configuration / Probe | Accuracy (%) | Corr. $\|r\|$ with Acc. | Key Insight |
|---|---|---|---|
| Outcome Only | 80.47 | — | Standard sparse RLVR baseline |
| Direct-answer probe | 78.17 | 0.54 | Encourages premature certainty, degrading accuracy |
| Gap-only probe | 82.02 | 0.62 | Exposes unresolved evidence, noticeably improving quality |
| **Progress + gap (Default)** | **82.98** | **0.68** | **Jointly probes state progress & residual uncertainty; best** |
| Alt Proxy: Token NLL (no anchor) | 79.12 | 0.41 | Generic model confidence fails to probe state uncertainty |
| Alt Proxy: Memory length | 79.84 | 0.22 | Length heuristic shows weak correlation with true quality |

### Key Findings
- In extreme long-context scaling (224K to 3.5M tokens), MMPO delivers an average accuracy gain of +3.14% on 7B and +3.12% on 14B models over RL-MemAgent, peaking at a +5.38% improvement at 3.5M length and maintaining 97.1% baseline performance even at 1.75M tokens.
- Probing directly for the final answer hurts performance (dropping from 80.47% to 78.17%), because penalizing answer entropy early in a trajectory rewards false confidence before sufficient evidence is gathered. The dual-probe "progress + gap" format successfully circumvents this pathology.

## Highlights & Insights
- Formulates memory-augmented agent optimization through POMDP belief preservation, providing an information-theoretic grounding that connects intermediate summary conditional entropy to latent state mutual information.
- Leverages the LLM's own autoregressive predictive entropy over structured anchor questions as an intrinsic "metacognitive" probe, circumventing the massive engineering and data annotation overhead of external process reward models (PRMs).
- Combines Sigmoid bounded normalization with group-relative advantage aggregation across overlapping sub-trajectories, offering an elegant, plug-and-play process supervision framework applicable to diverse memory architectures like MemAgent and MEM1.

## Limitations & Future Work
- The effectiveness of Belief Entropy relies on handcrafted dual-probe templates tailored to specific task categories (QA vs. tool use). Designing adaptive, self-evolving metacognitive anchor questions for arbitrary unconstrained tasks remains an open challenge.
- If the underlying model suffers from deep-seated factual hallucinations, it can exhibit high confidence in erroneous memories, potentially decoupling low Belief Entropy from objective factual correctness.
- Promising future directions include generalizing Belief Entropy supervision to lifetime lifelong memory retention and using it to guide selective memory eviction in external vector stores.

## Related Work & Insights
- **vs MemAgent / MEM1**: While prior memory architectures establish recursive compression workflows, their policy learning relies on sparse outcome signals. MMPO introduces dense intermediate belief-quality feedback, directly solving the long-horizon credit assignment dilemma without altering the inference pipeline.
- **vs Process Reward Models (PRMs / PRIME)**: Unlike traditional PRMs that verify step-by-step mathematical reasoning using separate reward models or expensive per-step annotations, MMPO uses internal predictive entropy on metacognitive probes, incurring only ~12% training overhead and no extra model weights.
- **vs Belief Deviation in LLM Agents**: While previous works address belief deviation primarily during action execution, MMPO targets the textual memory representation itself, demonstrating that preserving high mutual information between summaries and latent states is essential for preventing long-horizon collapse.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of POMDP belief preservation and self-supervised metacognitive entropy probing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 7K–3.5M context scaling, multi-objective QA, WebShop, and meticulous probe ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical framing, intuitive narrative flow, and clear experimental validation.
- Value: ⭐⭐⭐⭐⭐ Provides a lightweight, highly generalizable process optimization paradigm for long-horizon autonomous agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents.md)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)
- [\[NeurIPS 2026\] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents](trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents.md)

</div>

<!-- RELATED:END -->
