---
title: >-
  [Paper Note] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][Self-Distillation] Skill-SD summarizes an agent's historical interaction trajectories into compact natural language skills that condition only a privileged teacher during training, utilizing an importance-weighted reverse-KL loss and dynamic parameter synchronization to internalize strategic guidance into an on-policy student without inference-time retrieval overhead.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Self-Distillation"
  - "Reinforcement Learning"
  - "Skill Conditioning"
  - "Cross-Prompt Reverse KL"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2604.10674](https://arxiv.org/abs/2604.10674)  
**OpenReview**: [https://openreview.net/forum?id=ZeThM3k7x0](https://openreview.net/forum?id=ZeThM3k7x0)  
**Code**: [https://skill-sd.github.io](https://skill-sd.github.io)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Self-Distillation, Reinforcement Learning, Skill Conditioning, Cross-Prompt Reverse KL  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents/)  

## TL;DR
Skill-SD summarizes an agent's historical interaction trajectories into compact natural language skills that condition only a privileged teacher during training, utilizing an importance-weighted reverse-KL loss and dynamic parameter synchronization to internalize strategic guidance into an on-policy student without inference-time retrieval overhead.

## Background & Motivation
Reinforcement learning (RL) has emerged as the prevailing post-training paradigm for multi-turn interactive large language model (LLM) agents. Operating through ReAct-style trajectories that interleave reasoning traces with external tool executions, these agents navigate complex software environments, manipulate web interfaces, and solve multi-step planning tasks. However, long-horizon agent tasks are inherently characterized by delayed, sparse feedback—often providing only a binary success indicator at the terminal state. This scarcity makes credit assignment notoriously sample-inefficient, failing to signal which specific decisions or tokens across dozens of interactive steps genuinely advanced task progress.

On-policy self-distillation (OPSD) mitigates this limitation by supplying dense token-level supervision from a privileged teacher that shares the student's architecture. Nonetheless, prior self-distillation methods have been largely restricted to domains with unique, deterministic ground-truth answers such as mathematical problem solving and code generation, where a single reference solution naturally acts as static privileged information. Multi-turn agent tasks inherently exhibit multi-modal solution manifolds: an API coordination goal or a spatial puzzle can typically be resolved through diverse viable action trajectories. Forcing the teacher model to imitate a single static sequence restricts exploration and overconstrains policy optimization, whereas naively injecting past historical reflections directly into the student prompt introduces behavior-target mismatch, inflates context overhead, and creates brittle runtime retrieval dependencies.

To resolve these tensions, this paper proposes leveraging the agent's own past rollouts as dynamic, high-level strategic supervision that informs only the teacher branch during training while keeping the student operating under plain task instructions. **Core Idea: Asynchronously synthesize multi-turn trajectories into compact skills encompassing successful behaviors, failure modes, and workflows, conditioning only a dynamic teacher during training and transferring this guidance via an importance-weighted reverse-KL loss to internalize procedural reasoning into an autonomous, retrieval-free student.**

## Method

### Overall Architecture
The Skill-SD framework coordinates a cyclic training loop comprising four tightly coupled stages: on-policy exploration, asynchronous skill synthesis, dual-perspective re-scoring, and joint policy optimization. During rollout, the student policy samples multi-turn action trajectories conditioned strictly on the unaugmented task prompt and receives environment completion-rate rewards. Completed rollouts are asynchronously summarized into structured natural language skills and indexed in a per-task UCB buffer. For each rollout token sequence, forward passes compute action log-probabilities under both the plain student prompt and the skill-augmented teacher prompt. Finally, the student is optimized using a combined objective of trajectory-level GRPO advantage weighting and token-level importance-weighted self-distillation (SDL) loss, followed by periodic parameter synchronization from the updated student to the teacher.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Prompt x"] --> B["On-policy Student Rollout<br/>Sample trajectories under plain prompt"]
    B --> C["Environment Verification<br/>Compute completion rate reward R"]
    B --> D["Asynchronous Trajectory Synthesis<br/>Extract success / mistake / workflow skills"]
    D --> E["UCB Skill Buffer Retrieval<br/>Select optimal task guidance S(x)"]
    E --> F["Dual-Perspective Forward Re-scoring<br/>Student plain view vs Teacher skill view"]
    C & F --> G["Importance-Weighted Reverse KL & GRPO Update<br/>Unbiased gradient step & dynamic teacher sync"]
    G -->|Synchronize weights| B
```

### Key Designs

**1. Skill as Dynamic Teacher Signal: Preserving Solution Diversity and Eliminating Inference Dependencies**

Unlike rigid trajectory cloning, real-world agent interactions encompass extensive action flexibility. Skill-SD compresses completed trajectories into modular tripartite representations: $e = \mathrm{Analyze}(\tau, x) = (e_{\text{success}}, e_{\text{mistake}}, e_{\text{workflow}})$. These skills capture what actions succeeded, what pitfalls caused premature task termination, and what high-level execution stages should be prioritized. During training, a lightweight UCB1 bandit policy selects the top-performing skill $S(x)$ balancing the historical empirical reward $\bar{r}(e)$ against selection frequency $n(e)$. Crucially, the retrieved skill context $x \oplus S(x)$ is exposed exclusively to the teacher model $\pi_{\bar{\theta}}^{\text{tea}}$, while the student $\pi_\theta^{\text{stu}}$ continues to generate trajectories strictly from the original prompt $x$. This asymmetric privilege prevents the student from developing external context reliance, effectively compiling deliberate strategic reasoning into fast intuitive weights without needing runtime search or retrieval engines.

**2. Importance-Weighted Reverse-KL Loss: Correcting Per-Token Gradient Bias under Cross-Prompt Shift**

In self-distillation architectures where the teacher and student share parameter weights but differ in prompt conditioning, the evaluation of student tokens under the teacher distribution introduces an implicit off-distribution mismatch. While the $k_3(\ell) = e^{-\ell} - 1 + \ell$ divergence formulation provides a non-negative, low-variance estimate of reverse KL, recent findings establish that directly differentiating bare $k_3$ yields biased per-token gradients. Letting the student-to-teacher log-ratio be $\ell_{i,t} = \log \pi_\theta^{\text{stu}}(y_{i,t} \mid x, y_{i,<t}) - \log \pi_{\bar{\theta}}^{\text{tea}}(y_{i,t} \mid x \oplus S(x), y_{i,<t})$, Skill-SD derives an importance-weighted self-distillation loss:
$$
\mathcal{L}_{\text{SDL}}(\theta) = \frac{1}{N} \sum_{i=1}^{G} \sum_{t=1}^{T_i} \rho_{i,t}^{\text{on}} \left( e^{-\ell_{i,t}} - 1 + \ell_{i,t} \right), \quad \text{where} \quad \rho_{i,t}^{\text{on}} = \frac{\pi_\theta^{\text{stu}}(y_{i,t} \mid x, y_{i,<t})}{\operatorname{sg}\left(\pi_{\theta_{\text{old}}}^{\text{stu}}(y_{i,t} \mid x, y_{i,<t})\right)}.
$$
Through the stop-gradient product rule, the gradient analytically reduces to $\nabla_\theta (\rho_t^{\text{on}} \cdot k_3) = \rho_t^{\text{on}} \cdot s_\theta(y_t) \cdot \ell_t$, whose expectation under the rollout distribution rigorously equals $\nabla_\theta D_{\text{KL}}(\pi_\theta^{\text{stu}} \parallel \pi_{\bar{\theta}}^{\text{tea}})$. When the student aligns with the teacher on a given token ($\ell_t = 0$), the distillation gradient vanishes, providing intrinsic self-damping properties that prevent over-regularization on already mastered tokens.

**3. Dynamic Teacher Synchronization: Counteracting Distribution Drift and Mitigating Off-Policy Collapse**

As reinforcement learning optimizes student capabilities over successive iterations, a frozen teacher model inevitably suffers from representational lag, yielding stale target distributions that misguide gradient steps. Skill-SD periodically synchronizes teacher parameters from the active student checkpoint ($\bar{\theta} \leftarrow \theta$) at the start of each iteration, ensuring that privileged teacher guidance co-evolves with the student's frontier. Concurrently, ablation experiments demonstrate that trajectory generation must remain strictly student-owned (on-policy). When rollouts are generated by the skill-conditioned teacher (off-policy), the policy initially achieves deceptively high rewards but subsequently suffers severe mid-training divergence and collapse, particularly in irreversible environments where slight distributional shifts trigger unrecoverable states.

### Loss & Training
The complete optimization objective unifies macroscopic trajectory-level credit assignment with microscopic token-level probability shaping:
$$
\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{GRPO}}(\theta) + \lambda \mathcal{L}_{\text{SDL}}(\theta).
$$
The primary policy gradient term $\mathcal{L}_{\text{GRPO}}(\theta)$ normalizes advantages across a group of $G=4$ rollouts using fine-grained completion rates and applies asymmetric clipping boundaries ($\varepsilon_l=0.2, \varepsilon_h=0.28$) via DAPO to safeguard policy entropy. The auxiliary self-distillation term $\mathcal{L}_{\text{SDL}}(\theta)$ acts as a gentle regularizer governed by $\lambda = 0.001$, preventing teacher interference while providing low-variance directional guidance on multi-turn trajectories.

## Key Experimental Results

### Main Results
All models are evaluated on Qwen3-4B-Instruct-2507 across two diverse agentic environments: AppWorld (evaluating multi-app API chaining and error recovery across 57 development tasks) and Sokoban (evaluating long-horizon planning under irreversible spatial dynamics across 64 test levels). Evaluation metrics comprise pass@1 accuracy and task completion rate.

| Benchmark | Metric (%) | Base Model | Vanilla OPD | Vanilla GRPO | Skill-Augmented GRPO | Skill-SD (Ours) | Gain vs. GRPO |
|---|---|---|---|---|---|---|---|
| **AppWorld** | Accuracy (Acc.) | 8.8 | 22.8 | 50.9 | 42.1 | **64.9** | +14.0 |
| | Completion (Comp.) | 39.1 | 59.7 | 76.3 | 76.1 | **84.9** | +8.6 |
| **Sokoban** | Accuracy (Acc.) | 12.5 | 21.9 | 51.6 | 20.3 | **62.5** | +10.9 |
| | Completion (Comp.) | 32.0 | 37.5 | 68.8 | 37.5 | **71.1** | +2.3 |
| **Average** | Accuracy (Acc.) | 10.6 | 22.4 | 51.2 | 31.2 | **63.7** | +12.5 |
| | Completion (Comp.) | 35.6 | 48.6 | 72.5 | 56.8 | **78.0** | +5.5 |

### Ablation Study
The ablation isolates the impact of rollout sampling ownership (on-policy student vs. off-policy teacher) and teacher parameter status (dynamic synchronization vs. frozen parameters):

| Rollout Source | Teacher Update | AppWorld Acc. (%) | AppWorld Comp. (%) | Sokoban Acc. (%) | Sokoban Comp. (%) | Average Acc. (%) | Note |
|---|---|---|---|---|---|---|---|
| **On-policy (Student)** | **Dynamic (Ours)** | **64.9** | **84.9** | **62.5** | **71.1** | **63.7** | **Full model: stable convergence & highest accuracy** |
| On-policy (Student) | Frozen | 49.1 | 79.0 | 50.0 | 63.3 | 49.6 | Stable but plateaus early (-14.1% average accuracy) |
| Off-policy (Teacher)* | Frozen | 45.6 | 78.8 | 12.5 | 31.3 | 29.1 | Severe mid-training collapse, fails on irreversible tasks |
| Off-policy (Teacher)* | Dynamic | 42.1 | 76.5 | 10.9 | 32.0 | 26.5 | Synchronization cannot prevent off-policy ratio divergence |

*Asterisk indicates configurations that experienced training collapse mid-run; reported numbers reflect the highest checkpoint prior to divergence.

### Key Findings
- **Direct Skill Prompting Induces Severe Overfitting**: Prepending skills to the student's generation prompt (Skill-Augmented GRPO) leads to substantial performance degradation relative to Vanilla GRPO (42.1% vs. 50.9% on AppWorld; 20.3% vs. 51.6% on Sokoban). While training accuracy surges, validation metrics plummet, revealing that directly conditioning the policy on auxiliary text distracts spatial planning and damages generalization on unaugmented evaluation queries.
- **Off-Policy Instability Scales with Task Irreversibility**: Generating rollouts from the skill-conditioned teacher causes training collapse across both benchmarks. The breakdown is catastrophic in Sokoban (plunging to base model levels of 10.9%~12.5%) compared to AppWorld (retaining ~42%~45%), directly demonstrating that tasks with strict irreversibility are acutely vulnerable to behavior-target policy drift.
- **Optimal Balance via Low Distillation Weight**: Sweeping $\lambda \in \{0.0005, 0.001, 0.005, 0.01\}$ indicates that $\lambda = 0.001$ yields the optimal trade-off. Overly strong distillation ($\lambda \ge 0.01$) over-regularizes the policy toward the teacher and suppresses reward-driven exploration, whereas minimal distillation ($\lambda \le 0.0005$) deprives the student of token-level learning signals.

## Highlights & Insights
- **Decoupled Strategic Supervision**: By channeling high-level experiential abstractions exclusively through the training-time teacher, Skill-SD achieves a "System 2 reflection to System 1 intuition" compilation, preserving clean, autonomous test-time execution.
- **Rigorously Corrected Cross-Prompt KL Estimator**: Identifying the gradient bias inherent in naive $k_3$ differentiation, the paper constructs an importance-corrected surrogate whose analytical expectation mathematically restores the exact reverse-KL gradient under student sampling distributions.
- **Asynchronous Scalability**: Offloading the computational burden of natural language trajectory summarization to asynchronous background API workers ensures that external model inference latency is effectively hidden behind GPU forward-backward passes.

## Limitations & Future Work
- **Heuristic Bandit Retrieval**: Current skill selection relies on task-local UCB1 multi-armed bandit statistics without semantic embedding retrieval, which may constrain skill generalization across large-scale open-domain tasks.
- **Sampled-Token Distillation Approximations**: To fit long-horizon agent trajectories into GPU memory, the reverse-KL loss is computed solely over emitted tokens rather than full vocabulary distributions, omitting potentially informative probability mass shifts over unchosen actions.
- **Lack of Multi-Turn Sequence-Level Bounds**: The theoretical unbiasedness proofs are formulated at the per-token gradient level; extending these formulations to sequence-level KL guarantees under non-stationary, evolving teachers remains an open theoretical direction.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] Defense-as-Skill: Evolving Runtime Guard Skill for Skill-Augmented Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/defense_as_skill_evolving_runtime_guard_skill_for_skill_augmented_agents/)
- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)
- [\[NeurIPS 2026\] SkillMaster: Toward Autonomous Skill Mastery in LLM Agents](skillmaster_toward_autonomous_skill_mastery_in_llm_agents.md)

</div>

<!-- RELATED:END -->
