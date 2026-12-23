---
title: >-
  [Paper Note] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][Multi-turn Agents] Addressing the challenges of sparse rewards and non-unique solution paths in multi-turn LLM agents, Skill-SD abstracts the agent's historical trajectories into dynamic natural-language skills to condition a synchronized teacher model, leveraging an importance-weighted reverse-KL loss for gradient-correct per-token self-distillation while leaving the student free of retrieval dependence at inference.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Multi-turn Agents"
  - "Self-Distillation"
  - "Reinforcement Learning"
  - "GRPO"
  - "Privileged Information"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2604.10674](https://arxiv.org/abs/2604.10674)  
**Code**: [https://skill-sd.github.io](https://skill-sd.github.io)  
**Area**: LLM Agent  
**Keywords**: Multi-turn Agents, Self-Distillation, Reinforcement Learning, GRPO, Privileged Information  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents/)  

## TL;DR
Addressing the challenges of sparse rewards and non-unique solution paths in multi-turn LLM agents, Skill-SD abstracts the agent's historical trajectories into dynamic natural-language skills to condition a synchronized teacher model, leveraging an importance-weighted reverse-KL loss for gradient-correct per-token self-distillation while leaving the student free of retrieval dependence at inference.

## Background & Motivation
Reinforcement learning (RL) has become the dominant paradigm for post-training multi-turn interactive LLM agents. Operating through ReAct-style loops that interleave reasoning steps with external tool execution, these agents have demonstrated impressive performance across API coordination, web navigation, and sequential planning tasks under frameworks such as Group Relative Policy Optimization (GRPO). However, in realistic long-horizon interactive environments, feedback signals are notoriously delayed and sparse—often reducing to a terminal binary success indicator after dozens of interaction turns. Such coarse rewards provide virtually no token-level credit assignment, severely bottlenecking sample efficiency and causing policy updates to flounder during long-horizon exploration.

On-policy self-distillation (OPSD) offers a promising remedy by supplying dense token-level guidance from a privileged teacher without incurring the cost of a separate teacher model. Yet, directly translating self-distillation to multi-turn agent environments exposes two fundamental roadblocks. First, unlike mathematical problem-solving or code synthesis where solutions converge toward a unique ground-truth answer, agentic tasks admit a rich diversity of valid trajectory paths (e.g., fulfilling a user request via different API sequences). Conditioning a teacher on any single fixed reference execution unnecessarily constrains student exploration; conversely, prompting the agent directly with retrieved past experiences at test time creates a brittle dependency on external memory retrieval and introduces severe distribution shift when retrieval falters. Second, when teacher and student share underlying network parameters but are conditioned on disparate prompts, naively optimizing standard self-distillation alongside policy gradient objectives induces severe gradient bias and distribution mismatch, frequently culminating in catastrophic training collapse.

The critical insight of this work is that the privileged knowledge required for multi-turn agent tasks should capture abstract strategic principles—what succeeded, what failed, and recommended workflows—rather than prescriptive token sequences, and this signal should strictly guide the teacher during training rather than the student at test time. **Core idea: turn the agent's own interaction trajectories into compact natural-language skills that dynamically condition only a synchronized teacher model, while the student explores under plain task prompts and internalizes the strategic guidance via an importance-weighted reverse-KL distillation loss.**

## Method

### Overall Architecture
The Skill-SD architecture is organized around a four-stage cyclic pipeline: on-policy student exploration, asynchronous skill summarization, dual-stream re-scoring, and joint gradient optimization. During each training iteration, the student interacts with the interactive environment conditioned purely on the plain task instruction, generating on-policy rollouts and collecting task-level completion rewards. In parallel, completed trajectories are dispatched asynchronously to an auxiliary summarizer that distills them into structured natural-language skills deposited into a per-task UCB-indexed skill repository. To update the policy, the exact action token sequences from the student rollouts are re-scored twice: once under the student's plain prompt and once under the teacher's skill-augmented prompt. Finally, the student policy is updated by combining a student-centered GRPO objective for macro-level trajectory reinforcement with an importance-weighted self-distillation (SDL) objective for micro-level token probability redistribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Prompt x<br/>Clean prompt without skills"] --> B["On-policy Student Rollout<br/>Group trajectories + environment rewards"]
    B --> C["Asynchronous Skill Summarization<br/>Extract success/mistake/workflow triples"]
    B --> D["Cross-Prompt Dual-Stream Re-scoring<br/>Clean student stream vs skill-augmented teacher"]
    C -->|Dynamic UCB retrieval S(x)| D
    D --> E["Importance-Weighted Reverse-KL Loss<br/>Correct per-token gradient bias"]
    D --> F["Student-Centered GRPO Policy Gradient<br/>Asymmetric clipping + group advantage"]
    E --> G["Joint Multi-Objective Parameter Update<br/>Dynamic teacher synchronization"]
    F --> G
```

### Key Designs

**1. Skills as Teacher-Exclusive Dynamic Privileged Information: Decoupling Strategy from Student Exploration**
Directly injecting retrieved experience into the agent's prompt during rollouts creates a severe training-inference discrepancy: the model learns to rely heavily on explicit in-context hints, collapsing when evaluated under bare prompts. Skill-SD adopts the learning-using-privileged-information framework by structuring trajectories into concise natural-language triples $e = (e_{\text{success}}, e_{\text{mistake}}, e_{\text{workflow}})$. Crucially, these skills $S(x)$ are appended exclusively to the teacher's input prompt $x \oplus S(x)$ during the re-scoring phase; the student always samples actions and operates at inference time under the pristine prompt $x$. To effectively navigate the skill buffer without manual curation, tasks utilize a task-local Upper Confidence Bound (UCB) selection policy:
$$\mathrm{score}(e) = \bar{r}(e) + c\sqrt{\frac{\ln N_{\text{ucb}}}{n(e)}}$$
where newly generated skills ($n(e)=0$) receive strict priority. By letting skills guide the teacher's internal probability distribution rather than freezing a canonical token trace, the teacher supplies informed yet flexible token-level supervision, leaving the student free to discover novel solution paths.

**2. Importance-Weighted Reverse-KL Loss: Correcting Per-Token Gradient Bias under Cross-Prompt Mismatch**
Because the teacher and student evaluate identical rollout tokens under different prompt prefixes, their output distributions exhibit an intrinsic discrepancy akin to off-policy learning. Recent analyses establish that naively taking gradients through the widely adopted $k_3$ divergence estimator $k_3(\ell) = e^{-\ell} - 1 + \ell$ produces mathematically biased gradients. To establish an unbiased self-evolution signal, Skill-SD derives an importance-weighted self-distillation (SDL) loss:
$$\mathcal{L}_{\text{SDL}}(\theta) = \frac{1}{N}\sum_{i=1}^{G}\sum_{t=1}^{T_{i}}\rho_{i,t}^{\text{on}}\left(e^{-\ell_{i,t}} - 1 + \ell_{i,t}\right)$$
where $\ell_{i,t} = \log\pi_{\theta}^{\text{stu}}(y_{i,t}\mid x, y_{i,<t}) - \log\pi_{\bar{\theta}}^{\text{tea}}(y_{i,t}\mid x, S(x), y_{i,<t})$ represents the student-to-teacher log-ratio, and $\rho_{i,t}^{\text{on}} = \frac{\pi_{\theta}^{\text{stu}}(y_{i,t}\mid x, y_{i,<t})}{\operatorname{sg}(\pi_{\theta_{\text{old}}}^{\text{stu}}(y_{i,t}\mid x, y_{i,<t}))}$ provides the crucial importance weighting with a stop-gradient denominator matching the true sampling policy. Proposition 2 in the paper proves that differentiating $\rho_t^\mu \cdot k_3(\ell_t)$ yields $\rho_t^\mu \cdot s_\theta(y_t) \cdot \ell_t$, whose mathematical expectation under the sampling policy precisely equals the true reverse-KL gradient $\nabla_\theta D_{\mathrm{KL}}(q_\theta \parallel p)$. This guarantees gradient correctness and ensures stable token-level probability shaping.

**3. Dynamic Teacher Synchronization and Dual-Scale Joint Optimization: Preventing Premature Stagnation and Drift**
In interactive reinforcement learning, allowing an off-policy teacher to control rollouts inevitably causes the sampling distribution to drift away from the student, leading to variance explosion in importance ratios and rapid training collapse. Conversely, maintaining a static frozen teacher causes the guidance signal to become an outdated bottleneck as the student surpasses the teacher's initial capability. Skill-SD resolves this by coupling on-policy student rollouts with dynamic teacher synchronization: the teacher parameters $\bar{\theta}$ are refreshed from the active student checkpoint $\theta$ at every iteration, ensuring that the privileged guidance co-evolves alongside the student's growing reasoning capability. The composite training objective balances macro- and micro-level feedback:
$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{GRPO}}(\theta) + \lambda\mathcal{L}_{\text{SDL}}(\theta)$$
Here, $\mathcal{L}_{\text{GRPO}}$ utilizes asymmetric DAPO clipping to prevent entropy collapse and dictates which trajectories should be reinforced based on scalar environmental returns, while $\mathcal{L}_{\text{SDL}}$ acts as a gentle regularizer ($\lambda=0.001$). The distillation gradient naturally vanishes when student and teacher agree ($\ell_t = 0$), acting as an intrinsic self-damping mechanism.

### Loss & Training
The framework is implemented on the verl backend with Token-In-Token-Out (TITO) execution to prevent tokenization artifacts across multi-turn dialog boundaries. Token-mean reduction aggregates both GRPO and SDL objectives over valid action tokens. Hyperparameters set group size $G=4$, learning rate $\eta=1\times 10^{-6}$ with AdamW, asymmetric clipping bounds $\varepsilon_l=0.2, \varepsilon_h=0.28$, advantage normalization $\varepsilon=1\times 10^{-8}$, and UCB coefficient $c=\sqrt{2}$. Trajectory summarization is handled asynchronously by Seed1.8 in the background, incurring negligible wall-clock overhead.

## Key Experimental Results

### Main Results
Evaluation is conducted on two distinct agentic benchmarks: AppWorld (complex multi-application API orchestration) and Sokoban (deliberative spatial planning under high irreversibility), using Qwen3-4B-Instruct-2507 as the foundation model. Metrics include pass@1 accuracy (Acc. %) and dense completion rate (Comp. %):

| Benchmark | Metric | Base Model | Vanilla OPD | Vanilla GRPO | Skill-Aug. GRPO | Skill-SD (Ours) | Absolute Gain vs GRPO |
|-----------|--------|------------|-------------|--------------|-----------------|-----------------|----------------------|
| **AppWorld** | Accuracy (Acc. %) | 8.8 | 22.8 | 50.9 | 42.1 | **64.9** | **+14.0%** |
| | Completion (Comp. %) | 39.1 | 59.7 | 76.3 | 76.1 | **84.9** | **+8.6%** |
| **Sokoban** | Accuracy (Acc. %) | 12.5 | 21.9 | 51.6 | 20.3 | **62.5** | **+10.9%** |
| | Completion (Comp. %) | 32.0 | 37.5 | 68.8 | 37.5 | **71.1** | **+2.3%** |
| **Average** | Accuracy (Acc. %) | 10.6 | 22.4 | 51.2 | 31.2 | **63.7** | **+12.5%** |
| | Completion (Comp. %) | 35.6 | 48.6 | 72.5 | 56.8 | **78.0** | **+5.5%** |

### Ablation Study
Ablation across rollout source (On-policy student vs Off-policy teacher) and teacher parameter update mechanism (Dynamic synchronization vs Frozen initial model):

| Rollout Source | Teacher Mode | AppWorld Acc. (%) | AppWorld Comp. (%) | Sokoban Acc. (%) | Sokoban Comp. (%) | Avg. Acc. (%) | Finding / Failure Mode |
|----------------|--------------|-------------------|--------------------|------------------|-------------------|---------------|------------------------|
| **On-policy (Student)** | **Dynamic** | **64.9** | **84.9** | **62.5** | **71.1** | **63.7** | **Full Skill-SD pipeline** |
| On-policy (Student) | Frozen | 49.1 (-15.8) | 79.0 (-5.9) | 50.0 (-12.5) | 63.3 (-7.8) | 49.6 (-14.1) | Stable but plateaus early |
| Off-policy (Teacher)* | Frozen | 45.6 (-19.3) | 78.8 (-6.1) | 12.5 (-50.0) | 31.3 (-39.8) | 29.1 (-34.6) | Mid-training collapse (pre-collapse peak) |
| Off-policy (Teacher)* | Dynamic | 42.1 (-22.8) | 76.5 (-8.4) | 10.9 (-51.6) | 32.0 (-39.1) | 26.5 (-37.2) | Mid-training collapse (pre-collapse peak) |

### Key Findings
- **Prompt-level skill injection is counterproductive**: Directly feeding skills into the student prompt (Skill-Augmented GRPO) leads to severe validation collapse (42.1% on AppWorld vs. 50.9% for Vanilla GRPO; 20.3% on Sokoban vs. 51.6%). In-context skills distract spatial planning representations and cause severe overfitting.
- **Teacher-owned rollouts trigger catastrophic collapse**: All off-policy rollout configurations suffer severe mid-training collapse due to runaway distribution mismatch. On Sokoban, where a single misstep is fatal, off-policy variants crater to 10.9%~12.5% accuracy—reverting completely to base model capability.
- **Dynamic teacher synchronization is essential**: Within on-policy student exploration, synchronizing the teacher dynamically provides an absolute boost of +15.8% on AppWorld and +12.5% on Sokoban compared to a frozen teacher, preventing the distillation target from stagnating.
- **Fine-grained balance in distillation weight**: Sweeping $\lambda \in \{0.01, 0.005, 0.001, 0.0005\}$ shows that $\lambda=0.001$ achieves the optimal bias-variance tradeoff; $\lambda=0.01$ over-regularizes and curbs exploration, while $\lambda=0.0005$ fails to supply sufficient shaping.

## Highlights & Insights
- **Training-Only Privileged Guidance via System 2 to System 1 Compilation**: Skill-SD provides an elegant conceptual blueprint for agent learning: rather than forcing runtime agents to carry massive retrieval engines and in-context memories, experience is leveraged exclusively during training to guide an augmented teacher, effectively compiling deliberate strategic reflections directly into the base policy parameters.
- **Mathematically Grounded Importance-Weighted Distillation**: By decoupling KL value estimation from KL gradient optimization under prompt disparity, the proposed $\rho^\mu \cdot k_3$ loss provides an analytically unbiased token-level gradient, resolving a pervasive theoretical pitfall in cross-prompt LLM distillation.
- **Intrinsic Self-Damping Convergence**: The gradient of the reverse-KL term scales directly with student-teacher log-ratio $\ell_t$. As the student internalizes the teacher's capabilities, distillation forces diminish automatically, transitioning smoothly to pure environment-reward optimization in later training stages.

## Limitations & Future Work
- **Heuristic Bandit Skill Retrieval**: The current system relies on single-task UCB selection. While lightweight and model-free, it lacks cross-task semantic generalization, which could limit scaling to open-domain multi-task environments.
- **Sampled-Token Distillation vs Full-Vocabulary Representation**: To fit long multi-turn rollouts into GPU memory, distillation evaluates only sampled tokens. Exploring partial-vocabulary or top-$k$ soft-label distillation could capture richer distributional nuances.
- **Dependence on Auxiliary LLM Quality**: Distilled skills rely on the semantic reasoning and attribution accuracy of the external summarizer; noisy or hallucinatory skill summaries could temporarily misdirect the teacher's distribution.

## Related Work & Insights
- **vs. Vanilla On-Policy Distillation (OPD)**: Reward-free distillation fails completely on complex multi-turn benchmarks (achieving only ~22% accuracy), highlighting that dense teacher guidance must be anchored by true environment reinforcement signals.
- **vs. Reflexion / ExpeL / Agent-R**: In-context memory agents require runtime retrieval and suffer prompt bloating; Skill-SD confines experience to the teacher model during training, delivering an inference-clean student with zero retrieval overhead.
- **vs. SDR / SDPO**: Prior self-distillation works focus predominantly on single-turn reasoning tasks with unique ground truths (math/code); Skill-SD expands self-distillation to interactive multi-turn decision-making featuring diverse solution paths and irreversible dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant conceptualization of skills as training-only dynamic privileged information, coupled with gradient-correct cross-prompt importance weighting.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across tool use (AppWorld) and irreversible planning (Sokoban) with revealing ablations on training collapse mechanisms.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical framing, intuitive narrative motivation, and clean empirical presentation.
- Value: ⭐⭐⭐⭐⭐ Provides a scalable, principled paradigm for accelerating multi-turn agent RL while eliminating runtime memory bloat.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] FlowSteer: Towards Agents Designing Agentic Workflows via Reinforced Progressive Canvas Editing](flowsteer_towards_agents_designing_agentic_workflows_via_reinforced_progressive_.md)
- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)

</div>

<!-- RELATED:END -->
