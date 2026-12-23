---
title: >-
  [Paper Note] Counterfactual Distillation: Internalizing Reflective Experience into LLM Agent
description: >-
  [NeurIPS 2026][LLM Agent][Counterfactual Distillation] Internalizing exploration-derived reflective experience into policy parameters via tree-structured rollback exploration and counterfactual distillation, overcoming RLVR distribution sharpening.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Counterfactual Distillation
  - Reinforcement Learning
  - Tree-Structured Search
date: 2026-12-01
content_hash: 2603168430000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/counterfactual_distillation_internalizing_reflective_experience_into_llm_agent/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/counterfactual_distillation_internalizing_reflective_experience_into_llm_agent/) for clean math rendering, diagrams, and cross-venue search.

# Counterfactual Distillation: Internalizing Reflective Experience into LLM Agent

**Conference**: NeurIPS 2026  
**arXiv**: [2603.16843](https://arxiv.org/abs/2603.16843)  
**OpenReview**: [https://openreview.net/forum?id=Eme3GC4jGU](https://openreview.net/forum?id=Eme3GC4jGU)  
**Code**: [https://github.com/motigrez/Counterfactual-Distillation](https://github.com/motigrez/Counterfactual-Distillation)  
**Area**: LLM Agent  
**Keywords**: LLM agent, experience distillation, counterfactual learning, reinforcement learning with verifiable rewards, tree-structured exploration  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/counterfactual_distillation_internalizing_reflective_experience_into_llm_agent/](https://en.papernotes.org/NeurIPS2026/llm_agent/counterfactual_distillation_internalizing_reflective_experience_into_llm_agent/)  

## TL;DR
This paper introduces Counterfactual Distillation (CD), a framework that mines corrective decisions from rich environment feedback via tree-structured rollback exploration and distills them into policy weights under experience-free original contexts, significantly expanding exploration capacity and breaking the distribution sharpening ceiling of outcome-driven RLVR.

## Background & Motivation
Large language models are increasingly deployed as autonomous agents that plan, act, and adapt over long-horizon, multi-turn interactions across diverse domains such as competitive programming, web navigation, embodied manipulation, and complex spatial puzzles. In these realistic agentic settings, task success relies far less on isolated single-step reasoning and much more on the agent's ability to understand environment dynamics and recover from recurring pitfalls. However, current post-training paradigms rely heavily on reinforcement learning with verifiable rewards (RLVR, such as GRPO), which drives policy optimization exclusively through terminal scalar outcomes. In long-horizon episodes, the environment produces rich, structured, and causal feedback (e.g., compiler error traces, invalid tool calls, and state transitions), but compressing this wealth of signal into a single success/failure bit leaves the vast majority of interactive experience unutilized.

This outcome-only formulation incurs severe credit assignment challenges under sparse rewards. When optimization is driven purely by terminal scalars, policy gradients inevitably cause "distribution sharpening": the model concentrates probability mass on the narrow slice of trajectories it could already solve, boosting single-attempt exploitation (Pass@1) while yielding marginal or even negative gains on the broader solution space probed by high-budget sampling (e.g., Pass@128 or Pass@1024). While test-time methods—such as external playbooks, dynamic memory banks, or inference-time rollback search—can exploit intermediate feedback, they demand heavy test-time computation and complex memory infrastructure that become prohibitive under strict latency and cost constraints.

Moreover, directly conditioning on or imitating natural language reflection creates an architectural mismatch, because reflective diagnostics are unstructured textual commentary, whereas downstream agents require grounded think-and-act executions. **The core idea of this paper is to treat reflective experience as an in-context intervention that guides policy behavioral shifts, collect revised actions via tree-structured rollback exploration, and then counterfactually distill these revisions by stripping away the explicit experience text during training, thereby internalizing exploration experience directly into model weights without requiring test-time reflection.**

## Method

### Overall Architecture
The Counterfactual Distillation (CD) framework consists of two main stages: Stage 1 is Tree-Structured Exploration for Experience Generation, where the agent interacts with the environment, periodically reflects upon suboptimal decisions, and replays actions to branch from critical failure points under experience guidance. Stage 2 is Counterfactual Experience Distillation, where explicit natural language experience is stripped, and the policy is trained to generate the revised action from the original history alone, regularized with behavior rehearsal on successful rollouts to retain foundational capabilities. Furthermore, the framework extends to an on-policy variant that interleaves distillation cycles with policy-gradient RL updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Interaction & Rollout<br/>Execute actions and collect feedback"] --> B["Tree-Structured Exploration & Reflection<br/>Periodically or on failure identify suboptimal step"]
    B --> C["Environment Rollback & Replay Branching<br/>Reset and replay actions to step tau"]
    C --> D["Experience-Augmented Revision<br/>Predict revised action with diagnostic experience"]
    D --> E["Counterfactual Target Formulation<br/>Strip explicit experience and preserve original history"]
    E --> F["Joint Distillation & Behavior Rehearsal<br/>Optimize counterfactual and rehearsal losses"]
```

### Key Designs

**1. Tree-Structured Rollback Exploration and Experience Intervention: Targeted Branching from Failure Points**

In multi-turn interactions, failures typically originate from specific early missteps, and naive full-trajectory resampling struggles to escape error attractors. The framework addresses this by constructing an explicit rollback exploration tree. Every $K$ steps or upon terminal failure, the policy $\pi_\theta$ reviews the current interaction history $h_t$ with a reflection prompt $p_{\text{refl}}$ to identify the deviating step $\tau$ and synthesize an actionable diagnostic experience $e$:
$$(\tau, e) \sim \pi_\theta(\cdot \mid h_t, p_{\text{refl}}), \quad \tau \in \{1, \dots, t\}$$
The environment $\mathcal{E}$ is reset and replayed with action sequence $a_{1:\tau-1}$ to restore exact state $E_\tau$ and history $h_\tau$. The policy then samples a revised decision conditioned on the synthesized experience $a'_\tau \sim \pi_\theta(\cdot \mid h_\tau, q, e)$ to initiate a new branch. By expanding these branching requests in a breadth-first search tree, the system accumulates a clean set of experience-guided decision triples $(h_\tau, e, a'_\tau)$.

**2. Counterfactual Distillation Objective: Parameterizing Behavioral Leaps Without Explicit Context**

Merely training the agent to predict actions while relying on explicit experience $e$ at test time would incur heavy inference overhead. Counterfactual distillation solves this by aligning the supervision context counterfactually: the explicit experience $e$ is completely stripped from the input during training, requiring the policy to reproduce the revised action $a'_\tau$ purely from the original history $(h_\tau, q)$:
$$\mathcal{L}_{\text{cf}}(\theta') = - \mathbb{E}_{(h_\tau, a'_\tau) \sim \mathcal{D}_{\text{cf}}} \left[ \log \pi_{\theta'}(a'_\tau \mid h_\tau, q) \right]$$
At the decision level, this forces the policy to behave as if the diagnostic knowledge in $e$ were already internalized. At the distributional level, the temporary in-context intervention lifts the probability of previously low-probability valid behaviors into the intrinsic support of the policy parameters. When the model encounters similar states at inference, it intrinsically avoids repeating the mistake without needing explicit prompts or search.

**3. Behavior Rehearsal and On-Policy RL Interleaving: Stabilizing Competence and Raising Optimization Ceilings**

Because counterfactual supervision concentrates on localized error corrections, it carries a risk of catastrophic forgetting on standard interactions. The method extracts state-action pairs from successful trajectories found across exploration to form a rehearsal dataset $\mathcal{D}_{\text{reh}}$, jointly optimizing:
$$\mathcal{L}(\theta') = \mathcal{L}_{\text{cf}}(\theta') + \beta \mathcal{L}_{\text{reh}}(\theta')$$
where $\beta$ controls rehearsal strength. In the on-policy setting, Counterfactual Distillation can be cleanly interleaved with policy-gradient RL (e.g., GRPO): every $M$ steps of GRPO, the current policy generates a fresh rollback tree, and the model updates both on counterfactual targets and on successful reflection acts $\mathcal{L}_{\text{refl}}$ before resuming GRPO. This injects structured, feedback-grounded corrections into the RL loop, breaking the performance plateau of pure reward-driven optimization.

## Key Experimental Results

### Main Results
The method was evaluated across four interactive agent benchmarks (WebShop, ALFWorld, ScienceWorld, Sokoban) and the competitive programming benchmark CodeContests, covering Qwen2.5 (7B/14B/32B/72B) and Llama-3/3.1 (8B/70B). The table below details Pass@1 and Pass@128 performance on Qwen2.5-7B and Llama3.1-8B across the four agent benchmarks:

| Dataset | Model | Metric | Base (No FT) | EarlyExp | GRPO-RLVR | ACE | Ours |
|---|---|---|---|---|---|---|---|
| WebShop | Qwen2.5-7B | Pass@1 / Pass@128 | 0.05 / 5.20 | 61.55 / 84.60 | 67.45 / 85.40 | 68.65 / 86.80 | 66.50 / **89.20** |
| WebShop | Llama3.1-8B | Pass@1 / Pass@128 | 0.00 / 1.80 | 51.13 / 77.80 | 54.95 / 79.40 | 54.35 / 79.80 | 56.25 / **83.20** |
| ALFWorld | Qwen2.5-7B | Pass@1 / Pass@128 | 26.07 / 78.57 | 72.23 / 92.86 | 69.46 / 91.43 | 66.34 / 89.63 | 67.50 / **94.29** |
| ALFWorld | Llama3.1-8B | Pass@1 / Pass@128 | 29.82 / 74.29 | 74.15 / 95.71 | 72.50 / 94.29 | 70.32 / 92.50 | 71.79 / **96.43** |
| ScienceWorld | Qwen2.5-7B | Pass@1 / Pass@128 | 7.00 / 47.33 | 26.17 / 54.67 | 27.17 / 57.33 | 28.45 / 50.00 | 27.88 / **62.00** |
| ScienceWorld | Llama3.1-8B | Pass@1 / Pass@128 | 7.17 / 48.67 | 24.04 / 56.00 | 24.25 / 56.00 | 25.28 / 57.33 | 22.70 / **59.33** |
| Sokoban | Qwen2.5-7B | Pass@1 / Pass@128 | 6.90 / 43.80 | 60.15 / 71.60 | 58.15 / 68.00 | 61.30 / 70.80 | 64.60 / **78.40** |
| Sokoban | Llama3.1-8B | Pass@1 / Pass@128 | 17.70 / 61.40 | 57.32 / 68.20 | 60.43 / 73.40 | 60.79 / 73.20 | 62.00 / **77.20** |

On CodeContests with Qwen2.5-72B, while GRPO-RLVR improved Pass@128 from 33.94% (Base) to 36.97%, Counterfactual Distillation reached **47.88%**—an improvement of nearly 11 percentage points over GRPO.

### Ablation Study
To verify the impact of stripping explicit experience versus keeping it during training, the authors evaluated both variants on Qwen2.5-7B-Instruct (both tested without experience at inference):

| Task | Metric | GRPO-RLVR | CD (Keep Exp) | CD (Ours: Strip Exp) |
|---|---|---|---|---|
| WebShop | Pass@1 (%) | $67.32 \pm 1.17$ | $65.86 \pm 0.98$ | $66.38 \pm 1.09$ |
| WebShop | Pass@128 (%) | 85.40 | 84.80 | **89.20** |
| Sokoban | Pass@1 (%) | $58.33 \pm 0.55$ | $60.23 \pm 0.65$ | **65.32** $\pm 0.98$ |
| Sokoban | Pass@128 (%) | 68.00 | 72.00 | **78.40** |

In the on-policy interleaving study (Table 3), extended GRPO on Sokoban plateaued at 70.70% Pass@1 and 75.20% Pass@128, whereas interleaved training (RL+CD) pushed performance to **78.70%** (+8.00 pp) and **81.20%** (+6.00 pp), demonstrating that counterfactual distillation breaks through the optimization ceiling of outcome-based RL.

### Key Findings
- The core strength of Counterfactual Distillation lies in significantly expanding exploration coverage (Pass@128), counteracting the distribution sharpening effect of standard RLVR.
- Removing explicit experience during training ($\mathcal{D}_{\text{cf}}$) is essential: retaining experience creates conditional reliance, causing Pass@128 to drop (e.g., from 89.20% down to 84.80% on WebShop when tested without experience).
- In out-of-distribution evaluation on MBPP (trained on CodeContests), GRPO suffered severe degradation (-4.2 pp on Llama3-70B), whereas Counterfactual Distillation avoided degradation and outperformed the base model (+1.3 pp), indicating that the policy acquired generalizable reflective agency rather than dataset shortcuts.

## Highlights & Insights
- Converting test-time contextual intervention into parameter-level supervision: stripping experience during training eliminates the latency, context bloat, and memory overhead of runtime reflection.
- Diagnosing the distribution sharpening pathology of RLVR: showing that terminal-reward RL mainly reinforces pre-existing high-probability trajectories, whereas counterfactual distillation injects essential negative feedback corrections.
- Synergy between reflective search and policy-gradient RL: demonstrating that structured counterfactual rollouts can serve as a potent exploration mechanism to revive stalled on-policy RL training loops.

## Limitations & Future Work
- Relies on replayable, state-resettable environments: exact state restoration and action replay can be technically challenging or impossible in stochastic real-world deployments.
- Sensitivity to feedback informativeness: if environmental feedback is excessively sparse, noisy, or delayed, self-reflection struggles to accurately identify the deviating step $\tau$ or generate effective advice $e$.
- Extending the paradigm to non-replayable environments using learned world models or latent state approximations represents an important future direction.

## Related Work & Insights
- **vs GRPO-RLVR**: Outcome-driven RLVR relies on scalar rewards that cannot assign fine-grained credit across long trajectories; CD provides dense, localized decision-level supervision from environment feedback to boost large-$k$ exploration boundaries.
- **vs Early Experience (EarlyExp)**: EarlyExp models implicit world dynamics or relies on expert demonstrations; CD relies entirely on autonomous agent exploration and reflective rollback without external expert traces.
- **vs ACE / Reflexion**: Playbook and prompt-evolution frameworks accumulate external memories at inference, increasing context length and inference cost; CD internalizes reflective capabilities directly into weights for lightweight single-pass deployment.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Ingenious formulation of converting in-context reflective interventions into counterfactual policy distillation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Thorough evaluation across 5 diverse agentic and programming benchmarks, scaling laws, and on-policy interleaving]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, rigorous mathematical formulation, and sharp conceptual critique of RLVR sharpening]
- Value: ⭐⭐⭐⭐⭐ [Provides a crucial paradigm shift for post-training long-horizon autonomous agents, accepted to NeurIPS 2026]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] REFLEX: Reflective Evolution from LLM Experience](https://en.papernotes.org/NeurIPS2026/llm_agent/reflex_reflective_evolution_from_llm_experience/)
- [\[ICML 2026\] Internalizing Agency from Reflective Experience](../../ICML2026/llm_agent/internalizing_agency_from_reflective_experience.md)
- [\[NeurIPS 2026\] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents.md)
- [\[NeurIPS 2026\] Recursive Semantic Divergence for LLM Agent Consistency](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_semantic_divergence_for_llm_agent_consistency/)
- [\[NeurIPS 2026\] Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing](fisher-r1_training_llm_agents_for_reliable_hypothesis_testing.md)

</div>

<!-- RELATED:END -->
