---
title: >-
  [Paper Note] CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use
description: >-
  [NeurIPS 2026][LLM Agent][Reinforcement Learning] Decomposes open-ended multi-turn agent behaviors into fine-grained binary checklist rewards with a sparse assignment strategy, outperforming SFT baselines in simulated tool environments.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Reinforcement Learning
  - Tool Use
  - Checklist Rewards
date: 2026-10-29
content_hash: 9714c8f1e629bc93
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step/) for clean math rendering, diagrams, and cross-venue search.

# CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use

**Conference**: NeurIPS 2026  
**arXiv**: [2602.12268](https://arxiv.org/abs/2602.12268)  
**Code**: [https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent](https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent)  
**Area**: LLM Agent  
**Keywords**: reinforcement learning, tool use, checklist rewards, multi-turn dialogue, simulated environment  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step/](https://en.papernotes.org/NeurIPS2026/llm_agent/cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step/)  

## TL;DR
To overcome the lack of verifiable rewards and the high engineering cost of executable sandboxes in multi-turn, multi-step agentic tool use, CM2 introduces an RL framework combining fine-grained binary checklist rewards with a "sparse in assignment, dense in criteria" optimization strategy in a 5,000-tool simulated environment, significantly outperforming supervised fine-tuning baselines.

## Background & Motivation
As large language model agents are increasingly deployed to solve complex real-world tasks, they must navigate extended multi-turn interactions with users while executing multi-step reasoning through sequential external tool invocations. However, prevailing reinforcement learning paradigms for agents heavily rely on Reinforcement Learning with Verifiable Rewards (RLVR), which depends on deterministic outcome verification such as exact string matching or unit test passes. In open-ended, human-centric agent interactions—which demand asking clarifying questions, offering helpful suggestions, and maintaining pragmatic dialogue policies—such rigid ground-truth verifiers are fundamentally absent.

Simultaneously, existing agent training approaches suffer from credit assignment bottlenecks and prohibitive environment maintenance overhead. Supervised fine-tuning on static synthetic demonstrations leads to error compounding and fails to generalize across extended horizon rollouts. In contrast, applying RL to multi-turn, multi-step trajectories without verifiable rewards typically introduces severe training instability: while holistic scalar rewards from reward models are too opaque to guide complex intermediate steps, densely evaluating each step with LLM judges introduces stochastic scoring noise that group-relative advantage normalization drastically amplifies, precipitating policy collapse. Furthermore, building and maintaining executable sandboxes across thousands of heterogeneous APIs incurs unsustainable engineering burdens.

To resolve the tension between the absence of verifiable rewards and the instability of noisy dense supervision, this work revisits the decoupling of evaluation criteria and credit assignment. **Core idea: replace open-ended scalar rewards with fine-grained, evidence-grounded binary checklist rewards, decouple supervision via a "sparse in assignment, dense in criteria" principle, and train policies via group relative policy optimization inside a 5,000+ tool hybrid simulated environment.**

## Method

### Overall Architecture
The CM2 pipeline comprises four integrated phases: trajectory refinement and cold-start preparation, structured checklist annotation with causal dependencies, interaction inside an execution-free hybrid tool simulator, and stability-oriented policy optimization. Starting from 310k synthetic multi-turn dialogues, the dataset undergoes two-stage filtering and CoT compression to produce a clean cold-start SFT set and an RL exploration set. Each dialogue turn is then annotated with binary checklist criteria containing explicit evidence grounding and strict prerequisite dependencies. During RL rollouts, the agent interacts with a hybrid simulator that pairs recorded trace replay with dynamic few-shot LLM fallback. An LLM judge evaluates checklist fulfillment, and rewards are aggregated at the trajectory level to optimize the policy under Group Relative Policy Optimization (GRPO).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Multi-Turn Multi-Step Trajectories<br/>310k synthetic dialogue samples"] --> B["Data Filtering & CoT Compression<br/>rule-based filtering + progressive GPT-5 verification"]
    B --> C["Cold-Start SFT<br/>8k samples + special token embedding initialization"]
    C --> D["Post-Hoc Checklist Annotation<br/>binary criteria + prerequisite dependencies + weights"]
    D --> E["Hybrid Tool Simulation<br/>exact replay lookup + dynamic few-shot fallback"]
    E --> F["Sparse Assignment & Dense Criteria Aggregation<br/>trajectory-level pooling to suppress judge variance"]
    F --> G["Policy Optimization<br/>GRPO group relative policy optimization"]
```

### Key Designs

**1. Checklist Reward Modeling: Reformulating Regression into Binary Classification**

Standard LLM-as-a-Judge reward setups typically score candidate outputs via continuous scalar ratings or Likert-scale rubrics. However, slight stochastic perturbations in score assignment are amplified by intra-group advantage normalization, frequently yielding erratic or contradictory gradient updates. CM2 sidesteps this by decomposing the agent's target behavior within each dialogue turn into a checklist $\Gamma_t = \{\gamma_{t,1}, \ldots, \gamma_{t,N_t}\}$. Each checklist item is strictly structured with metadata: an evidence pointer, targeted step focus, a binary question, explicit pass/fail criteria, strictness flags, prerequisite dependencies, and relative weights. By confining the judge's task to answering a deterministic binary classification problem grounded in observable trajectory evidence, CM2 significantly curtails judging variance and guarantees transparent interpretability.

**2. Decoupling Reward Granularities: Sparse in Assignment, Dense in Criteria**

Reward granularity in agentic RL operates along two orthogonal dimensions: Criteria Granularity (the specificity of evaluation rubrics) and Assignment Granularity (the temporal frequency of credit distribution). While fine-grained step-level assignment intuitively provides more immediate feedback, empirical observations reveal that residual judging noise accumulates and destabilizes optimization, inducing premature policy collapse. CM2 resolves this via a "sparse in assignment, dense in criteria" design: maintaining dense, fine-grained checklist criteria while aggregating rewards sparsely at the trajectory level. For rollout dialogue $i$ with $L^{(i)}$ turns, where step $s$ satisfying item $c$ triggers reward $r^{(i)}_{t,s,c}$, the cumulative trajectory reward is defined as:

$$R^{(i)} = \frac{1}{L^{(i)}} \sum_{t=1}^{L^{(i)}} \sum_{s} \sum_{c} w_{t,c} \cdot r^{(i)}_{t,s,c}$$

By computing the advantage $A^{(i)}_{\text{traj}}$ via group-relative mean subtraction and standard deviation normalization across $G$ sampled trajectories, intermediate judging stochasticity is averaged out across time, ensuring smooth, monotonic policy improvement.

**3. Dependency-Aware Rewards and Step-Level Backfilling**

In multi-step tool use, downstream sub-actions are causally conditioned on valid upstream tool executions, and achieving an objective often spans multiple interim steps. CM2 explicitly incorporates a dependency set $\text{Dep}_{t,c}$, ensuring that a reward $r^{(i)}_{t,s,c}$ triggers only when all prerequisite dependencies $\text{Dep}_{t,c}$ are fully satisfied prior to step $s$ and item $c$ transitions from unsatisfied to satisfied:

$$r^{(i)}_{t,s,c} = \mathbf{1}\Big[\prod_{c' \in \text{Dep}_{t,c}} \text{Sat}^{(i)}_{t,c'}(x_s) = 1 \;\land\; \text{Sat}^{(i)}_{t,c}(x_s) = 0 \;\land\; \text{Sat}^{(i)}_{t,c}(x_{s+1}) = 1\Big]$$

To credit intermediate exploratory actions in step-level advantage variants, CM2 incorporates a reward backfilling mechanism. When an item is finally achieved at a future step $u \ge s$, any preceding step $s$ where all dependencies were already met and the item remained pending receives a backfilled indicator $\tilde{r}^{(i)}_{t,s,c} = 1$. This prevents critical bridging steps from receiving zero or negative credit during step-level advantage calculation.

**4. Scalable Hybrid Tool Simulation Across 5,000+ APIs**

To bypass the engineering gridlock of building and maintaining executable sandboxes for thousands of real-world APIs, CM2 establishes a hybrid simulation environment. When an agent emits a tool call whose signature and arguments exactly match the reference trajectory, the environment executes a zero-latency cached replay. When the agent explores novel parameter paths or deviates from the recorded trace, the simulator falls back to a few-shot LLM generator prompted with in-dialogue context to synthesize coherent, semantically consistent tool observations. Leveraging a lightweight 30B model (3B active parameters) for both simulation and judging enables cost-effective RL scaling across more than 5,000 tool interfaces at approximately $0.1 per trajectory annotation.

### Loss & Training
The framework optimizes policy parameters using Group Relative Policy Optimization (GRPO) implemented on the VeRL infrastructure. Loss computation is restricted to tokens within the agent's internal reasoning `<think>` sequences and action payloads. To ensure stable sampling across long interaction horizons and provide sufficient rollout diversity in late turns, the group size is set to $G=48$, with the standard deviation term in the denominator fixed to 1 to bound gradient norms. The KL divergence coefficient is configured at 0.001 with a learning rate of 3e-6 and mini-batch size of 128. Training is conducted on 64 GPUs across 680 GPU hours.

## Key Experimental Results

### Main Results
CM2 is evaluated across three rigorous agent benchmarks: $\tau^2$-Bench (assessing conversational tool use under user-agent dual control), BFCL-V4 (evaluating multi-turn function calling and web search), and ToolSandbox (testing stateful, multi-scenario tool interactions). Baselines include cold-start SFT, extended SFT on the RL candidate pool, the 30B-A3B-Instruct model (which also serves as the simulator/judge), and the open-source 8B-Thinking baseline.

| Benchmark | Metric / Subset | Cold-start SFT | SFT on $\mathcal{D}_{\text{RL}}$ | CM2 (8B, Ours) | Judge Baseline (30B-A3B) | Gain (vs SFT) |
|---|---|---|---|---|---|---|
| $\tau^2$-Bench (Out-domain) | 3-domain Avg. Accuracy | 18.59 | 18.36 | **26.76** | 32.03 | +8.17 |
| $\tau^2$-Bench (In-domain 5k) | 3-domain Avg. Accuracy | 32.81 (SFT) | - | **41.39** | 32.03 | +8.58 |
| BFCL-V4 (Multi-Turn) | Overall Accuracy | 19.37 | 26.75 | **36.50** | 34.25 | +9.75 |
| BFCL-V4 (Web Search) | Overall Accuracy | 14.00 | 13.50 | **27.50** | 20.50 | +13.50 |
| ToolSandbox | Overall Score | 56.19 | 55.32 | **68.20** | 65.24 | +12.01 |

### Ablation Study
The ablation investigates the impact of assignment granularity (Trajectory-level vs. Turn-level vs. Step-level with backfilling) and group sampling size ($G=24$ vs. $G=48$) on reward progression and optimization stability.

| Configuration | Assignment Granularity | Group Size $G$ | Training Dynamics | Validation Reward & Stability |
|---|---|---|---|---|
| Trajectory-level (CM2) | Trajectory (Coarse) | 48 | Steady initial learning, continuous monotonic gains | **Highest** (Optimal & stable) |
| Trajectory-level (G=24) | Trajectory (Coarse) | 24 | Follows similar trend but exhibits higher variance | Moderate (lower than G=48) |
| Turn-level | Turn (Intermediate) | 48 | Faster initial rise, plateaus around mid-training | Moderate (mild oscillations) |
| Step-level (w/ Backfill) | Step (Fine-grained) | 48 | Steepest initial jump, but suffers premature collapse | Poor (catastrophic collapse) |

### Key Findings
- **The Granularity-Stability Trade-off**: Although step-level reward assignment delivers the fastest early performance gains, unmitigated per-step judging noise is magnified by advantage normalization, quickly driving the policy into catastrophic collapse. In contrast, trajectory-level aggregation absorbs residual stochasticity across the full interaction sequence, sustaining stable, monotonic improvement throughout training.
- **Surpassing the LLM Judge**: Despite being supervised by a compact judge model possessing only 3B active parameters, the trained 8B agent policy matches or surpasses the judge model itself across BFCL-V4 Multi-Turn (36.50 vs. 34.25) and ToolSandbox (68.20 vs. 65.24), demonstrating that structured checklist supervision effectively distills capabilities beyond direct imitation.
- **SFT Saturation vs. RL Breakthrough**: Continuing SFT on the complex 8k multi-turn dataset $\mathcal{D}_{\text{RL}}$ yields negligible gains or even performance degradation on $\tau^2$-Bench and ToolSandbox (e.g., dropping from 56.19 to 55.32 on ToolSandbox), highlighting the compounding error bottleneck of imitation learning. In contrast, CM2 achieves double-digit net improvements under the exact same data budget.

## Highlights & Insights
- **Binary Checklist as an RLVR Alternative**: Reformulating open-ended conversational evaluation into binary, dependency-tracked checklist items circumvents the high variance of continuous score regression, establishing a viable RL supervision signal in domains lacking deterministic unit tests.
- **"Sparse in Assignment, Dense in Criteria" Heuristic**: Unpacking reward design into distinct criteria and credit assignment dimensions provides a foundational principle for noisy agentic environments: rich, multi-dimensional feedback should be paired with coarse temporal aggregation to buffer against stochastic evaluators.
- **Low-Cost Execution-Free Agent RL**: Harmonizing exact cached I/O matching with dynamic LLM fallback enables reliable RL exploration across 5,000+ tools at an annotation cost of only ~$0.1 per trajectory, removing the physical sandbox bottleneck that previously constrained tool-use RL.

## Limitations & Future Work
- **Context Horizon Constraints**: Bound by training memory and GPU capacity, trajectories are truncated at 10k tokens and 30 turns. Consequently, the policy exhibits performance degradation on extreme long-horizon tasks such as $\tau^2$-Bench episodes exceeding 200 turns and 30k tokens.
- **Hallucination in Tool Simulation**: For exploratory trajectories that miss the cached replay database, purely LLM-generated tool responses risk hallucinating non-existent API parameters or physically impossible state transitions, potentially teaching suboptimal execution habits.
- **Future Directions**: Exploring multi-judge consensus and independent checklist ensembling to further suppress residual variance; once evaluator noise is sufficiently mitigated, dynamically interpolating step-level and trajectory-level rewards could unify rapid early convergence with late-stage stability.

## Related Work & Insights
- **vs. RLVR (e.g., DeepSeek-R1, SWE-RL)**: While RLVR strictly depends on rule-based verifiers such as math compilers or unit tests, CM2 broadens the frontier of reinforcement learning to open-ended, multi-turn dialogue environments where deterministic verifiers cannot be defined.
- **vs. Scalar-Scoring RLHF/Rubrics (e.g., Rubrics as Rewards, OpenRubrics)**: Scalar reward models and multi-grade rubric regressions are prone to reward hacking and high variance under normalization; CM2 enforces strict causal prerequisites and discrete binary decisions, drastically stabilizing policy gradients.
- **vs. Supervised Tool Agents (e.g., ToolLLM, ToolACE)**: Supervised agents suffer from cascading distribution shifts in unconstrained multi-turn settings; CM2 leverages trial-and-error exploration under checklist constraints to develop superior error recovery and multi-step planning capabilities.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an elegant checklist-based RL framework tailored for multi-turn, multi-step tool use, underpinned by the "sparse in assignment, dense in criteria" design principle.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensively evaluated across three challenging agent benchmarks with detailed granularity ablations, though evaluation on larger scale base architectures (e.g., 70B) is left for future work.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, clear mathematical exposition of advantage estimators, and insightful analysis of optimization collapse under fine-grained credit assignment.
- Value: ⭐⭐⭐⭐⭐ Delivers a practical, highly scalable blueprint for training general-purpose tool-using agents without requiring expensive executable sandboxes or ground-truth verifiers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] TIER: Trajectory-Invariant Execution Rewards for Multi-Step Tool Composition](https://en.papernotes.org/NeurIPS2026/llm_agent/tier_trajectory-invariant_execution_rewards_for_multi-step_tool_composition/)
- [\[NeurIPS 2026\] PROBE: Learning to Audit Policy Compliance in Tool-Using LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/probe_learning_to_audit_policy_compliance_in_tool_using_llm_agents/)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] KaliBench: A Fine-Grained Benchmark for Cybersecurity Tool Use on Kali Linux with Runtime-Free Verifiable Rewards](https://en.papernotes.org/NeurIPS2026/llm_agent/kalibench_a_fine_grained_benchmark_for_cybersecurity_tool_use_on_kali_linux_with/)
- [\[NeurIPS 2026\] OpenWebRL: Demystifying Online Multi-turn Reinforcement Learning for Visual Web Agents](openwebrl_demystifying_online_multi_turn_reinforcement_learning_for_visual_web_a.md)

</div>

<!-- RELATED:END -->
