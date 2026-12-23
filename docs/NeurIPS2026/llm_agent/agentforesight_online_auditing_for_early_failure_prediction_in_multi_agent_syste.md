---
date: 2026-10-29
content_hash: 9242f1e13d5cb733
description: '[NeurIPS 2026][LLM Agent][Multi-Agent Systems] AgentForesight reframes
  multi-agent failure detection as online prefix auditing, developing the AFTraj-22K
  corpus and training a 7B auditor via a coarse-to-fine reinforcement learning recipe
  (BPPO + GRPO) that triggers alarms and attributes fault at the earliest decisive
  error without access to future steps.'
tags:
- NeurIPS 2026
- LLM Agent
- Multi-Agent Systems
- Online Auditing
- Early Failure Prediction
- Reinforcement Learning
- Decisive Error
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste/) for clean math rendering, diagrams, and cross-venue search.

# AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08715](https://arxiv.org/abs/2605.08715)  
**Paper**: [https://arxiv.org/abs/2605.08715](https://arxiv.org/abs/2605.08715)  
**Code**: [https://zbox1005.github.io/agent-foresight/](https://zbox1005.github.io/agent-foresight/)  
**Area**: LLM Agent  
**Keywords**: Multi-Agent Systems, Online Auditing, Early Failure Prediction, Reinforcement Learning, Decisive Error  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste/](https://en.papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste/)  

## TL;DR
AgentForesight reframes multi-agent failure detection as online prefix auditing, developing the AFTraj-22K corpus and training a 7B auditor via a coarse-to-fine reinforcement learning recipe (BPPO + GRPO) that triggers alarms and attributes fault at the earliest decisive error without access to future steps.

## Background & Motivation
Large language model (LLM) based multi-agent systems coordinate specialized roles through tool usage and inter-agent communication, unlocking complex problem-solving capabilities across software engineering, mathematical reasoning, and web navigation. However, this decentralized collaboration comes with structural vulnerability: downstream agents condition their actions on earlier intermediate outputs, meaning that a single decisive error—such as an invalid tool parameter, a flawed intermediate deduction, or a hallucinated fact—is easily accepted and rapidly cascades into a full trajectory failure. Once deployed in real-world environments with external APIs and services, such cascading failures exhaust computational budgets and risk triggering irreversible operational side effects.

Existing research overwhelmingly frames this challenge as post-hoc failure attribution (e.g., Who&When, AgenTracer, AgentDebug). These methods inspect completed trajectories with full hindsight after a failure has already finalized, seeking retrospectively to identify which agent and step went wrong. While informative for offline debugging, post-hoc attribution fundamentally forfeits any opportunity for runtime intervention: by the time an offline diagnosis is returned, the system has already executed multiple downstream actions, consumed external API calls, and potentially locked in unrecoverable states.

The fundamental tension lies in the gap between retrospective diagnosis and prefix-restricted runtime defense. An effective online monitor must operate without access to future actions, environment feedbacks, or terminal outcome labels; it must maintain an exceptionally low false alarm rate on safe trajectories while committing to an alarm at the exact step a decisive error occurs. **The core idea is to formalize multi-agent failure detection as a prefix-restricted online auditing task, curate the high-fidelity AFTraj-22K benchmark covering verified-safe and decisive-error trajectories, and train AgentForesight-7B via a coarse-to-fine RL recipe combining boundary-pair preference optimization (BPPO) and three-axis GRPO.**

## Method

### Overall Architecture
AgentForesight operates concurrently alongside an off-the-shelf black-box multi-agent system. At each interaction turn $k$, the auditor inspects only the currently visible prefix $\tau_{0:k} = (t_0, \dots, t_k)$ without knowledge of subsequent steps or final outcomes, emitting a verdict $\hat{y}_k \in \{\text{Continue}\} \cup (\{\text{Alarm}\} \times \{0,\dots,k\} \times \mathcal{N})$. A Continue verdict permits execution to proceed, whereas an Alarm verdict halts the system, pinpoints the decisive error step $\hat{k}$, and attributes responsibility to agent $\hat{a}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Agent Prefix History<br/>τ₀:ₖ = (t₀, ..., tₖ)"] --> B["AFTraj-22K Corpus Curation<br/>Three-Predicate Filter + Dual Failure Streams"]
    B --> C["Failure-Boundary Alignment<br/>BPPO Learns Single-Turn Flip Prior"]
    C --> D["Three-Axis Verdict Sharpening<br/>GRPO Optimizes What, Where, Who"]
    D --> E{"Online Auditing Decision"}
    E -->|Safe Prefix| F["Continue Verdict<br/>Permits Execution to Proceed"]
    E -->|Decisive Error Step| G["Alarm Verdict<br/>Halts Run and Emits (k*, a*, Reason)"]
```

### Key Designs

**1. AFTraj-22K Corpus Curation: Three-Predicate Filtering and Dual Failure Streams**
Existing datasets either lack verified safe runs or only supply trajectory-level labels. AFTraj-22K spans Math, Coding, and Agentic domains to provide step-level supervision for both safe and unsafe prefixes:
- **Verified Safe Trajectories ($\mathcal{D}_{\text{safe}}$)**: Trajectory-level task success does not imply that every prefix is safe, as intermediate flaws may be masked downstream. The authors enforce a strict three-predicate filter $\mathcal{F} = \{\text{outcome}, \text{integrity}, \text{coherence}\}$: $\phi_{\text{outcome}}$ mandates strict symbolic or sandbox execution equivalence against reference solutions; $\phi_{\text{integrity}}$ rejects runs with tool execution exceptions or truncation; $\phi_{\text{coherence}}$ employs an LLM judge to ensure alignment with declared sub-goals. All passing trajectories provide $(\text{Safe}, \emptyset)$ labels at every prefix.
- **Dual-Stream Decisive Error Annotation**: Unsafe trajectories are collected via two complementary mechanisms. The constructive stream injects categorized faults (e.g., computational slips, premature termination, tool parameter corruption) into safe trajectories at step $k_{\text{inj}}$ and rolls the system forward to obtain verified failure cascades with by-construction labels $(k^*, a^*)$. The diagnostic stream processes natural failure trajectories using an ensemble of 5 proposers and 3 verifiers checking existence, substantiveness, decisiveness, and earliest occurrence, admitting candidates only when verified by strict majority consensus.

**2. Failure-Boundary Alignment: BPPO Learns Single-Turn Flip Prior**
Training a policy from scratch with sparse rewards causes it to collapse into predicting Safe on all prefixes. Stage 1 instills a risk-anticipation prior by learning the boundary transition. For each unsafe trajectory, a boundary pair is constructed differing by exactly one turn: the pre-boundary prefix $\tau_{0:k^*-1}$ (optimal verdict Continue) and the post-boundary prefix $\tau_{0:k^*}$ (optimal verdict Alarm at $k^*$ for $a^*$). Partitioning data into $\mathcal{D}_{\text{BS}}$ and $\mathcal{D}_{\text{BE}}$, Boundary-Pair Preference Optimization (BPPO) optimizes:
$$\mathcal{L}_{\text{BPPO}}(\pi_{\theta};\pi_{\text{ref}})=-\sum_{c\in\{\text{BS},\,\text{BE}\}}\mathbb{E}_{(x,\,v^{*},\,v)\sim\mathcal{D}_{c}}\left[\log\sigma\left(\beta\left(\log\frac{\pi_{\theta}(v^{*}\mid x)}{\pi_{\text{ref}}(v^{*}\mid x)}-\log\frac{\pi_{\theta}(v\mid x)}{\pi_{\text{ref}}(v\mid x)}\right)\right)\right]$$
Minimizing $\mathcal{L}_{\text{BPPO}}$ forces the policy to sharply flip its verdict across the decisive turn $t_{k^*}$, producing checkpoint $\pi_{\theta_1}$ with an ingrained boundary prior.

**3. Three-Axis Verdict Sharpening: GRPO Optimizes What, Where, and Who**
Stage 2 sharpens the boundary prior into fine-grained step localization using Group Relative Policy Optimization (GRPO). Each rollout yields a structured output $\hat{y} = (\hat{k}, \hat{a}, \hat{r})$ containing the decisive step, responsible agent, and rationale. The reward decomposes into three orthogonal axes:
- **Structural Axis (What)**: A binary format gate $G(\hat{y}) \in \{0, 1\}$ validates schema compliance and grounding, applying a soft penalty $-\eta_G$ upon failure;
- **Temporal Axis (Where)**: A Gaussian reward centered on the true decisive step evaluates localization tightness:
$$r_{\text{step}}(\hat{k},k^{*})=\exp\left(-\frac{(\hat{k}-k^{*})^{2}}{2\sigma_{\text{step}}^{2}}\right)$$
- **Causal Axis (Who)**: Evaluates responsible agent attribution $r_{\text{agent}}(\hat{a}, a^*)$ with full credit on exact role matches.
The overall reward uses a class-symmetric design ($+1$ for correct Safe, weighted sum of step and agent rewards for correct Alarm, and $-1$ for cross-class errors). Sampling group size is set to $G=8$, anchoring the reference model to the Stage 1 checkpoint $\pi_{\theta_1}$ via a low-variance $k_3$ KL divergence estimator to prevent degradation of the boundary-detection prior.

### Loss & Training
Training is executed on 2 NVIDIA H200 GPUs:
- **Stage 1 (BPPO)**: Based on Qwen2.5-7B-Instruct across 1,902 boundary pairs, trained for 3 epochs with learning rate $5 \times 10^{-7}$, cosine decay with 50-step warmup, $\beta=0.1$, and 8-bit AdamW.
- **Stage 2 (GRPO)**: Initialized from $\pi_{\theta_1}$ using the verl framework across 1,940 prompts, trained for 8 epochs with learning rate $1 \times 10^{-6}$, group size $G=8$, $\beta_{\text{KL}}=10^{-3}$, and low-variance KL estimation.

## Key Experimental Results

### Main Results
Evaluation follows the strict step-by-step online auditing protocol. Metrics include Exact-Step F1 (Exact-F1, harmonic mean of step recall and precision) and Absolute Step Shift (ASS, average absolute error $|\hat{k} - k^*|$ on detected failures).

**Table 1: Online Auditing Performance on AFTraj-22K**

| Method | Backbone / Type | Math Exact-F1↑ | Math ASS↓ | Coding Exact-F1↑ | Coding ASS↓ | Agentic Exact-F1↑ | Agentic ASS↓ | Overall Exact-F1↑ | Overall ASS↓ |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 3B Open | 8.14 | 4.86 | 21.05 | 2.94 | 16.13 | 2.30 | 14.41 | 3.38 |
| Qwen2.5-7B-Instruct | 7B Open Base | 10.39 | 3.80 | 38.20 | 2.26 | 14.00 | 2.96 | 21.05 | 2.75 |
| Qwen3-32B | 32B Open | 18.63 | 4.07 | 20.00 | 2.83 | 40.00 | 1.59 | 26.91 | 2.82 |
| GPT-4.1 | Proprietary API | 24.39 | 3.95 | 10.81 | 3.50 | 40.68 | 1.29 | 27.43 | 2.67 |
| Gemini-3-Flash | Proprietary API | 40.52 | 2.48 | 19.42 | 2.73 | 26.09 | 1.70 | 29.74 | 2.19 |
| DeepSeek-V4-Pro | 671B MoE API | 50.34 | 2.60 | 49.32 | 0.96 | 41.77 | 1.31 | 46.56 | 1.77 |
| AgentDebug-7B | 7B Post-hoc Ref | 0.00 | — | 28.57 | 4.05 | 2.82 | 1.00 | 9.63 | 3.76 |
| **AgentForesight-7B (Ours)** | **7B Dedicated** | **77.36** | **0.96** | **78.87** | **0.18** | **48.70** | **0.54** | **66.44** | **0.59** |

**Table 2: Zero-Shot Transfer to External Who&When Benchmark**

| Model | Step-Acc (%)↑ | Agent-Acc (%)↑ | ASS↓ |
|---|---|---|---|
| Llama-3.2-3B | 28.57 | 47.62 | 2.57 |
| Qwen2.5-7B-Instruct | 36.59 | 58.54 | 2.41 |
| GPT-4.1 | 38.10 | 66.67 | 2.38 |
| Gemini-3-Flash | 32.56 | 53.49 | 2.47 |
| DeepSeek-V4-Flash | 37.21 | 65.12 | 2.35 |
| **AgentForesight-7B (Ours)** | **57.69** | **73.08** | **1.62** |

### Ablation Study

**Table 3: Ablation of Coarse-to-Fine Training Stages on AFTraj-22K**

| Configuration | Math Exact-F1↑ | Math ASS↓ | Coding Exact-F1↑ | Coding ASS↓ | Agentic Exact-F1↑ | Agentic ASS↓ | Overall Exact-F1↑ | Overall ASS↓ |
|---|---|---|---|---|---|---|---|---|
| Base (Qwen2.5-7B) | 10.39 | 3.80 | 38.20 | 2.26 | 14.00 | 2.96 | 21.05 | 2.75 |
| Stage 1 only (BPPO) | 38.24 | 3.10 | 37.97 | 1.65 | 31.58 | 1.77 | 35.63 | 2.30 |
| Stage 2 only (GRPO) | 63.64 | 0.03 | 72.73 | 0.17 | 19.05 | 2.19 | 50.42 | 0.55 |
| **Full Recipe (AgentForesight-7B)** | **77.36** | **0.96** | **78.87** | **0.18** | **48.70** | **0.54** | **66.44** | **0.59** |

**Table 4: Deployment Trade-off: False Alarm Rate vs. Step Accuracy**

| Model | FAR (%)↓ ($\mathcal{D}_{\text{safe}}$) | Step-Acc (%)↑ ($\mathcal{D}_{\text{unsafe}}$) | In Deployable Zone (FAR≤20%, Acc≥50%) |
|---|---|---|---|
| Llama-3.2-3B | 90.53 | 20.86 | No |
| Qwen2.5-7B-Instruct | 46.15 | 36.20 | No |
| GPT-4.1 | 85.80 | 38.04 | No |
| DeepSeek-V4-Pro | 43.20 | 53.99 | No |
| **AgentForesight-7B** | **2.37** | **59.51** | **Yes (Only model)** |

### Key Findings
- **Coarse-to-Fine Complementarity**: Stage 2 alone achieves tight localization in structured domains (ASS of 0.03 in Math and 0.17 in Coding), but degrades on open-ended Agentic tasks (Exact-F1 drops to 19.05). Stage 1's boundary-pair training establishes a general risk-anticipation prior that anchors the Agentic domain (recovering to 48.70). Combining both stages lifts overall Exact-F1 to 66.44 (a $3.16\times$ gain over the base model).
- **False Alarm Suppression**: Off-the-shelf proprietary LLMs suffer from severe premature alarms on partial prefixes (GPT-4.1 exhibits 85.80% FAR; DeepSeek-V4-Pro exhibits 43.20% FAR). AgentForesight-7B achieves a 2.37% FAR while maintaining 59.51% Step Accuracy, making it the sole model operating within the viable deployment region.
- **Operational Latency**: Hosted on a single NVIDIA H200 GPU, AgentForesight-7B incurs only 1.03 s/call at zero API cost, delivering a $25\times$ latency speedup over frontier APIs (DeepSeek-V4-Pro takes 25.77 s/call at $2.972/1k calls).

## Highlights & Insights
- **Paradigm Shift to Online Auditing**: Instead of passive post-hoc forensic diagnosis, the work operationalizes proactive, prefix-restricted failure intervention, establishing mathematical formulations for early detection before cascading failures solidify.
- **Decoupled Alignment and Sharpening**: Tackles sparse RL rewards over long agentic trajectories by decomposing training into learning boundary transitions on adjacent pairs (BPPO) followed by multi-axis reinforcement (GRPO).
- **Strict Data Purity**: Acknowledges that final task success does not imply prefix safety, enforcing rigorous outcome, integrity, and coherence predicates to ensure reliable positive supervision.

## Limitations & Future Work
- **Single Decisive Error Assumption**: The framework assumes a single critical turning point; scenarios where subtle, compound suboptimal actions accumulate into failure warrant further investigation.
- **Cumulative Prefix Inference Overhead**: Auditing at every step of a long multi-agent run incurs computational costs scaling with trajectory length, calling for incremental key-value caching or adaptive auditing frequencies.
- **Absence of Recovery Orchestration**: The paper establishes early alarm and localization capabilities, leaving active rollback, agent reassignment, and state repair mechanisms to future research.

## Related Work & Insights
- **vs Who&When / AgenTracer**: While Who&When benchmarks retrospective failure attribution on completed runs, AgentForesight performs prefix-restricted auditing on unfolding traces without observing future states.
- **vs AgentDebug / Reflexion**: Post-hoc self-reflection prompts applied to partial prefixes fail to distinguish exploratory actions from fatal bugs (AgentDebug achieves only 9.63% Exact-F1 online). AgentForesight demonstrates that specialized RL boundary alignment is essential.
- **vs Process Reward Models (PRMs)**: PRMs assign scalar quality scores to discrete reasoning steps; AgentForesight emits structured verdicts containing categorical flags, exact step pointers, and responsible agent roles.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers online auditing for multi-agent failure and proposes a tailored coarse-to-fine RL recipe]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 22K trajectories, multiple domains, open/closed baselines, and external transfer]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous mathematical formulation, clear narrative, and detailed reproducibility specifications]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, deployable safeguard for real-world multi-agent runtime reliability]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Automata from Agent Traces: Failure and Next-Step Prediction](automata_from_agent_traces_failure_and_next_step_prediction.md)
- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](colosseum_auditing_collusion_in_cooperative_multi_agent_systems.md)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] CASPIAN: Online Detection and Attribution of Cascade Attacks in LLM Multi-Agent Systems via Cross-Channel Causal Monitoring](https://en.papernotes.org/NeurIPS2026/llm_agent/caspian_online_detection_and_attribution_of_cascade_attacks_in_llm_multi-agent_s/)
- [\[ACL 2026\] Seeing the Whole Elephant: A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems](https://en.papernotes.org/ACL2026/llm_agent/seeing_the_whole_elephant_a_benchmark_for_failure_attribution_in_llm-based_multi/)

</div>

<!-- RELATED:END -->
