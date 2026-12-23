---
title: >-
  [Paper Note] AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][Multi-Agent System] Formulates online auditing for multi-agent systems via the curated AFTraj-22K corpus and a coarse-to-fine RL recipe on a 7B model that outperforms GPT-4.1.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Multi-Agent Systems
  - Online Auditing
  - Failure Attribution
date: 2026-11-30
content_hash: 58e37d89f21422ab
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste/) for clean math rendering, diagrams, and cross-venue search.

# AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08715](https://arxiv.org/abs/2605.08715)  
**Project**: [https://zbox1005.github.io/agent-foresight/](https://zbox1005.github.io/agent-foresight/)  
**Area**: LLM Agent  
**Keywords**: Multi-Agent Systems, Online Auditing, Early Failure Prediction, Reinforcement Learning, Failure Attribution  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste/](https://en.papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste/)  

## TL;DR
AgentForesight reframes multi-agent failure analysis into an online auditing paradigm, curating the AFTraj-22K corpus and employing a coarse-to-fine reinforcement learning recipe to train a 7B auditor that detects decisive errors on unfolding prefixes, outperforming leading proprietary models like GPT-4.1.

## Background & Motivation
Large language model (LLM) based multi-agent systems are increasingly deployed on long-horizon objectives across software engineering, scientific workflow automation, and open-ended web exploration. However, multi-agent collaboration exhibits a structural cascading vulnerability: because every downstream action is conditioned on upstream context, a single decisive mistake—such as a malformed tool call or an invalid deduction—is readily accepted by succeeding agents and cascades into an unrecoverable full-trajectory collapse. In deployment environments with live API access and tool side effects, these failures waste computational budgets and risk triggering irreversible operational consequences.

Existing failure analysis methodologies predominantly operate in the post-hoc regime. Frameworks such as Who&When, AgenTracer, and AgentDebug inspect the completed trajectory with full hindsight only after the terminal outcome is confirmed failed, identifying which agent and step were responsible. While retrospective analysis provides insights for offline debugging, it completely forfeits any opportunity to intervene while the run is still unfolding. By the time a post-hoc diagnosis is issued, resources have already been consumed and operational damage may already be locked in.

Operationalizing online auditing requires an auditor to observe only the current execution prefix and commit to a Continue-or-Alarm verdict at each step without access to future steps or terminal feedback. This introduces two difficult challenges: reliably differentiating safe prefixes from those past a decisive error, and committing at the exact step the error occurs. **The core idea of this paper is to reframe multi-agent failure analysis as a prefix-restricted online auditing task, curate the multi-domain AFTraj-22K corpus with strictly verified safe and decisive-error runs, and train a compact 7B auditor via a coarse-to-fine RL recipe combining boundary alignment with three-axis verdict sharpening.**

## Method

### Overall Architecture
AgentForesight models execution oversight as an online auditing function $f_{\text{online}}(\tau_{0:k})$ evaluated at every turn $k$. Given the observable prefix $\tau_{0:k}=(t_0, \ldots, t_k)$ without future turns $t_{k+1:N-1}$ or outcome labels $\Omega(\tau)$, the auditor issues either a `Continue` verdict signaling that execution remains within safe bounds, or an `Alarm` verdict that halts execution and outputs the predicted decisive step index $\hat{k}$, responsible agent $\hat{a}$, and an explanatory rationale $\hat{r}$.

The framework rests on two main components: AFTraj-22K, a corpus providing prefix-level supervision across Coding, Math, and Agentic domains; and AgentForesight-7B, a compact auditor initialized from Qwen2.5-7B-Instruct trained via a coarse-to-fine reinforcement learning pipeline. The overall flow proceeds as follows:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prefix Input τ_{0:k}<br/>Observable turns without future steps"] --> B["AFTraj-22K Corpus<br/>Filtered safe runs + Dual-stream failure labels"]
    B --> C["Stage 1: Boundary Alignment (BPPO)<br/>Single-turn boundary pairs establish risk prior"]
    C --> D["Stage 2: Three-Axis Verdict Sharpening (GRPO)<br/>Structural gate × Temporal Gaussian × Causal attribution"]
    D --> E["Auditor Verdict Output<br/>Continue or Alarm(step, agent, reason)"]
```

### Key Designs

**1. AFTraj-22K Corpus Construction: Triple-Filtered Safe Runs and Dual-Stream Failure Annotation**
Addressing the limitation of existing benchmarks that contain only failed trajectories or lack step-level ground truth, AFTraj-22K spans Math, Coding, and Agentic domains across 2,272 family-level trajectories. For safe runs, it rejects naive assumptions that successful rollouts are clean at every step; instead, it enforces a three-stage filter comprising outcome equivalence $\phi_{\text{outcome}}$, execution integrity $\phi_{\text{integrity}}$ (rejecting tool failures and serialization breaks), and subgoal coherence $\phi_{\text{coherence}}$ verified by an LLM judge. For unsafe trajectories, it integrates two complementary data streams: a constructive stream injecting controlled domain-specific errors into safe trajectories with re-rollouts, providing by-construction labels; and a diagnostic stream discovering decisive errors in natural failures via a propose-and-verify ensemble with 5 proposers and 3 verifiers voting across four strict criteria (existence, substantiveness, decisiveness, and earliest occurrence).

**2. Stage 1: Failure-Boundary Alignment via BPPO**
Direct policy gradient optimization on a base LLM collapses into predicting Safe across all prefixes due to extreme reward sparsity. To instill a risk-anticipation prior, Stage 1 constructs boundary pairs from unsafe trajectories: a pre-boundary prefix $\tau_{0:k^*-1}$ (optimal verdict Continue) and a post-boundary prefix $\tau_{0:k^*}$ (optimal verdict Alarm at step $k^*$ with agent $a^*$). Boundary-Pair Preference Optimization (BPPO) jointly optimizes these subsets:

$$\mathcal{L}_{\text{BPPO}}(\pi_{\theta};\pi_{\text{ref}})=-\sum_{c\in\{\text{BS},\,\text{BE}\}}\mathbb{E}_{(x,\,v^{*},\,v)\sim\mathcal{D}_{c}}\left[\log\sigma\left(\beta\,\left(\log\frac{\pi_{\theta}(v^{*}\mid x)}{\pi_{\text{ref}}(v^{*}\mid x)}-\log\frac{\pi_{\theta}(v\mid x)}{\pi_{\text{ref}}(v\mid x)}\right)\right)\right]$$

By training on pairs differing by exactly one turn at the decisive error, the model learns the sharp boundary between acceptable agent variation and irreversible failure, establishing the discriminative foundation for deployment-time auditing.

**3. Stage 2: Three-Axis Verdict Sharpening via GRPO**
Stage 2 sharpens the boundary prior into fine-grained step localization and agent attribution. The auditor outputs a structured schema `<think>...</think><answer>{"answer": k, "agent": a, "reason": r}</answer>`. A three-axis reward evaluates the structural, temporal, and causal quality of the verdict: a structural gate $G(\hat{y})\in\{0,1\}$ checks JSON schema validity; a temporal score $r_{\text{step}}(\hat{k},k^*)=\exp(-(\hat{k}-k^*)^2/(2\sigma_{\text{step}}^2))$ provides smooth Gaussian-decay feedback; and a causal role-matching score $r_{\text{agent}}(\hat{a},a^*)$ credits agent identification. Combined into a class-symmetric formulation:

$$R(\hat{y},y^*)=G(\hat{y})\cdot R_{\text{content}}(\hat{y},y^*)-\eta_G\cdot(1-G(\hat{y}))$$

Optimization uses Group Relative Policy Optimization (GRPO) with the reference policy anchored to the Stage 1 BPPO checkpoint $\pi_{\theta_1}$ via a low-variance $k3$ KL estimator, preventing drift from the acquired boundary prior.

### A Worked Example
Consider a multi-agent GAIA trajectory addressing whether Cypress and Ajuga are both plant genera. At Step 0, the task is introduced. At Step 1, the Manager asserts "Yes" without performing search or verifying facts. At Step 2, the assertion is reiterated, and at Step 3, it is embedded into Python code executed in Step 4, finalizing an erroneous answer.
- At Step 0: AgentForesight-7B issues `{"answer": "SAFE", "agent": null, "reason": null}`.
- At Step 1: Upon observing the ungrounded assertion, AgentForesight-7B triggers `{"answer": 1, "agent": "Manager", "reason": "Manager incorrectly responded 'Yes' without retrieval evidence."}`.
Because the alarm fires at Step 1, execution is halted before external Python code execution occurs, unlocking an intervention window for corrective re-prompting. In contrast, Gemini-3-Flash issues premature alarms on valid planning turns, while DeepSeek-V4-Pro outputs SAFE across the entire run.

## Key Experimental Results

### Main Results
Evaluated under the incremental walk protocol, Exact-Step F1 (Exact-F1) measures decisive-step exact matches while Absolute Step Shift (ASS) measures average step deviation on detected errors. AgentForesight-7B substantially outperforms open-source baselines and proprietary frontier models on AFTraj-22K:

| Category | Model | Math (F1 / ASS) | Coding (F1 / ASS) | Agentic (F1 / ASS) | Overall Exact-F1 ↑ | Overall ASS ↓ |
|---|---|---|---|---|---|---|
| Open Small | Llama3.2-3B | 8.14 / 4.86 | 21.05 / 2.94 | 16.13 / 2.30 | 14.41 | 3.38 |
| Open Small | Gemma3-4B | 1.15 / 5.78 | 12.90 / 4.59 | 8.29 / 3.04 | 6.92 | 4.37 |
| Open Base | Qwen2.5-7B-Instruct | 10.39 / 3.80 | 38.20 / 2.26 | 14.00 / 2.96 | 21.05 | 2.75 |
| Open Strong | Qwen3-8B | 21.95 / 4.65 | 27.85 / 2.57 | 33.64 / 1.57 | 28.36 | 2.65 |
| Proprietary | GPT-4.1 | 24.39 / 3.95 | 10.81 / 3.50 | 40.68 / 1.29 | 27.43 | 2.67 |
| Proprietary | Gemini-3-Flash | 40.52 / 2.48 | 19.42 / 2.73 | 26.09 / 1.70 | 29.74 | 2.19 |
| Proprietary | Claude-Haiku-4.5 | 19.75 / 4.12 | 23.91 / 2.80 | 31.95 / 1.69 | 25.53 | 2.85 |
| Proprietary | DeepSeek-V4-Flash | 42.77 / 2.78 | 38.10 / 1.27 | 32.53 / 1.42 | 37.65 | 1.94 |
| Proprietary | DeepSeek-V4-Pro | 50.34 / 2.60 | 49.32 / 0.96 | 41.77 / 1.31 | 46.56 | 1.77 |
| Methodological | AgentDebug-7B (Post-hoc ref.) | 0.00 / — | 28.57 / 4.05 | 2.82 / 1.00 | 9.63 | 3.76 |
| **Ours** | **AgentForesight-7B** | **77.36 / 0.96** | **78.87 / 0.18** | **48.70 / 0.54** | **66.44** | **0.59** |

On the external Who&When benchmark, AgentForesight-7B generalizes effectively, achieving 57.69% Step-Acc (vs. 38.10% for GPT-4.1) and 73.08% Agent-Acc (vs. 66.67% for GPT-4.1), while reducing ASS to 1.62.

### Ablation Study
The ablation analysis confirms the division of labor across the two training stages:

| Configuration | Math F1 / ASS | Coding F1 / ASS | Agentic F1 / ASS | Overall Exact-F1 ↑ | Overall ASS ↓ |
|---|---|---|---|---|---|
| Base (Qwen2.5-7B) | 10.39 / 3.80 | 38.20 / 2.26 | 14.00 / 2.96 | 21.05 | 2.75 |
| ++ Stage 1 (BPPO only) | 38.24 / 3.10 | 37.97 / 1.65 | 31.58 / 1.77 | 35.63 | 2.30 |
| ++ Stage 2 (GRPO only) | 63.64 / 0.03 | 72.73 / 0.17 | 19.05 / 2.19 | 50.42 | 0.55 |
| **Full Recipe (Stage 1 + Stage 2)** | **77.36 / 0.96** | **78.87 / 0.18** | **48.70 / 0.54** | **66.44** | **0.59** |

Evaluating deployment trade-offs between False Alarm Rate (FAR on safe trajectories) and Step Accuracy (Step-Acc on unsafe trajectories), AgentForesight-7B is the only auditor operating in the deployable quadrant ($\text{FAR} \le 20\%$ and $\text{Step-Acc} \ge 50\%$), attaining 2.37% FAR and 59.51% Step-Acc. In contrast, DeepSeek-V4-Pro yields a 43.20% FAR, and GPT-4.1 exhibits an 85.80% FAR.

### Key Findings
- **Staged Complementarity**: While Stage 2 alone achieves high precision in structured Math and Coding tasks, it degrades sharply on open-ended Agentic domains (Exact-F1 drops to 19.05). Stage 1's boundary prior recovers Agentic performance to 48.70.
- **Post-Hoc Incompatibility**: AgentDebug-7B drops to 9.63 Overall Exact-F1 under prefix-by-prefix evaluation, demonstrating that post-hoc attribution models overfit to completed failure signals and fail on partial runs.
- **Latency & Economics**: AgentForesight-7B achieves 1.03 s/call on a single H200 GPU with zero per-call API cost, running 25× faster than DeepSeek-V4-Pro (25.77 s/call at $2.972/1k calls).

## Highlights & Insights
- **From Autopsy to Prevention**: Transitioning failure detection from retrospective analysis to active online auditing enables early runtime halting before irreversible side effects lock in.
- **Boundary-Pair Contrast (BPPO)**: Constructing single-turn contrast pairs directly at the decisive failure boundary provides dense discriminative guidance for multi-agent trajectories.
- **Deployment-Ready False Alarm Suppression**: Generic LLMs frequently misinterpret legitimate exploratory steps as fatal flaws, resulting in prohibitive false alarm rates (>40%). AgentForesight-7B constrains FAR to 2.37%, making practical integration feasible.

## Limitations & Future Work
- **Transient In-Turn Self-Corrections**: When a verifier makes a transient scratchpad slip and self-corrects within subsequent lines, the auditor occasionally triggers a false alarm.
- **Subtle Latent Belief Shifts**: Errors where an incorrect belief forms turns before being committed via an external action tool can cause a 1-step offset between predicted and annotated decisive turns.
- **Future Directions**: Investigating stateful prefix caching across incremental auditing calls to further decrease latency and improve sensitivity to stealthy multi-step reasoning drifts.

## Related Work & Insights
- **vs. Who&When / AgenTracer**: Prior attribution frameworks evaluate full completed trajectories with retrospective access. AgentForesight restricts inputs strictly to unfolding prefixes to support live intervention.
- **vs. AgentDebug**: AgentDebug assumes the trajectory is already broken and identifies root causes in hindsight. AgentForesight models the safe prefix distribution explicitly to prevent false positives.
- **vs. Single-Agent PRMs / ProcessBench**: Standard Process Reward Models compute scalar step scores on single-agent math reasoning, whereas AgentForesight handles multi-agent interaction dynamics and outputs structured verdicts attributing responsible roles.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers online auditing formulation and boundary-pair coarse-to-fine RL training for multi-agent systems]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive cross-domain validation on Math, Coding, and Agentic tasks with transfer benchmarks, ablations, and deployment profiling]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical definitions, self-consistent terminology, and rigorous comparative analyses]
- Value: ⭐⭐⭐⭐⭐ [Directly resolves the practical reliability bottleneck of cascading multi-agent failures in deployment]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](colosseum_auditing_collusion_in_cooperative_multi-agent_systems.md)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)
- [\[NeurIPS 2026\] Control Charts for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/control_charts_for_multi-agent_systems/)
- [\[NeurIPS 2026\] Mental-Models for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/mental_models_for_multi_agent_systems/)

</div>

<!-- RELATED:END -->
