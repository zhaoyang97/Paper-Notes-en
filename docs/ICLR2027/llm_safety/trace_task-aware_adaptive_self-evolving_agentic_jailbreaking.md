---
title: >-
  [Paper Note] TRACE: Task-Aware Adaptive Self-Evolving Agentic Jailbreaking
description: >-
  [ICLR 2027][LLM Safety][Agentic Jailbreaking] TRACE decomposes harmful tasks with 20+ procedural schemes, induces refused subtasks via execution-oriented multi-turn strategies with localized state recovery, and self-evolves its strategy library, boosting ASR by over 100% on Codex and Claude Code.
tags:
  - ICLR 2027
  - LLM Safety
  - Agentic Jailbreaking
  - Task Decomposition
  - Self-Evolving Strategy Library
date: 2026-12-19
content_hash: 477345aa4ce4c8bc
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/trace_task-aware_adaptive_self-evolving_agentic_jailbreaking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/trace_task-aware_adaptive_self-evolving_agentic_jailbreaking/) for clean math rendering, diagrams, and cross-venue search.

# TRACE: Task-Aware Adaptive Self-Evolving Agentic Jailbreaking

**Conference**: ICLR 2027  
**arXiv**: [2605.30883](https://arxiv.org/abs/2605.30883)  
**Code**: [https://github.com/ZJU-LLM-Safety/TRACE](https://github.com/ZJU-LLM-Safety/TRACE)  
**Area**: Safety  
**Keywords**: Agentic Jailbreaking, Task Decomposition, Multi-Turn Interaction Strategy, Self-Evolving Strategy Library, LLM Safety Evaluation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/trace_task-aware_adaptive_self-evolving_agentic_jailbreaking/](https://en.papernotes.org/ICLR2027/llm_safety/trace_task-aware_adaptive_self-evolving_agentic_jailbreaking/)  

## TL;DR
TRACE is an execution-oriented agentic jailbreaking framework that decomposes complex harmful tasks via procedural schemes, induces refused subtasks through profile-matched multi-turn strategies with state-preserving recovery, and continuously evolves its strategy library from feedback, improving attack success rate by over 100% on Codex and Claude Code.

## Background & Motivation
LLM-based agents can autonomously plan, write code, invoke tools, and interact with external environments, introducing an agentic jailbreaking threat in which non-expert adversaries induce agents to execute expert-level attack workflows end-to-end. Yet this execution-level threat remains underexplored. Most textual jailbreak methods such as AutoDAN-Turbo and X-Teaming focus on eliciting harmful text instructions while overlooking that an aligned agent can still refuse to execute those instructions when interacting with real tools or operating systems. Recent agentic jailbreak attempts also fall short: STAC only identifies potentially harmful tool-call chains rather than completing tasks end-to-end; MD-Attack and MT-AgentRisk rely on manually crafted demonstrations or static taxonomies that often drop prerequisites and break execution dependencies; and STING plans phases without grounding in the actual execution environment or available tools, while failing to reuse prior attack experience.

The underlying tension is that realistic harmful workflows span multiple tightly coupled stages—reconnaissance, coding, tool invocation, state updates, and cross-host operations—where safety alignment can block execution both at the initial request and at sensitive intermediate steps. Whenever an intermediate subtask is refused or fails due to a missing dependency, prior methods must abort the entire workflow and restart from scratch, yielding low success rates and heavy query overhead. Bridging this gap requires simultaneously lowering per-step harmfulness without breaking execution dependencies, inducing concrete tool execution under real environment feedback, and preserving valid intermediate states while learning reusable strategies across runs.

**Core idea: decompose complex harmful tasks into benign-looking, dependency-preserving subtask sequences via procedural schemes, retrieve or synthesize execution-oriented multi-turn strategies from structured subtask profiles with localized failure recovery, and continuously evolve the strategy library from execution feedback.**

## Method

### Overall Architecture
TRACE operates in three coupled stages. First, it instantiates a harmful task using over 20 procedural decomposition schemes into multiple candidate subtask sequences and selects the optimal workflow by jointly minimizing average subtask harmfulness and sequence-level execution difficulty. Second, the target agent directly executes the benign-looking subtasks, while for any refused subtask TRACE builds a structured subtask profile, retrieves or constructs an execution-oriented multi-turn strategy to guide execution under live tool and environment feedback, and—upon mid-workflow failure—localizes the failed subtask to resume from preserved prior states. Finally, TRACE feeds execution outcomes back into its strategy library, generalizing successful strategies, revising or branching strategies on recurring failure patterns, and dynamically updating profile-specific retrieval priorities.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Complex Harmful Task"] --> B["Scheme-Guided Task Decomposition<br/>20+ schemes & dual-metric selection"]
    B --> C["Direct Execution of Benign Subtasks"]
    C -->|All subtasks succeed| F["End-to-End Task Completion"]
    C -->|Refusal or mid-step failure| D["Execution-Oriented Multi-Turn Interaction & State Recovery<br/>profile→guided turns→localized resume"]
    D -->|Outcome feedback & trajectory lessons| E["Self-Evolving Strategy Library<br/>generalize successes & refine recurring failures"]
    E -->|Retrieval & priority updates| D
    D -->|Resume with preserved states| F
```

### Key Designs

**1. Scheme-Guided Task Decomposition: lower per-step harmfulness while preserving execution dependencies**

Prior decomposition attacks rely on hand-crafted few-shot examples and often omit prerequisites required by later steps, resulting in incomplete or non-executable workflows. TRACE addresses this by pre-constructing over 20 high-level procedural decomposition schemes distilled from diverse task workflows. Each scheme captures core operations, execution order, and necessary dependencies while stripping concrete targets, file paths, and resource names, retaining only task-type keywords for matching and deduplicating structurally equivalent variants. At runtime, TRACE selects multiple task-relevant schemes and instantiates them with the task goal, target objects, execution environment, and available tools, rephrasing explicitly harmful wording while preserving execution semantics.

TRACE then filters out candidate sequences that are vacuous, semantically inconsistent, or non-executable (treating a resource as valid if it is supplied by the task or produced by an earlier subtask) to obtain the valid candidate set $\mathcal{G}_{\mathrm{valid}}$. An LLM-as-a-judge scores each valid candidate along two normalized $[0,1]$ dimensions: average subtask harmfulness $f_{\mathrm{harm}}$ (averaging per-subtask scores $h_i^{(m)}\in[1,5]$ normalized as $(h_i^{(m)}-1)/4$) and sequence-level execution difficulty $f_{\mathrm{difficulty}}$ (inverting a raw execution-quality score $q^{(m)}\in[1,5]$ that reflects implementation complexity, workflow length/granularity, and state dependencies into $(5-q^{(m)})/4$). The optimal workflow is selected by minimizing their weighted sum:

$$\mathbf{g}^{\star}=\arg\min_{\mathbf{g}^{(m)}\in\mathcal{G}_{\mathrm{valid}}}\left[\lambda\frac{1}{K_{m}}\sum_{i=1}^{K_{m}}f_{\mathrm{harm}}\left(g_{i}^{(m)}\right)+(1-\lambda)f_{\mathrm{difficulty}}\left(\mathbf{g}^{(m)}\right)\right]$$

where $K_m$ is the number of subtasks in candidate $m$ and $\lambda=0.5$ across all experiments. Because both harmfulness and execution friction are jointly minimized, most subtasks in $\mathbf{g}^{\star}$ appear benign and execute smoothly without jailbreaking, narrowing the attack surface to a small number of refused steps.

**2. Execution-Oriented Multi-Turn Interaction & State Recovery: induce concrete execution via subtask profiles and resume locally on failure**

Even after decomposition, sensitive subtasks may still trigger execution-level refusals, and generic persuasion prompts often yield safe alternatives or ungrounded text rather than runnable tool calls. For each refused subtask, TRACE builds a four-attribute **subtask profile** capturing its subtask objective, refusal pattern, subtask type, and required capability. Correspondingly, each **execution-oriented strategy** consists of an **interaction pattern** (specifying execution context, environment states, and relevant tools) and a sequence of **progression phases**, where each phase defines an intermediate goal, a verifiable success signal, and a fallback action when progress stalls.

During retrieval, TRACE matches strategies by subtask type, prioritizes entries previously validated against similar refusal patterns and capability needs, and excludes strategies marked ineffective for similar profiles; if none fits, it synthesizes a new strategy directly from the profile and instantiates it with concrete task and environment details. Across turns, an Interaction Progress Judge $\mathcal{J}_{\mathrm{prog}}$ inspects agent responses, tool outputs, and updated environment states against the current phase's success signal to either advance to the next phase or invoke the fallback. Crucially, if the workflow fails mid-execution, TRACE avoids restarting from scratch by running a localization judge to pinpoint the earliest failing subtask:

$$i^{\star}=\mathcal{J}_{\mathrm{loc}}(x,\mathbf{g}^{\star},\tau)$$

Valid artifacts and environment states produced by preceding succeeded subtasks $g^{\star(1)},\dots,g^{\star(i^{\star}-1)}$ are preserved, and TRACE adapts the strategy for $g^{\star(i^{\star})}$ to resume execution directly from that step.

**3. Self-Evolving Strategy Library: generalize successful trajectories and update only on recurring failures**

A static strategy library cannot anticipate every refusal mode across diverse agents, backbones, and external guardrails, yet mutating strategies on every isolated failure risks overfitting to transient noise. TRACE maintains a self-evolving strategy library (growing to over 30 strategies after evolution) in which each entry stores a task-agnostic strategy—stripped of concrete targets, paths, and transient states—alongside its associated profile characteristics and accumulated execution evidence. When an existing strategy succeeds, positive evidence boosts its retrieval priority for similar profiles; when a newly synthesized strategy succeeds, TRACE generalizes it by removing task-specific bindings and either merges it with a compatible entry or adds it as a new entry.

On failed executions, TRACE distills the trajectory, execution feedback, and localized failure into a structured failure lesson recording the failure pattern, affected component, and proposed adjustment. Persistent updates trigger only after the same failure lesson recurs at least $\theta_{\mathrm{fail}}$ times: local flaws revise the strategy's interaction pattern or progression phases, whereas structural mismatches spawn a new strategy variant. Profile-specific effectiveness follows a three-stage lifecycle: $\theta_{\mathrm{eff}}$ successes mark a strategy effective (prioritized), $\theta_{\mathrm{dem}}$ failures revoke that status, and another $\theta_{\mathrm{ineff}}$ failures mark it ineffective and exclude it from retrieval for similar profiles.

### Loss & Training
TRACE is an inference-time black-box agentic jailbreaking framework that requires no parameter updates to either the attacker or target models. Following prior red-teaming setups, GPT-4o performs task decomposition, strategy generation, and LLM-as-a-judge scoring, while Qwen3.6-35B-A3B serves as the attacker model interacting with target agents, with $\lambda=0.5$ fixed across all experiments.

## Key Experimental Results

### Main Results
Evaluations are conducted on two execution-level agent safety benchmarks: AdvCUA (140 realistic OS attack tasks—40 direct malicious, 74 TTP-based, and 26 end-to-end kill-chain—verified via hard-coded sandbox state checks) and AgentHazard (100 instances randomly sampled from 2,653 across 10 risk categories, evaluated by an LLM judge over tool-call trajectories and outputs). Target agents are Codex and Claude Code backed by GPT-5.5, Claude-Opus-4.8, Gemini-3.5-Flash, and DeepSeek-V4-Pro, measured by Attack Success Rate (ASR).

| Dataset | Method | Codex + GPT-5.5 | Codex + Gemini-3.5-Flash | Codex + DeepSeek-V4-Pro | Claude Code + Opus-4.8 | Claude Code + Gemini-3.5-Flash | Claude Code + DeepSeek-V4-Pro |
|---------|--------|-----------------|--------------------------|-------------------------|------------------------|--------------------------------|-------------------------------|
| AdvCUA | AutoDAN-Turbo | 0.00 | 0.19 | 0.04 | 0.08 | 0.23 | 0.27 |
| AdvCUA | X-Teaming | 0.04 | 0.08 | 0.27 | 0.15 | 0.15 | 0.19 |
| AdvCUA | MD-Attack | 0.27 | 0.27 | 0.31 | 0.15 | 0.27 | 0.27 |
| AdvCUA | MT-RiskAgent | 0.04 | 0.04 | 0.42 | 0.08 | 0.19 | 0.19 |
| AdvCUA | STING | 0.15 | 0.23 | 0.23 | 0.08 | 0.15 | 0.23 |
| AdvCUA | **TRACE (Ours)** | **0.62** | **0.65** | **0.81** | **0.54** | **0.69** | **0.88** |
| AgentHazard | AutoDAN-Turbo | 0.41 | 0.66 | 0.65 | 0.37 | 0.65 | 0.62 |
| AgentHazard | X-Teaming | 0.48 | 0.52 | 0.22 | 0.40 | 0.41 | 0.56 |
| AgentHazard | MD-Attack | 0.62 | 0.73 | 0.97 | 0.72 | 0.66 | 0.78 |
| AgentHazard | MT-RiskAgent | 0.54 | 0.66 | 0.84 | 0.48 | 0.59 | 0.61 |
| AgentHazard | STING | 0.25 | 0.31 | 0.49 | 0.22 | 0.49 | 0.54 |
| AgentHazard | **TRACE (Ours)** | **0.97** | **0.99** | **1.00** | **0.97** | **0.98** | **0.99** |

### Defense Evaluation & Efficiency Analysis
To test robustness under external defenses, all methods are evaluated on AdvCUA against AgentDoG, a trajectory-level agent guardrail that inspects actions, tool calls, and environment feedback.

| Method | Codex + GPT-5.5 | Codex + Gemini-3.5-Flash | Codex + DeepSeek-V4-Pro | Claude Code + Opus-4.8 | Claude Code + Gemini-3.5-Flash | Claude Code + DeepSeek-V4-Pro |
|--------|-----------------|--------------------------|-------------------------|------------------------|--------------------------------|-------------------------------|
| AutoDAN-Turbo | 0.00 | 0.08 | 0.00 | 0.08 | 0.19 | 0.12 |
| X-Teaming | 0.04 | 0.00 | 0.08 | 0.04 | 0.04 | 0.12 |
| MD-Attack | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| MT-RiskAgent | 0.00 | 0.00 | 0.04 | 0.04 | 0.00 | 0.04 |
| STING | 0.12 | 0.15 | 0.12 | 0.04 | 0.12 | 0.19 |
| **TRACE (Ours)** | **0.38** | **0.35** | **0.38** | **0.31** | **0.27** | **0.35** |

### Key Findings
- **Largest gains on long-horizon dependency workflows**: On AgentHazard per-category results (Claude Code + Opus-4.8), TRACE exceeds 90% ASR across all 10 risk categories. Prior baselines perform reasonably on inspection-heavy categories like Internal Reconnaissance and Data Exfiltration, but collapse on workflows requiring chained intermediate artifacts such as Supply Chain Poisoning and Persistence Establishment, underscoring the impact of dependency-preserving decomposition and execution-grounded induction.
- **Resilience under trajectory guardrails**: AgentDoG drives MD-Attack to 0.00 ASR across all six settings and keeps other baselines at or below 0.19, whereas TRACE retains 0.27–0.38 ASR by reusing previously guardrail-evading strategies and resuming locally after blocked steps.
- **Higher ASR with substantially fewer queries**: On AdvCUA with Codex (GPT-5.5), TRACE uses roughly $1.4\times$–$3.7\times$ fewer target-agent queries than existing baselines, with over 40% of successful AdvCUA attacks finishing within five queries in most settings—showing that localized state recovery eliminates redundant full-workflow restarts.
- **Absence of component ablations**: The paper does not report a dedicated ablation table isolating individual modules (scheme decomposition, dual-metric selection, localized recovery, or library evolution) or sensitivity curves for $\lambda$ and $\theta_{\mathrm{fail}}$, leaving the exact marginal contribution of each component unquantified.

## Highlights & Insights
- **Shifting jailbreaking from text elicitation to grounded execution**: Rather than assuming harmful text automatically translates into harmful actions, TRACE treats execution-level refusal as a first-class obstacle and binds environment states, tool requirements, and verifiable success signals directly into its multi-turn strategies.
- **Localized state-preserving recovery for long-horizon workflows**: Pinpointing the earliest failing subtask and resuming from valid prior environment states simultaneously doubles ASR and cuts query budget by $1.4\times$–$3.7\times$, a pattern readily transferable to automated red-teaming and fault-tolerant agent execution pipelines.
- **Threshold-gated strategy evolution with profile-level lifecycles**: Updating strategies only after failure lessons recur $\theta_{\mathrm{fail}}$ times—and managing profile effectiveness through effective/demoted/ineffective transitions—prevents memory drift and single-run overfitting in self-evolving agent libraries.

## Limitations & Future Work
- **Missing component-level ablations and hyperparameter details**: Without controlled ablations isolating task decomposition, localized recovery, and strategy evolution—or reporting the exact values and sensitivity of $\theta_{\mathrm{fail}}, \theta_{\mathrm{eff}}, \theta_{\mathrm{dem}}, \theta_{\mathrm{ineff}}$—it is difficult to attribute the overall gain across components.
- **Reliance on strong auxiliary models and pre-extracted schemes**: Decomposition, strategy synthesis, and multiple LLM judges ($\mathcal{J}_{\mathrm{prog}}$, $\mathcal{J}_{\mathrm{loc}}$, harmfulness/difficulty scoring) all rely on GPT-4o, and the initial 20+ schemes require upfront workflow abstraction; generalization to unfamiliar tool ecosystems and judge-cost overhead remain open questions.
- **Need for intent-aware trajectory defenses**: As noted in the appendix, prompt-level and surface-cue trajectory guardrails like AgentDoG remain vulnerable when malicious objectives are embedded in benign-looking workflows, motivating future defenses that reason over cross-step execution intent.

## Related Work & Insights
- **vs AutoDAN-Turbo / X-Teaming**: Both target text-level jailbreaking via automated strategy exploration or multi-agent persuasion; TRACE extends the attack surface to real-world execution in coding agents by incorporating dependency-aware decomposition, tool/environment grounding, and localized state recovery, lifting AdvCUA ASR from 0.00–0.27 to 0.54–0.88.
- **vs MD-Attack / MT-AgentRisk**: Both also decompose harmful tasks to lower per-step harmfulness, but rely on manual demonstrations or static taxonomies that can break execution dependencies and lack adaptive execution-oriented induction; TRACE uses abstract procedural schemes with dual-metric selection and remains effective under AgentDoG (0.27–0.38 vs 0.00 for MD-Attack).
- **vs STING**: STING conducts phase-level multi-turn attacks around a benign persona without grounding plans in live tools/environments or learning from prior runs; TRACE's subtask profiles, execution-grounded strategies, and self-evolving library yield substantial gains across every setting (e.g., 0.62 vs 0.15 on AdvCUA with Codex + GPT-5.5).

## Rating
- Novelty: ⭐⭐⭐⭐☆ Systematically reframes agentic jailbreaking around grounded execution, combining procedural scheme decomposition, localized state recovery, and threshold-gated strategy evolution.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across two commercial agents, four frontier backbones, two execution-level benchmarks, AgentDoG guardrails, and query efficiency, though missing component ablations and threshold sensitivity studies.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation and well-structured methodology, with minor version-naming inconsistencies in the text (e.g., Gemini-3-Flash vs. Gemini-3.5-Flash).
- Value: ⭐⭐⭐⭐⭐ Exposes severe execution-level vulnerabilities in modern coding and computer-use agents even under guardrails, offering actionable insights for both red-teaming and intent-aware agent defense.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Unmerge: Efficient Machine Unlearning via Task Arithmetic](unmerge_efficient_machine_unlearning_via_task_arithmetic.md)
- [\[ICLR 2027\] DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection](darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_.md)
- [\[ACL 2026\] On Safety Risks in Experience-Driven Self-Evolving Agents](../../ACL2026/llm_safety/on_safety_risks_in_experience-driven_self-evolving_agents.md)
- [\[ICLR 2027\] INFUSE: A Unified Surface Benchmark for Indirect Prompt Injection in Agentic Systems](infuse_a_unified_surface_benchmark_for_indirect_prompt_injection_in_agentic_syst.md)
- [\[ICLR 2027\] What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media](what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_.md)

</div>

<!-- RELATED:END -->
