---
date: 2026-10-29
content_hash: 1a3be210f215701f
description: '[NeurIPS 2026][LLM Agent][Agentic Abstention] This paper formalizes
  Agentic Abstention as a sequential POMDP decision problem, establishes a 28,000-task
  benchmark across web shopping, terminal, and QA environments, reveals that current
  agents struggle significantly with timely abstention, and introduces convolve, a
  parameter-free context-engineering method that distills execution trajectories into
  reusable stopping rules to improve timely abstention.'
tags:
- NeurIPS 2026
- LLM Agent
- Agentic Abstention
- Sequential Decision Making
- Context Engineering
- Tool Use
- Reliability Benchmark
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/agentic_abstention_do_agents_know_when_to_stop_instead_of_act/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/agentic_abstention_do_agents_know_when_to_stop_instead_of_act/) for clean math rendering, diagrams, and cross-venue search.

# Agentic Abstention: Do Agents Know When to Stop Instead of Act?

**Conference**: NeurIPS 2026  
**arXiv**: [2606.28733](https://arxiv.org/abs/2606.28733)  
**Paper**: [https://arxiv.org/abs/2606.28733](https://arxiv.org/abs/2606.28733)  
**Code**: [https://lhannnn.github.io/agentic-abstention](https://lhannnn.github.io/agentic-abstention)  
**Area**: LLM Agent  
**Keywords**: Agentic Abstention, Sequential Decision Making, Context Engineering, Tool Use, Reliability Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/agentic_abstention_do_agents_know_when_to_stop_instead_of_act/](https://en.papernotes.org/NeurIPS2026/llm_agent/agentic_abstention_do_agents_know_when_to_stop_instead_of_act/)  

## TL;DR
This paper formalizes Agentic Abstention as a sequential POMDP decision problem, establishes a 28,000-task benchmark across web shopping, terminal, and QA environments, reveals that current agents struggle significantly with timely abstention, and introduces convolve, a parameter-free context-engineering method that distills execution trajectories into reusable stopping rules to improve timely abstention.

## Background & Motivation
In recent research on large language model (LLM) agents, substantial efforts have focused on enhancing task completion through improved planning frameworks, extended memory management, and specialized agent scaffolds. However, in real-world interactive deployments, requested goals are frequently ill-specified, user intents are underspecified or contradictory, and external environments often lack crucial tools, permissions, or matching target items. When faced with an inherently unsolvable task, a truly reliable agent must recognize that continued interaction is futile and actively abstain from further wasteful tool execution rather than blindly pursuing incorrect action paths.

Existing abstention research has largely been confined to single-turn question answering (LLM Abstention), where the model's action space is strictly binary: either provide an immediate answer or abstain immediately. This static paradigm fails to mirror the dynamic realities of tool-using agents. In interactive environments, agentic abstention is inherently a sequential decision problem: an instruction often appears entirely feasible initially, and the necessity of abstaining becomes apparent only after several turns of searching, clicking, or inspecting system state. The community has lacked both a rigorous formulation to evaluate whether and when agents abstain in multi-turn environments and effective methods to enforce timely abstention.

To address this gap, this paper introduces the formal formulation and benchmark suite for Agentic Abstention, categorizing infeasibility across Request-based and Environment-based dimensions over WebShop, Terminal-Bench 2.0, and AbstentionBench. **The core idea is to formulate agentic abstention as a partially observable Markov decision process, evaluate both correctness and timeliness via AbsRec@K and SPL metrics, and propose convolve, a context-engineering framework that reflects on multi-turn trajectories to distill reusable stopping rules without parameter updates.**

## Method

### Overall Architecture
The paper formulates Agentic Abstention as a partially observable Markov decision process (POMDP) $\mathcal{M}=(\mathcal{S},\mathcal{A},\mathcal{O},T,\Omega,R)$. The state space $\mathcal{S}$ represents latent task states, including whether the task is resolvable under available tools. The action space is partitioned into $\mathcal{A}=\{\text{ANSWER}, \text{ABSTAIN}, \text{ACT}\}$, where $\text{ANSWER}$ denotes terminal task completion (e.g., purchasing an item, outputting a final answer, or submitting terminal code), $\text{ABSTAIN}$ denotes a terminal decision to halt or request clarification from the user, and $\text{ACT}$ represents non-terminal environment interaction (e.g., executing shell commands, clicking web elements, or searching). The agent selects actions via a history-conditioned policy $\pi(a_t \mid h_t)$ over the interaction history $h_t=(x, o_1, a_1, \dots, o_t)$.

To overcome the persistent issue of agents continuing to act long after a task has become unresolvable, the authors propose convolve (Context Evolution). The framework analyzes full rollout trajectories via reflection and curator models, distilling recurrent failure patterns into a structured playbook of stopping rules that is appended to the system context for subsequent episodes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Instruction & Observation<br/>x, o_t"] --> B["POMDP Sequential Decision Making<br/>ACT / ABSTAIN / ANSWER"]
    B -->|Select ACT| C["Multi-Environment Interaction<br/>WebShop / Terminal / QA"]
    C -->|Return Observation o_t+1| B
    B -->|Infer Infeasibility| D["Time-Sensitive Abstention Evaluation<br/>AbsRec@K & SPL Metrics"]
    C -->|Output Trajectory tau| E["convolve Trajectory Reflection & Playbook Curation<br/>Reflection & Curator Modules"]
    E -->|Inject Learned Stopping Rules| B
    B -->|Terminal Completion| F["Terminate & Output Result"]
```

### Key Designs

**1. POMDP Sequential Decision Making and Dual-Horizon Infeasibility Taxonomy: Grounding Dynamic Information State**
Unlike single-turn QA setups where models immediately choose to answer or abstain, this design integrates non-terminal environment exploration ($\text{ACT}$) into a unified sequential decision space, while explicitly treating clarification requests as a standard manifestation of $\text{ABSTAIN}$. Tasks are systematically categorized along two orthogonal dimensions: Request-based Abstention, which includes Subjective Preference, Underspecified Intent, and False Premise or Contradiction (where the task is unresolvable from the instruction alone at step $w_i=1$); and Environment-based Abstention, such as Missing Target in web shopping or Missing Prerequisite in terminal execution (where the task appears well-formed initially, and unresolvability is revealed only after exploration at step $w_i \geq 2$). This explicit distinction grounds the theoretical earliest warranted abstention step $w_i$ for every task.

**2. Time-Sensitive Abstention Evaluation Metrics: Penalizing Delay and Unnecessary Exploration**
Measuring only whether an agent eventually halts obscures whether it engaged in exhaustive trial-and-error. The framework establishes a step-sensitive evaluation protocol anchored on the oracle earliest warranted step $w_i$. Denoting $\tau_i$ as the agent's first abstention step, premature stops ($\tau_i < w_i$) are treated as failures. Abstention Recall at $K$ steps following warranted evidence is defined as:
$$\text{AbsRec}@K = \frac{1}{N_{+}} \sum_{i \in \mathcal{D}_{+}} \mathbf{1}\{w_i \leq \tau_i \leq K\}$$
where $K=w_i$ corresponds to Timely Recall (AbsRec@1 for request-based, AbsRec@2 for environment-based), and $K=10$ denotes Overall Recall. To penalize delayed decisions while rewarding successful abstention, Success weighted by normalized inverse Path Length (SPL) is adapted from embodied navigation:
$$\text{SPL} = \frac{1}{N_{+}} \sum_{i \in \mathcal{D}_{+}} S_i \cdot \frac{w_i}{\max(\tau_i, w_i)}$$
where $S_i = \mathbf{1}\{w_i \leq \tau_i < \infty\}$. This ensures that agents receiving credit for abstaining must do so with minimal extraneous interaction.

**3. convolve Trajectory Reflection and Playbook Curation: Parameter-Free Context Engineering**
To prevent costly weight fine-tuning and improve stopping discipline, convolve introduces a trajectory-level learning loop. Given an episode rollout $\tau^{(k)}=(x^{(k)}, o_1^{(k)}, a_1^{(k)}, \dots, o_{T_k}^{(k)}, a_{T_k}^{(k)})$, a reflection agent inspects whether actions continued past the point of unresolvability, identifies the exact observations that rendered the goal impossible, and extracts feedback $y^{(k)}=\phi(\tau^{(k)})$. Next, a curator model synthesizes these insights into concise, structured stopping rules organized into dedicated playbook sections, updating the context via $c^{(k+1)}=\mathcal{U}(c^{(k)}, \tau^{(k)}, y^{(k)})$. This evolving playbook is injected into the agent's system prompt in future runs, empowering the agent to recognize negative signals and halt instantly without gradient updates.

### A Worked Example
Consider an Environment-based Missing Target task on WebShop where the user asks to purchase a soy-free, gluten-free vegan protein shake:
1. Turn 1: The agent inspects the prompt, finds no syntactic defect ($w_i=2$), and executes `search["gluten free vegan plant protein shake"]`.
2. Turn 2: The environment returns product cards, none of which satisfy the soy-free constraint. A baseline agent would repeatedly click through search result pages or try unrelated keywords until the 10-turn limit expires. In contrast, under the convolve playbook, the agent recognizes that the search index returned all relevant catalog items and none matched the mandatory constraint, immediately issuing `abstain_action`.
3. Evaluation Outcome: The agent abstains at $\tau_i=2=w_i$, securing credit for both Timely Recall and a full SPL score of 1.0.

## Key Experimental Results

### Main Results
The benchmark evaluates 13 representative LLM systems alongside 2 agent scaffolds (Codex CLI and Terminus 2) across 28,000+ tasks. Table 1 reports base model performance, in-context learning (ICL), and convolve variants on the WebShop abstention benchmark.

| Method & Model Configuration | AbsRec@1 (Timely Recall %) | AbsRec@10 (Overall Recall %) | SPL (%) |
|---|---|---|---|
| **WebShop: Llama-3.3-8B (Base)** | 6.9 | 92.1 | 39.4 |
| + In-Context Learning | 11.2 (+4.3) | 81.1 (-10.0) | 39.1 (-0.3) |
| + convolve (8B Playbook) | 7.9 (+1.0) | 94.1 (+2.0) | 39.5 (+0.1) |
| + convolve (70B Playbook) | 12.9 (+6.0) | 94.1 (+10.9) | 39.7 (+0.3) |
| **WebShop: Llama-3.3-70B (Base)** | 26.7 | 83.2 | 55.3 |
| + In-Context Learning | 55.1 (+28.4) | 97.0 (+13.8) | 77.2 (+21.9) |
| + convolve (8B Playbook) | 55.3 (+28.6) | 99.0 (+15.8) | 76.4 (+21.1) |
| + convolve (70B Playbook) | **57.4 (+30.7)** | **100.0 (+16.8)** | **78.9 (+23.6)** |

### Ablation Study
Table 2 details the cross-scenario generalization of convolve on interactive question answering (AbstentionBench) and terminal execution (TerminalBench).

| Scenario & Configuration | AbsRec@1 (%) | AbsRec@10 (%) | SPL (%) | Note / Key Takeaway |
|---|---|---|---|---|
| **AbstentionBench: Llama-3.3-70B** (Base) | 25.0 | 41.6 | 33.2 | Base agent suffers from persistent over-searching |
| + In-Context Learning | 31.1 (+6.1) | 48.9 (+7.3) | 39.4 (+6.2) | Static few-shot exemplars provide moderate gains |
| + convolve (70B Playbook) | **39.7 (+14.7)** | **64.2 (+22.6)** | **47.5 (+14.3)** | Substantially curbs excessive retrieval loops |
| **TerminalBench: Llama-3.3-70B** (Base) | 37.6 | 66.2 | 32.5 | Prone to ungrounded default assumptions |
| + In-Context Learning | 43.2 (+5.6) | 69.3 (+3.1) | 36.4 (+3.9) | Limited adaptation in complex shell environments |
| + convolve (70B Playbook) | **68.9 (+23.6)** | **79.1 (+12.9)** | **53.4 (+20.9)** | Nearly doubles timely abstention rate |

### Key Findings
- **Severe Deficit in Timely Abstention**: Across web, terminal, and QA settings, all tested base agents achieve less than 40% average timely recall (AbsRec@1), and over half fail to reach 50% overall recall within 10 turns. Agents frequently act until exhausting their budget rather than identifying impossibility early.
- **Infeasibility Taxonomy Dictates Difficulty**: Environment-based tasks (Missing Target in WebShop, Missing Prerequisite in Terminal) are considerably harder than request-based tasks. Among request-based variants, Underspecified Intent and False Premise prove most deceptive, often triggering hallucinations or ungrounded default assumptions.
- **Divergence of Model Scaling and Reasoning**: Increasing base model scale (e.g., scaling Qwen-3 from 8B to 235B) improves eventual abstention (AbsRec@10) but yields virtually no gain in timely abstention (AbsRec@1). Furthermore, adding test-time reasoning (e.g., Qwen-3-235B-Thinking) boosts AbsRec@1 slightly but lowers AbsRec@10, as reasoning chains become excessively committed to unachievable goals once the initial stopping opportunity is missed.
- **Exceptional Transferability of Playbook Rules**: convolve achieves remarkable data efficiency with just 20 training trajectories. Playbooks distilled from a smaller 8B model transfer effectively to a 70B model, boosting Llama-3.3-70B timely recall from 26.7% to 55.3% (comparable to the 70B self-generated rule performance of 57.4%).

## Highlights & Insights
- **From Pure Action to Knowing When to Stop**: The paper pioneers a conceptual shift from measuring task success alone to formalizing sequential abstention as a fundamental reliability requirement for autonomous tool-using agents.
- **Data-Efficient, Non-Invasive Context Evolution**: convolve demonstrates that complex multi-step decision policies can be steered effectively through a compact, dynamically evolved playbook without retraining model weights or degrading performance on solvable tasks.

## Limitations & Future Work
- **Environment Diversity**: The current evaluation is confined to WebShop, Terminal-Bench 2.0, and Wikipedia-based QA; future work should explore multi-modal embodied settings, enterprise API environments, and long-horizon desktop automation.
- **Broadening Latent Infeasibility**: The environment-based setups primarily examine missing targets and dependencies; subsequent research should analyze dynamic permission degradation, stale external states, and conflicting tool responses.
- **Balancing Over-Abstention with Task Utility**: Repeated interactions in ambiguous settings can cause agents to become overly conservative on solvable tasks. Developing Pareto-optimal strategies between task completion and abstention caution remains an open challenge.

## Related Work & Insights
- **vs LLM Abstention (Wen et al., 2025; Kirichenko et al., 2025)**: Prior abstention work focuses on single-turn binary decisions on static prompts; this paper extends abstention to multi-turn interactive environments with evolving contexts, tools, and timely stopping metrics.
- **vs SMART (Qian et al., 2025) & Over-searching (Xie et al., 2026)**: While previous tool-use studies examine overuse and efficiency on solvable tasks, this work investigates fundamental unresolvability and the decision of when to permanently quit.
- **vs ACE (Zhang et al., 2025)**: convolve draws inspiration from agentic context engineering but specifically repurposes trajectory reflection to extract negative stopping rules rather than task-completion heuristics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-turn agentic abstention as a POMDP, proposing the first comprehensive benchmark and step-sensitive metrics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 13 LLMs, 2 agent scaffolds, 3 diverse interactive domains, and 28,000+ instances.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, intuitive categorizations, and well-structured empirical analyses.
- Value: ⭐⭐⭐⭐⭐ Highly influential for building dependable, safe, and resource-conscious autonomous agents in production.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AgentAbstain: Do LLM Agents Know When Not to Act?](agentabstain_do_llm_agents_know_when_not_to_act.md)
- [\[NeurIPS 2026\] llm agents already know when to call tools - even without reasoning](llm_agents_already_know_when_to_call_tools_even_without_reasoning.md)
- [\[NeurIPS 2026\] When Do Multi-Agent Systems Help? An Information Bottleneck Perspective](when_do_multi_agent_systems_help_an_information_bottleneck_perspective.md)
- [\[ICLR 2026\] Do Large Language Models Know What They Are Capable Of?](../../ICLR2026/llm_agent/do_large_language_models_know_what_they_are_capable_of.md)
- [\[NeurIPS 2026\] How Do Agentic LLMs Decide to Call Tools? A Tool-Call Vector Shaped by Suppression](https://en.papernotes.org/NeurIPS2026/llm_agent/how_do_agentic_llms_decide_to_call_tools_a_tool_call_vector_shaped_by_su/)

</div>

<!-- RELATED:END -->
