---
title: "General Agent Evaluation"
description: "IBM Research and MIT propose Exgentic and the Unified Protocol, conducting the first full-factorial evaluation over 5 agent architectures × 5 backbone LLMs × 6 diverse benchmarks, uncovering generality sinks and showing general agents match domain specialists."
tags: [AI Agent, General Agent, Evaluation, Benchmark, MCP, Tool Calling, Code Agent, NeurIPS 2026]
date: 2026-10-30
content_hash: 80e0a87fa5d78eb2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/general_agent_evaluation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/general_agent_evaluation/) for clean math rendering, diagrams, and cross-venue search.

# General Agent Evaluation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.22953](https://arxiv.org/abs/2602.22953)  
**Code**: [https://www.exgentic.ai](https://www.exgentic.ai)  
**Area**: LLM Agent  
**Keywords**: General Agent Evaluation, Unified Protocol, Exgentic Benchmark Harness, Factorial Study, Generality Sinks  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/general_agent_evaluation/](https://en.papernotes.org/NeurIPS2026/llm_agent/general_agent_evaluation/)  

## TL;DR
IBM Research and MIT present Exgentic and the Unified Protocol, delivering the first full-factorial evaluation across 5 agent architectures × 5 LLMs × 6 benchmarks, showing that general agents match customized specialists on 4/6 domains while uncovering stark architecture and benchmark generality sinks in open-weight models.

## Background & Motivation
Recent years have witnessed substantial progress in AI agents across software engineering, web browsing, and multi-application workflows. However, most contemporary gains rely heavily on domain specialization, bespoke prompt engineering, and manual integration glue tailored to narrow application benchmarks. In contrast, scalable real-world deployments urgently demand general-purpose agents capable of executing tasks across heterogeneous, unfamiliar environments without domain-specific customization.

Existing evaluation ecosystems fail to rigorously measure general agent capabilities due to two fundamental technical gaps. The first is a framework gap: evaluation harnesses either restrict interactions to a single communication protocol (such as BrowserGym's web-only or Harbor's CLI-only interfaces) or demand labor-intensive, per-benchmark wiring of tools, sandboxes, and solvers (as seen in Inspect). The second is a benchmark gap: contemporary benchmarks like SWE-Bench and $\tau^2$-Bench encode domain assumptions directly into bespoke prompt scaffolding, implicitly presuming that agents possess prior awareness of environment semantics or that human integrators will manually bridge the protocols. Consequently, the research community has lacked the means to decouple the independent contributions of agent scaffold architectures from their underlying foundation models.

Overcoming these barriers requires an uncoupled mediation layer that preserves native agent and benchmark semantics without forcing unnatural transport conversions. The core idea is to **formulate a minimal orthogonal Unified Protocol defining tasks, contexts, and actions, and implement the Exgentic evaluation harness to enable seamless, zero-customization full-factorial evaluation between unmodified black-box agents and heterogeneous benchmarks.**

## Method

### Overall Architecture
Exgentic functions as an architectural "narrow waist" bridging diverse benchmarks and agent protocols. On the benchmark side, environments executing Python APIs, bash terminals, or conversational dialogues are translated into canonical instances of Task, Context, and Actions. On the agent side, diverse execution styles—including direct tool-calling APIs, Python code generation, and Model Context Protocol (MCP) tool servers—interface through lightweight external adaptors. The Exgentic Orchestrator manages independent processes within sandboxed execution environments, mediating observation-action loops without modifying internal agent logic or benchmark definitions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Heterogeneous Benchmarks<br/>SWE-Bench / τ²-Bench / AppWorld"] --> B["Unified Protocol Mapping<br/>Canonical Task / Context / Actions"]
    B --> C["Exgentic Orchestrator & Sandbox<br/>Bidirectional Observation & Action Loop"]
    C --> D["External Agent Adaptors<br/>Tool-Calling / MCP / Python / CLI"]
    D --> E["Black-Box Native Agents<br/>OpenAI Solo / Claude Code / Smolagent / ReAct"]
    E -->|Action Invocations & Output| C
    C --> F["Factorial Evaluation Artifacts<br/>Leaderboards / Cost Frontier / Error Attribution"]
```

### Key Designs

**1. Minimal Orthogonal Unified Protocol: Task, Context, and Actions**

To remove bespoke assumptions from benchmark interactions, the Unified Protocol models all agent-environment interactions through a canonical three-field instance: task description $T$, background context $C$, and permissible environment actions $A$. The task field encapsulates high-level instructions and objectives while scrubbing protocol-specific directives; the context field conveys static environment state (e.g., airline customer policies, supervisor credentials, timestamps); and the action set $A$ exposes strongly-typed function signatures. To natively support common interactive paradigms, the protocol explicitly designates at most one message action for conversational environments and one finish action for formal task submission, preserving full semantic parity across interaction modes.

**2. Non-Invasive External Adaptor Architecture**

Rather than modifying closed-source or complex third-party agent codebases, Exgentic decouples integration through modular external adaptors. Benchmark adaptors extract native environment hooks into standard Unified Protocol events—for instance, exposing SWE-Bench via a `bash` command action and a `finish` patch-generation action. Agent adaptors translate Unified Protocol actions into whatever representation the agent natively ingests, whether compiling actions into top-level Python functions for Smolagent's CodeAgent, formatting JSON function calling schemas for ReAct, or hosting local MCP servers for OpenAI Solo and Claude Code. The central orchestrator schedules execution sessions in isolated containers, capping episodes at 100 turns to avoid runaway loops.

**3. Dynamic Tool Shortlisting for High-Dimensional Action Spaces**

In rich API environments like AppWorld (which exposes ~468 distinct tools across nine applications), the tool space exceeds context windows and hard API thresholds of several foundation models. To address this, a modular tool shortlisting mechanism operates before primary reasoning steps. When $|A| > k$ (configured to $k=30$), a lightweight meta-prompt presents the dialogue history and the tool catalog to select the top-$k$ most relevant tool identifiers:
```json
{
  "tools": ["tool_name_1", "tool_name_2", "...", "tool_name_k"]
}
```
Only the schemas for these $k$ selected tools are forwarded to the agent's main inference step. This component bypasses strict model API constraints (such as GPT-5.2's 128-tool limit) while substantially lowering token costs.

**4. Full-Factorial Agent-Model Matrix and Component Disentanglement**

To rigorously separate model capabilities from scaffolding design, the evaluation establishes a complete orthogonal factorial grid across 5 agent architectures (vanilla ReAct, ReAct Short, Smolagent, OpenAI Solo, and Claude Code) and 5 foundation LLMs (Claude Opus 4.5, Gemini 3 Pro, GPT 5.2, and open-weight models DeepSeek-V3.2 and Kimi-K2.5). Each architecture is cataloged across structural capabilities—including execution runtimes, tool schema guards, working memory, and explicit planning—enabling precise ablation and failure mode isolation across standardized benchmarks.

## Key Experimental Results

### Main Results
The full-factorial matrix evaluated 25 agent-model configurations across 6 benchmarks spanning software engineering (SWE-Bench Verified), deep research (BrowseComp+), personal assistance (AppWorld), and customer service across three domains ($\tau^2$-Bench Airline, Retail, and Telecom), sampling 100 tasks per benchmark (50 for $\tau^2$-Airline).

The table below summarizes binary task success rates, benchmark-weighted averages, and average cost per task across representative configurations on the Open General Agent Leaderboard:

| Rank | Agent Architecture | Backbone Model | AppWorld | BrowseComp+ | SWE-Bench | $\tau^2$-Air | $\tau^2$-Ret | $\tau^2$-Tel | Avg | Cost/Task |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | OpenAI Solo | Claude Opus 4.5 | 0.68 | 0.61 | 0.81 | 0.74 | 0.85 | 0.84 | 0.73 | $8.5 |
| 2 | Claude Code | Claude Opus 4.5 | 0.66 | 0.53 | 0.74 | 0.66 | 0.83 | 0.76 | 0.67 | $8.0 |
| 3 | Smolagent | Claude Opus 4.5 | 0.70 | 0.61 | 0.65 | 0.72 | 0.78 | 0.58 | 0.66 | $4.4 |
| 4 | ReAct Short | Gemini 3 | 0.55 | 0.48 | 0.71 | 0.70 | 0.82 | 0.73 | 0.62 | $0.7 |
| 7 | ReAct | Claude Opus 4.5 | 0.61 | 0.49 | 0.61 | 0.66 | 0.78 | 0.76 | 0.61 | $5.8 |
| 10 | Smolagent | Gemini 3 | 0.13 | 0.57 | 0.76 | 0.68 | 0.75 | 0.88 | 0.56 | $1.8 |
| 11 | ReAct Short | GPT 5.2 | 0.22 | 0.46 | 0.57 | 0.54 | 0.73 | 0.53 | 0.46 | $0.3 |
| 12 | ReAct | DeepSeek-V3.2 | 0.09 | 0.36 | 0.69 | 0.56 | 0.82 | 0.71 | 0.46 | $0.4 |
| 15 | ReAct | Kimi-K2.5 | 0.09 | 0.34 | 0.57 | 0.62 | 0.65 | 0.83 | 0.43 | $0.5 |
| 21 | OpenAI Solo | GPT 5.2 | 0.00 | 0.48 | 0.55 | 0.50 | 0.53 | 0.53 | 0.39 | $0.2 |
| 23 | OpenAI Solo | DeepSeek-V3.2 | 0.06 | 0.30 | 0.74 | 0.20 | 0.19 | 0.18 | 0.32 | $0.1 |
| 25 | OpenAI Solo | Kimi-K2.5 | 0.08 | 0.35 | 0.57 | 0.00 | 0.01 | 0.00 | 0.25 | $0.2 |

### General Agents vs. Domain Specialists
The table below compares the best general-agent configuration on each benchmark against published domain-specific state-of-the-art specialist agents:

| Benchmark | Best General Agent Config | General Agent Score | Specialist Agent Score | Comparison Outcome |
|:---|:---|:---:|:---:|:---|
| SWE-Bench Verified | OpenAI Solo + Claude Opus 4.5 | 0.81 | 0.79 | Indistinguishable (+2pp) |
| BrowseComp+ | Smolagent + Claude Opus 4.5 | 0.61 | 0.80 | Specialist Leads (-19pp) |
| $\tau^2$-Bench Airline | OpenAI Solo + Claude Opus 4.5 | 0.74 | 0.73 | Indistinguishable (+1pp) |
| $\tau^2$-Bench Retail | OpenAI Solo + Claude Opus 4.5 | 0.85 | 0.86 | Indistinguishable (-1pp) |
| $\tau^2$-Bench Telecom | Smolagent + Gemini 3 | 0.88 | 0.98 | Specialist Leads (-10pp) |
| AppWorld | Smolagent + Claude Opus 4.5 | 0.70 | 0.73 | Indistinguishable (-3pp) |

### Key Findings
1. **Variance Decomposition and Architectural Sensitivity**: In closed-source configurations, backbone model selection accounts for 27.8% of success rate variance ($\eta^2$, $p < 10^{-10}$), dwarfing the 0.5% main effect of agent architecture (with a 5.4% interaction effect). Yet within a fixed model, architecture selection causes swings of up to 12pp for frontier models and 14–18pp for open-weight models.
2. **Generality Sinks in Open-Weight Models**:
    - **Architecture Sinks**: On $\tau^2$-Bench, Kimi-K2.5 and DeepSeek-V3.2 collapse to 0.00 when paired with autonomous architectures (Claude Code, OpenAI Solo) because they violate system instructions by outputting conversational text rather than mandatory tool calls on turn 1 (94% zero-step terminations for Kimi-K2.5). Pairing the same models with structured ReAct or Smolagent restores performance up to 0.83.
    - **Benchmark Sinks**: In tool-dense AppWorld (~468 actions), all open-weight configurations suffer severe degradation (peaking at 0.13), demonstrating a capability ceiling under expansive uncurated tool sets.
3. **Behavioral Failure Signatures**: Trajectory analysis using ErrorMap on 2,868 failed sessions reveals that failure mechanisms discriminate architectures despite similar overall scores ($\chi^2(196)=328.5, p < 10^{-10}$): Claude Code and OpenAI Solo disproportionately exhibit premature termination, ReAct architectures suffer from omitted evidence gathering, and Smolagent is bottlenecked by search recovery and adaptation failures.

## Highlights & Insights
- **Narrow-Waist Protocol Unification**: The Unified Protocol successfully decouples benchmark-specific assumptions from agent execution models, establishing that general agents can be evaluated across diverse domains without manual rewrites.
- **Competitiveness of Unmodified Generalists**: On 4 out of 6 major benchmarks, unmodified general-purpose agents statistically match or surpass heavily engineered domain specialists, validating generalist agent architectures as a practical research path.
- **Identification of Hidden Protocol and Model Sinks**: The study isolates crucial behavioral failure modes—such as API limits (GPT 5.2 on AppWorld) and first-turn protocol non-compliance in open-weight models—offering precise directions for improving scaffolding robustness.

## Limitations & Future Work
- **Sample Size and Confidence Intervals**: Constrained by evaluation expenditures (~$20,000), benchmarks were evaluated on 100 sampled tasks, yielding Wilson confidence interval half-widths of $\pm 7 \sim 13\text{pp}$ per individual cell.
- **Discrete Symbol Focus**: The protocol currently emphasizes discrete text and tool-calling actions, leaving continuous control spaces, multimodal interfaces, and vision-based GUI interactions for future protocol extensions.
- **Future Directions**: Developing lightweight protocol self-healing layers for open-weight models and expanding the leaderboard to encompass multimodal and computer-use environments.

## Related Work & Insights
- **vs. HAL & Inspect**: While HAL and Inspect provide sandboxing infrastructure, they still require users to manually write per-benchmark solvers and configure tool pipelines. Exgentic layers an invariant protocol mediation architecture on top of these backends to achieve zero-code plug-and-play evaluation.
- **vs. BrowserGym & Harbor**: BrowserGym enforces a web DOM interface and Harbor enforces a terminal CLI. Exgentic avoids restricting communication channels, natively supporting tools, code, MCP, and CLI interfaces simultaneously.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first non-invasive, protocol-agnostic unified benchmark-agent mediation layer.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Conducts an exhaustive 5 × 5 × 6 full-factorial evaluation with thorough cost, variance, and failure-mode analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous statistical methodology, crystal-clear conceptual framing, and insightful architectural breakdowns.
- Value: ⭐⭐⭐⭐⭐ Delivers vital open evaluation infrastructure and establishes a foundational leaderboard for general agent research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents.md)
- [\[NeurIPS 2026\] CTM-AI: A Blueprint for General AI Inspired by a Model of Consciousness](https://en.papernotes.org/NeurIPS2026/llm_agent/ctm_ai_a_blueprint_for_general_ai_inspired_by_a_model_of_consciousness/)
- [\[NeurIPS 2026\] Deep Reasoning in General Purpose Agents via Structured Meta-Cognition](https://en.papernotes.org/NeurIPS2026/llm_agent/deep_reasoning_in_general_purpose_agents_via_structured_meta_cognition/)
- [\[NeurIPS 2026\] From Intent to Evidence: A Categorical Approach for Structural Evaluation of Deep Research Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/from_intent_to_evidence_a_categorical_approach_for_structural_evaluation_of_deep/)
- [\[NeurIPS 2026\] PACE: A Proxy for Agentic Capability Evaluation](pace_a_proxy_for_agentic_capability_evaluation.md)

</div>

<!-- RELATED:END -->
