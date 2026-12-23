---
date: 2026-10-29
content_hash: a17b0e5c515d1ddd
description: '[NeurIPS 2026][LLM Agent][Symbolic World Models] Agent2World proposes
  an automated tool-augmented multi-agent framework that synthesizes symbolic world
  models through deep web research, sandboxed code implementation, and adaptive testing
  (unit tests and ReAct simulation), while transforming verified multi-turn interaction
  traces via rejection sampling into an effective SFT data engine.'
tags:
- NeurIPS 2026
- LLM Agent
- Symbolic World Models
- Multi-Agent Collaboration
- Interactive Code Generation
- Adaptive Unit Testing
- Rejection Sampling Fine-Tuning
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_/) for clean math rendering, diagrams, and cross-venue search.

# Agent2World: Learning to Generate Symbolic World Models via Adaptive Multi-Agent Feedback

**Conference**: NeurIPS 2026  
**arXiv**: [2512.22336](https://arxiv.org/abs/2512.22336)  
**OpenReview**: [https://openreview.net/forum?id=5YAV5SEvXG](https://openreview.net/forum?id=5YAV5SEvXG)  
**Code**: [https://agent2world.github.io](https://agent2world.github.io)  
**Area**: LLM Agent  
**Keywords**: Symbolic World Models, Multi-Agent Collaboration, Interactive Code Generation, Adaptive Unit Testing, Rejection Sampling Fine-Tuning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_/](https://en.papernotes.org/NeurIPS2026/llm_agent/agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_/)  

## TL;DR
Agent2World proposes an automated tool-augmented multi-agent framework that synthesizes symbolic world models through deep web research, sandboxed code implementation, and adaptive testing (unit tests and ReAct simulation), while transforming verified multi-turn interaction traces via rejection sampling into an effective SFT data engine.

## Background & Motivation
Symbolic world models, such as Planning Domain Definition Language (PDDL) domain files or executable Python simulators, formally define environment state predicates, action spaces, and transition dynamics. They serve as foundational components for model-based planning, reinforcement learning, and embodied reasoning. Historically, formulating these environments required substantial manual effort from domain experts. Although recent advances in large language models (LLMs) offer promising potential to synthesize symbolic environments from informal natural language specifications, achieving high fidelity and executable correctness remains notoriously difficult: correctness is fundamentally behavioral and execution-dependent, while large-scale verifiable supervision is scarce.

Existing research predominantly follows two standard paradigms: single-shot direct generation without feedback, or scripted workflows coupling generation with predetermined static validation tools such as parsers, planners, or pre-recorded evaluation trajectories. These static validation approaches primarily target surface-level syntactic validity and interface signatures, but fundamentally fail to catch behavioral inconsistencies that only emerge under interactive runtime execution—such as unreachable goals, contradictory state transitions, or missing preconditions. Furthermore, prior work largely focuses on training-free prompting for a single world model representation, without fundamentally improving the intrinsic world modeling policy of the underlying language models.

This paper tackles the challenge by framing symbolic world model synthesis as a sequential decision-making and iterative debugging process within a specialized agent environment. **Core idea: coordinate a tool-augmented multi-agent pipeline of Deep Researcher, Model Developer, and Testing Team to dynamically uncover behavior-level runtime failures through adaptive unit tests and ReAct simulation, while leveraging verifier-guided rejection sampling on multi-turn repair traces to train model developer policies via supervised fine-tuning.**

## Method

### Overall Architecture
The Agent2World framework decomposes world model synthesis into three specialized sequential phases: Knowledge Synthesis, World Model Generation, and Evaluation-Driven Refinement. Given an underspecified natural language description, the Deep Researcher retrieves missing commonsense and structural rules via web search to formulate a complete specification. Next, the Model Developer generates candidate implementations within an execution sandbox. Finally, a two-agent Testing Team (Unit Tester and Simulation Tester) generates adaptive programmatic tests and interactive trajectories to diagnose behavioral errors, providing structured diagnostic reports that guide the developer through iterative debugging rounds until verification succeeds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Natural Language Task Description"] --> DR["1. Deep Research & Knowledge Synthesis<br/>Web search for missing commonsense & structured spec"]
    DR --> MD["2. Sandboxed Model Development<br/>Executable code generation & local syntax debugging"]
    MD --> TT["3. Adaptive Multi-Agent Testing<br/>Programmatic unit testing & ReAct simulation exploration"]
    TT -->|Failed Tests / Structured Diagnostic Report| MD
    TT -->|All Tests Passed| RS["4. Verifier-Guided Rejection Sampling<br/>Collect multi-turn repair traces for SFT"]
    RS --> Out["Final Verified World Model / Fine-Tuned SFT Policy"]
```

### Key Designs

**1. Deep Research & Knowledge Synthesis: Resolving Specification Gaps via External Retrieval**
Natural language specifications often omit critical commonsense details, physical constraints, or domain boundary conditions. The Deep Researcher agent is equipped with web search and retrieval tools (`browser_search` and `browser_open` via Serper API). It inspects the task description for ambiguities, issues targeted queries to retrieve missing domain dynamics, filters ungrounded content, and compiles a comprehensive, structured intermediate representation. This ensures the downstream developer does not hallucinate arbitrary rules or misinterpret implicit physical constraints.

**2. Sandboxed Model Development: Iterative Implementation and Local Syntax Debugging**
The Model Developer agent receives the enriched specification and generates concrete code in the target representation (e.g., PDDL domains or Python environment classes). To insulate downstream evaluation from superficial runtime crashes, the developer operates inside an isolated sandbox equipped with `file_tool` and `run_code`. The agent iteratively executes initial drafts to verify syntax, validate argument types, and fix trivial compiler errors (such as mismatched parentheses or missing imports), establishing a runnable baseline before proceeding to behavioral testing.

**3. Adaptive Multi-Agent Testing: Programmatic Unit Tests and Interactive Simulation**
To expose runtime behavioral bugs that bypass static parsers, Agent2World employs a specialized two-agent Testing Team:
- **Unit Tester**: Programmatically synthesizes Pytest-style test cases covering state predicates, preconditions, effect updates, and system invariants derived from the specification.
- **Simulation Tester**: Acts as an embodied downstream agent using a ReAct (Reasoning + Acting) loop to dynamically explore the environment, generate multi-step trajectories, and probe for logical bottlenecks such as unreachable terminal states, dead ends, or invalid action handling.

The testing team aggregates test results and trajectory logs into a unified, actionable diagnostic report. If failures occur, the report is piped back to the Model Developer to drive precision repairs, repeating until all checks pass or the iteration limit is reached.

**4. Verifier-Guided Rejection Sampling: Transforming Interaction Traces into SFT Supervision**
To elevate open-source models beyond zero-shot capabilities, the interaction between the Model Developer and the Testing Team is formulated as an induced Markov Decision Process (MDP) $\mathcal{M}_{\text{MD}}=(\mathcal{S},\mathcal{A},\mathcal{P},\mathcal{R},\gamma)$. The state $s_t$ concatenates the specification with current test diagnostics, action $a_t$ represents the developer's code edits, transition $\mathcal{P}$ executes the sandbox re-test, and reward $\mathcal{R}(s_t, a_t)$ aggregates pass rates and simulation returns.
The system applies verifier-guided rejection sampling on synthesized trajectories $\tau=\{(s_t,a_t,o_{t+1})\}_{t=0}^{T-1}$: a trajectory is accepted ($V(\tau)=1$) only if the final world model passes all sandboxed executions, generated unit tests, and simulation invariants without error. This process yields 1,526 high-quality, verified multi-turn repair traces across diverse domains (PDDL, MuJoCo, text games, and MCP environments). Supervised fine-tuning on these traces instills iterative self-repair and code-refinement capabilities into the base model (Llama-3.1-8B-Instruct).

## Key Experimental Results

### Main Results
Agent2World was benchmarked across three diverse platforms: **Text2World** (103 PDDL planning domains), **CWMB** (18 MuJoCo-style discrete/continuous physics environments), and **ByteSized32** (32 reasoning-intensive text games). The framework was evaluated using GPT-4.1-mini and Llama-3.1-8B-Instruct (both zero-shot and SFT-tuned).

| Benchmark & Model | Primary Metric | Agent2World (Multi) | Best Baseline / Reference | Gain |
|---|---|---|---|---|
| Text2World (GPT-4.1-mini) | Executability (%) | 93.1 | Text2World (EC=3): 78.2 | +14.9 |
| Text2World (GPT-4.1-mini) | Macro F1 (F1avg, %) | 75.4 | Text2World (EC=3): 60.1 | +15.3 |
| Text2World (Llama-3.1-8B-SFT) | Executability (%) | 44.6 | Llama-8B (Multi 0-shot): 27.7 | +16.9 |
| CWMB (GPT-4.1-mini) | Overall Normalized Return $\mathcal{R}$ | 0.4811 | GIF-MCTS: 0.3488 | +0.1323 |
| CWMB (GPT-4.1-mini) | Discrete Accuracy Acc | 0.9174 | GIF-MCTS: 0.9136 | +0.0038 |
| CWMB (Llama-3.1-8B-SFT) | Overall Normalized Return $\mathcal{R}$ | 0.3197 | Llama-8B (Multi 0-shot): 0.2296 | +0.0901 |
| ByteSized32 (GPT-4.1-mini) | Physical Reality Alignment Score | 0.4768 | Self-Consistency: 0.3562 | +0.1206 |
| ByteSized32 (GPT-4.1-mini) | Runnable Game Rate | 0.8958 | 1-shot Baseline: 0.7500 | +0.1458 |
| ByteSized32 (Llama-3.1-8B-SFT) | Critical Action Compliance | 0.9688 | Llama-8B (Multi 0-shot): 0.6744 | +0.2944 |

### Ablation Study
A component ablation on CWMB using GPT-4.1-mini dissects the individual contribution of each agent role:

| Configuration | Discrete Acc | Discrete Return $\mathcal{R}$ | Continuous Acc | Continuous Return $\mathcal{R}$ | Overall Acc | Overall Return $\mathcal{R}$ | Note |
|---|---|---|---|---|---|---|---|
| Agent2World (Full Pipeline) | 0.9174 | 0.8333 | 0.3575 | 0.3050 | 0.5441 | 0.4811 | Complete multi-agent framework |
| w/o Deep Researcher | 0.8794 | 0.4407 | 0.3404 | 0.2201 | 0.5201 | 0.2936 | Missing knowledge synthesis; discrete $\mathcal{R}$ drops by 0.3926 |
| w/o Simulation Tester | 0.8920 | 0.5718 | 0.3288 | 0.1577 | 0.5275 | 0.3039 | Lacks dynamic exploration; overall $\mathcal{R}$ drops by 0.1772 |
| w/o Unit Tester | 0.6166 | 0.3863 | 0.3025 | 0.1704 | 0.4072 | 0.2423 | Removes assertion tests; causes the steepest drop in validity |

### Key Findings
- **Unit testing establishes baseline validity**: Removing the Unit Tester causes the steepest collapse in performance (discrete accuracy drops by 0.3008 and overall return drops by 0.2388), demonstrating that assertion-based invariant checks are essential to preserve core state transitions.
- **Simulation testing unlocks downstream utility**: Omitting the Simulation Tester only slightly degrades single-step prediction accuracy (-0.0166 overall), but sharply curtails planning return $\mathcal{R}$ (-0.1772 overall), confirming that next-state predictive accuracy alone is insufficient for successful downstream planning without trajectory-level reachability validation.
- **Progression from superficial to substance-oriented errors**: Manual error analysis on CWMB reveals that Turn 0 is dominated by signature mismatches (27.78%) and schema mismatches (22.22%). Over successive feedback iterations, surface-level syntax errors are eliminated, shifting the remaining error landscape toward nuanced dynamics mismatches (reduced to 11.11% in Turn 3).
- **SFT enables effective self-debugging policy transfer**: Fine-tuning Llama-3.1-8B on rejection-sampled multi-turn traces delivers an average relative improvement of 30.95% across all benchmarks, lifting Text2World executability from 27.7% to 44.6% and confirming that smaller open-source models can internalize the multi-turn debugging loop.

## Highlights & Insights
- **Dynamic behavior-grounded testing supersedes static validation**: Unlike conventional pipelines that rely on fixed test suites or static PDDL linters, the Testing Team dynamically synthesizes adversarial unit tests and simulation rollouts conditioned on observed execution behavior.
- **Inference-time feedback as a scalable data engine**: The framework unifies inference-time problem-solving and training data generation, using verifier-guided rejection sampling to curate verifiable multi-turn trajectories without human labeling.
- **Cross-formalism versatility**: The system seamlessly generalizes across declarative logic specifications (PDDL), continuous/discrete physics engines (MuJoCo/Python), and interactive text adventures, providing a universal paradigm for world model synthesis.

## Limitations & Future Work
- **Continuous dynamics precision remains a bottleneck**: Performance on CWMB continuous action spaces remains noticeably lower than on discrete spaces across all models, revealing LLM limitations in synthesizing accurate differential equations and numerical integration logic from scratch.
- **Computational overhead during inference**: Multi-agent coordination, web searches, and iterative test-and-repair cycles consume significant token budgets and latency, making it ideal for offline environment generation rather than low-latency interactive serving.
- **Future Directions**: Integrating physical simulation feedback (e.g., differentiable physics gradients) and applying reinforcement learning with verifiable rewards (RLVR) directly to policy models.

## Related Work & Insights
- **vs Text2World (Hu et al., 2025a)**: Text2World relies on static PDDL validator error-correction budgets, which frequently achieve syntactic compliance while missing necessary predicates; Agent2World injects commonsense knowledge and dynamic behavioral verification, boosting macro F1 by 15.3 points.
- **vs GIF-MCTS (Dainese et al., 2024)**: GIF-MCTS requires pre-collected human/expert offline trajectories and computationally intensive tree search; Agent2World operates fully autonomously without manual demonstrations, generating adaptive test trajectories on the fly and outperforming GIF-MCTS by +0.132 in CWMB normalized return.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking formulation of multi-agent adaptive testing for symbolic world models coupled with trajectory-level SFT.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three distinct benchmark formalisms, two foundation models, detailed ablations, and error evolution statistics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, well-structured pipeline narrative, and thorough empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Highly impactful data engine and synthesis methodology for model-based planning, RL environment creation, and autonomous agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] SymbOmni: Evolving Agentic Omni Models via Symbolic Concept Learning](https://en.papernotes.org/ECCV2026/llm_agent/symbomni_evolving_agentic_omni_models_via_symbolic_concept_learning/)
- [\[NeurIPS 2026\] Towards High Semantic Fidelity: Hyperdimensional Symbolic Messages in Multi-Agent Communication](https://en.papernotes.org/NeurIPS2026/llm_agent/towards_high_semantic_fidelity_hyperdimensional_symbolic_messages_in_multi_agent/)
- [\[NeurIPS 2026\] FutureSim: Replaying World Events to Evaluate Adaptive Agents](futuresim_replaying_world_events_to_evaluate_adaptive_agents.md)
- [\[NeurIPS 2026\] AEM: Adaptive Entropy Modulation for Multi-Turn Agentic Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/llm_agent/aem_adaptive_entropy_modulation_for_multi_turn_agentic_reinforcement_learning/)
- [\[NeurIPS 2026\] ECHO: Terminal Agents Learn World Models for Free](echo_terminal_agents_learn_world_models_for_free.md)

</div>

<!-- RELATED:END -->
