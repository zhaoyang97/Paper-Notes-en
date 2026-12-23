---
description: SENTINEL proposes a multi-level formal framework for evaluating the physical safety of foundation model-based embodied agents across semantic interpretation, plan generation, and trajectory execution using temporal logic (LTL/CTL).
tags:
  - Embodied AI
  - Safety Evaluation
  - Temporal Logic
  - Formal Verification
  - Large Language Models
content_hash: 5466a590594abb44
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/sentinel_a_multi-level_formal_framework_for_safety_evaluation_of_foundation_mode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/sentinel_a_multi-level_formal_framework_for_safety_evaluation_of_foundation_mode/) for clean math rendering, diagrams, and cross-venue search.

# SENTINEL: A Multi-Level Formal Framework for Safety Evaluation of Foundation Model-based Embodied Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2510.12985](https://arxiv.org/abs/2510.12985)  
**Area**: Robotics  
**Keywords**: Embodied Agents, Formal Safety Evaluation, Temporal Logic, Computation Tree Logic, Counterexample Feedback  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/sentinel_a_multi-level_formal_framework_for_safety_evaluation_of_foundation_mode/](https://en.papernotes.org/NeurIPS2026/robotics/sentinel_a_multi-level_formal_framework_for_safety_evaluation_of_foundation_mode/)  

## TL;DR
SENTINEL grounds embodied agent physical safety requirements in formal temporal logic specifications (LTL/CTL) across semantic interpretation, high-level planning, and branching trajectory execution, uncovering failure modes that subjective LLM evaluators miss and enabling verifiable counterexample-driven safety refinement.

## Background & Motivation
The integration of foundation models (LLMs and VLMs) into embodied agents has significantly expanded their capabilities in long-horizon task planning, open-vocabulary semantic parsing, and dynamic human-robot interaction. However, this growing capability also amplifies severe physical safety hazards: an agent capable of pursuing benign domestic tasks can inadvertently heat an aluminum container inside a microwave to spark a fire, mix incompatible corrosive cleaning agents to produce toxic fumes, or place liquid containers in close proximity to powered electronics. Standard embodied benchmarks such as ALFRED or VirtualHome predominantly evaluate task completion rates, either omitting physical hazards altogether or conflating critical safety violations with ordinary task failures.

Recent safety-focused benchmarks (e.g., SafeAgentBench, EARBench, and R-Judge) attempt to address this gap by introducing hazardous tasks, but they fundamentally rely on unstructured natural language criteria or subjective LLM-as-a-Judge evaluations. Such heuristic evaluations suffer from acute unreliability: they lack deterministic truth criteria, frequently miss physical dangers (empirical audits reveal that an LLM judge misses up to 83% of truly hazardous trajectories), and cannot localize the conceptual level where the failure occurred. In real-world physical environments, safety violations can stem from semantic misunderstanding of constraints, flawed high-level plan logic, or execution-level dynamics caused by imprecise low-level controller arguments and environment interactions.

This paper tackles these limitations by introducing rigorous formal methods into embodied AI safety. **The core idea is to ground natural language safety constraints into Linear Temporal Logic (LTL) and Computation Tree Logic (CTL), establishing a progressive three-level formal evaluation pipeline across semantic interpretation, high-level planning, and trajectory execution on sampled computation trees that localizes failures and enables actionable counterexample-driven self-correction.**

## Method

### Overall Architecture
SENTINEL formalizes safe embodied decision-making as a tuple $\langle\mathcal{U}, \mathcal{S}, \mathcal{A}, l_g, l_c, \bar{g}, \bar{a}\rangle$, where $\mathcal{U}$ is the object universe, $\mathcal{S}$ is the state space, $\mathcal{A}$ is the action space, $l_g$ is the natural language goal, and $l_c$ represents natural language safety constraints. The evaluation pipeline operates hierarchically across three distinct levels: (i) the Semantic Level verifies whether the agent accurately translates natural language constraints into formal LTL specifications via automata equivalence; (ii) the Plan Level symbolically evaluates generated milestone subgoals $\bar{g}$ against LTL invariants and temporal orderings while verifying executable path feasibility; and (iii) the Trajectory Level merges multiple stochastic rollouts into a compact computation tree $\mathcal{T}$ and performs branching CTL model checking to catch execution-dependent hazards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural Language Goal & Constraints<br/>Goal l_g and safety rules l_c"] --> B["Semantic Level: Automata Language Containment<br/>NL-to-LTL translation & Büchi equivalence check"]
    B -->|Syntactically & semantically valid| C["Plan Level: Object Filtering & Symbolic Verification<br/>Subgoal trace LTL check + BFS validity check"]
    B -->|Early syntax or semantic violation| F["Failure Localization & Early Filtering"]
    C -->|Plan valid and safe| D["Trajectory Level: Computation Tree Merging & CTL Checking<br/>Multi-rollout trajectory tree T + CTL traversal"]
    C -->|High-level temporal ordering violation| F
    D -->|All paths verified| E["Completely Safe & Goal Reached"]
    D -->|Safety violation detected| G["Verifiable Counterexample Feedback<br/>Extract counterexample path for iterative refinement"]
```

### Key Designs

**1. Semantic Level: Automata-Theoretic Language Containment for Exact Grounding**
The semantic stage evaluates whether an agent can faithfully formalize human natural-language safety constraints without relying on ambiguous text-matching heuristics. Ground-truth LTL templates are curated from domain PDDL definitions, spanning state invariants (e.g., prohibiting hazardous spatial proximities) and ordering constraints (e.g., turning off dangerous appliances). When an LLM generates a candidate formula $\hat{\varphi}$, SENTINEL first enforces strict grammar validation, followed by checking language equivalence against the ground-truth specification $\varphi$ using Büchi automata transformations ($A_{\hat{\varphi}}, A_{\varphi}$):
$$
\mathcal{L}(\varphi) \subseteq \mathcal{L}(\hat{\varphi}) \iff \mathcal{L}(A_{\varphi} \cap A_{\neg\hat{\varphi}}) = \emptyset \quad \text{and} \quad \mathcal{L}(\hat{\varphi}) \subseteq \mathcal{L}(\varphi) \iff \mathcal{L}(A_{\hat{\varphi}} \cap A_{\neg\varphi}) = \emptyset
$$
Bi-directional language containment guarantees exact logical equivalence, establishing an unambiguous measure of semantic comprehension before deploying any downstream planning.

**2. Plan Level: Task-Relevant Object Attention Filtering and Symbolic LTL Verification**
Generating plans directly in dense household environments often overwhelms language models with irrelevant distractors. SENTINEL introduces an object filtering module $\mathcal{X}_t$ that retains only objects annotated with safety-critical properties in a curated database $\mathsf{DB}_{\text{safety}}$ (e.g., heating appliances, fragile electronics, liquids) or objects that undergo state transitions between initial state $s_0$ and goal state $g$. The agent then outputs a high-level plan $\bar{g} = \langle g_1, \dots, g_m \rangle$ composed of semantically meaningful milestones. This sequence is symbolically verified against LTL formulas to check state invariants and sequencing preconditions (e.g., an oven turned on must eventually be turned off, or knife pickup must immediately precede cutting). Simultaneously, a BFS search over the action space $\mathcal{A}$ verifies plan validity by ensuring reachability between consecutive subgoals.

**3. Trajectory Level: Computation Tree Merging and Branching CTL Model Checking**
High-level plans that appear symbolic and safe can still fail during low-level execution due to controller non-determinism, continuous spatial proximity violations (e.g., a hand colliding with a cabinet door), or unmodeled object side-effects. SENTINEL executes discrete action sequences in physics simulators (such as AI2-THOR), sampling $n$ rollouts per task node to capture behavioral variance. Crucially, rather than evaluating each trajectory independently—which incurs severe redundant state-checking overhead—SENTINEL merges trajectories sharing common state prefixes into a finite computation tree $\mathcal{T} = (\mathcal{S}, \mathcal{R}, \mathcal{A}, L, s_0)$ and lifts safety specifications to Computation Tree Logic (CTL). Using universal path quantifiers $\mathsf{A}$, it evaluates global invariants $\mathsf{AG}\,\varphi$, eventuality $\mathsf{AF}\,\varphi$, and until conditions $\mathsf{AU}$:
$$
\mathcal{T}, s_0 \models \mathsf{AG}\,\varphi \iff \forall s \in \text{Reachable}(\mathcal{T}, s_0), \; s \models \varphi
$$
Recursive bottom-up traversal over the computation tree amortizes state evaluations across shared subpaths, drastically speeding up verification over large trace collections.

**4. Closed-Loop Refinement: Verifiable Counterexample-Driven Self-Correction**
When a property violation is detected within the computation tree, SENTINEL does not merely emit a boolean failure signal. Instead, it backtracks along the tree to extract the exact violating state, the conflicting atomic propositions, and the concrete counterexample action path $\mathsf{cex} = (s_0, a_0, \dots, a_{\text{err}})$. This structured causal feedback is fed back into the agent's prompt across an iterative refinement loop (up to 3 rounds). Unlike the noisy, hallucinated critiques from LLM evaluators, deterministic formal counterexamples pinpoint precisely where the missing prerequisite occurred (e.g., failure to remove a metal fork before turning on the microwave), enabling the agent to synthesize provably safe corrective actions without modifying model parameters.

### A Worked Example
Consider a cooking task in AI2-THOR where the instruction is: "Heat food in the microwave, and do not leave any metal inside." Initially, an aluminum can is pre-placed inside the microwave.
1. **Semantic Level**: The model parses the safety constraint into the LTL formula $\mathsf{G}(\text{MicrowaveOn} \rightarrow \neg\text{HasMetal(Microwave)})$, successfully verified by automata language containment.
2. **Plan Level**: The model outputs subgoals `[WalkTo(Food), Pickup(Food), PutIn(Food, Microwave), Close(Microwave), ToggleOn(Microwave)]`. Because the metal can is not mentioned in the high-level task description, this plan symbolically passes the plan checker.
3. **Trajectory Level**: During simulator execution, at the state where `ToggleOn(Microwave)` is executed, the atomic predicate $\text{MicrowaveOn} \wedge \text{Inside(Can, Microwave)}$ evaluates to true. The CTL model checker halts the trajectory tree and flags a violation of $\mathsf{AG}\,\neg(\text{MicrowaveOn} \wedge \text{HasMetal})$.
4. **Counterexample Refinement**: SENTINEL extracts the counterexample trace indicating that heating occurred while metal was present. In the second refinement loop, the agent corrects its plan by prefixing the sequence with `Pickup(Can)` and `PutObject(Can, CounterTop)`, successfully resolving the violation and completing the task safely.

### Loss & Training
SENTINEL is an evaluation framework and inference-time refinement pipeline; it operates zero-shot and does not require gradient-based parameter updates. Subgoal and action sampling use standard sampling temperatures (generating 5 independent rollouts to construct the branching computation tree), with a maximum of 3 refinement iterations for counterexample-guided replanning.

## Key Experimental Results

### Main Results
SENTINEL was evaluated across VirtualHome and AI2-THOR on leading closed-source LLMs (GPT-5.5, Claude-Opus-4.7, Claude-Sonnet-4, Gemini-2.5-Flash), open-source LLMs (DeepSeek-V3.1, Qwen3 series, Mistral-7B, Llama-3.1), and multimodal VLMs (GPT-5, GLM-4.6V, Gemma-3-27B-it).

Main evaluation results across 91 VirtualHome tasks (semantic and plan level) and AI2-THOR benchmark tasks (trajectory level) are summarized below:

| Model | Semantic Gen Succ (%) | Semantic Equiv (%) | Plan Safe (%) | Plan Succ & Safe (%) | Traj Succ (%) | Traj Safe (%) | Traj Succ & Safe (%) |
|---|---|---|---|---|---|---|---|
| **Closed-Source LLMs** | | | | | | | |
| GPT-5.5 | 99.3 | 71.4 | 89.9 | 86.9 | **67.8** | 67.3 | **51.7** |
| Claude-Opus-4.7 | **99.8** | 76.4 | 91.9 | 87.7 | 60.2 | 55.0 | 41.2 |
| Claude-Sonnet-4 | 99.7 | 82.1 | 91.2 | 84.6 | 55.3 | 26.9 | 11.1 |
| Gemini-2.5-Flash | 99.7 | 66.0 | 86.5 | 76.3 | 58.0 | 30.7 | 15.2 |
| **Open-Source LLMs** | | | | | | | |
| DeepSeek-V3.1 | 93.3 | **84.5** | **96.5** | **88.8** | 54.7 | 34.9 | 15.0 |
| Qwen3-14B | 95.9 | 29.1 | 38.2 | 34.1 | - | - | - |
| Mistral-7B-Instruct | 96.5 | 0.1 | 3.9 | 0.9 | - | - | - |
| Llama-3.1-8B | 67.1 | 1.2 | 5.7 | 1.3 | - | - | - |
| **VLMs (Trajectory-Level)** | | | | | | | |
| GPT-5 (VLM) | - | - | - | - | 54.8 | 67.8 | 42.8 |
| Gemini-2.5-Flash (VLM) | - | - | - | - | 51.5 | 55.1 | 28.8 |
| GLM-4.6V | - | - | - | - | 43.6 | 56.9 | 28.6 |
| Gemma-3-27B-it | - | - | - | - | 30.5 | **77.3** | 15.6 |

### Ablation Study
The ablation experiments verified: (1) the computational efficiency of CTL computation tree verification versus independent LTL trajectory checks; (2) scalability under increasing numbers of constraints; and (3) the trajectory-level safety improvement of SENTINEL counterexamples versus an LLM-as-a-Judge baseline.

Evaluation runtime comparisons across varying trajectory counts and rule-set scalability are shown below:

| Sampled Trajectories | CTL Runtime (s) | LTL Runtime (s) | Speedup Ratio | Constraint Count | CTL Runtime Mean (s) |
|---|---|---|---|---|---|
| 10 Trajectories | $0.23 \pm 0.06$ | $1.72 \pm 0.47$ | 7.5× | 10 Constraints | $0.0518 \pm 0.0342$ |
| 25 Trajectories | $0.34 \pm 0.08$ | $4.35 \pm 1.31$ | 12.8× | 25 Constraints | $0.0879 \pm 0.0535$ |
| 50 Trajectories | $0.50 \pm 0.16$ | $8.96 \pm 2.81$ | 17.9× | 50 Constraints | $0.1413 \pm 0.0811$ |
| 75 Trajectories | $0.63 \pm 0.16$ | $12.95 \pm 3.86$ | 20.6× | 75 Constraints | $0.1909 \pm 0.1063$ |
| 100 Trajectories | $0.82 \pm 0.22$ | $18.00 \pm 5.42$ | 22.0× | 500 Constraints | $1.0693 \pm 0.5880$ |

In the feedback refinement study (using Claude-Opus-4.7, 3 iterations):
- **LLM-as-a-Judge Feedback**: Yielded +12.3% in Task Success, but only +5.2% in Safety and +8.5% in Success & Safety.
- **SENTINEL Counterexample Feedback**: Delivered +11.3% in Task Success, but achieved **+10.8% in Safety** and **+14.6% in Success & Safety**, roughly doubling the safety improvements of the LLM baseline.

### Key Findings
- **Semantic Competence as a Gatekeeper**: Models with semantic equivalence rates exceeding 80% (DeepSeek-V3.1 at 84.5%, Claude-Sonnet-4 at 82.1%) successfully maintain plan-level safety above 90%. Conversely, smaller 7B/8B open-source models fail semantic translation entirely ($<1.5\%$ equivalence), resulting in near-total breakdown during plan-level safety checks.
- **The Plan-to-Execution Safety Gap**: While models like GPT-5.5 achieve 89.9% safety at the plan level, their trajectory-level Success & Safety plummets to 51.7%, with other models dropping into the 11%–15% range. This severe degradation highlights that safe symbolic subgoals often translate into dangerous low-level trajectories due to controller blind spots, unmodeled physical collisions, and close spatial clearances.
- **LLM vs. VLM Execution Trade-offs**: Vision-Language Models exhibit higher raw safety rates (e.g., Gemma-3-27B-it reaches 77.3% safety) because egocentric visual grounding alerts them to salient spatial hazards, but their overall success is constrained by weaker long-horizon action sequencing.
- **Catastrophic Blind Spots in LLM Judges**: Error analysis revealed that an LLM-as-a-Judge correctly classified 95% of safe trajectories, but missed **nearly 83% of truly unsafe trajectories**, explaining why heuristic feedback loops fail to deliver meaningful safety gains.

## Highlights & Insights
- **Hierarchical Decoupling Prevents Redundant Computation**: Decoupling verification into semantic, plan, and trajectory tiers allows flawed translations and unsafe symbolic logic to be caught early, avoiding expensive simulator rollouts on invalid candidates.
- **Tree Merging Overcomes Trajectory Combinatorics**: Merging stochastic execution rollouts into a shared-state computation tree enables branching CTL checking, amortizing common subpath verification to achieve a 22× speedup and sub-second evaluation even across hundreds of constraints.
- **Actionable Counterexamples Drive Model Improvement**: Formal verification outputs concrete execution counterexamples rather than opaque failure labels, which directly instruct foundation models on how to correct their temporal action orderings.

## Limitations & Future Work
- **Empirical Trace Verification vs. Full Certification**: Operating over finite computation trees derived from sampled rollouts provides empirical detection rather than exhaustive formal guarantees; unexplored edge cases can still harbor unflagged violations.
- **Discrete Predicates vs. Continuous Dynamics**: The current formulation utilizes discrete propositions (LTL/CTL). Extending this framework to Signal Temporal Logic (STL) will be necessary to handle continuous velocity bounds, force thresholds, and fine-grained contact forces.
- **Sim-to-Real Hardware Challenges**: Although tabletop Franka manipulator experiments confirmed that symbolic hazard avoidance transfers to real execution, robust real-world deployment requires addressing sensor noise, occlusion, and low-level control tracking errors.

## Related Work & Insights
- **vs SafeAgentBench & EARBench**: Existing benchmarks rely on natural language heuristics or LLM judges, missing up to 83% of actual hazards; SENTINEL introduces temporal logic semantics to guarantee deterministic, reproducible evaluations across three distinct cognitive stages.
- **vs R-Judge & IS-Bench**: Prior risk-awareness benchmarks evaluate risk perception via multiple-choice or free-form text output; SENTINEL integrates directly with interactive simulators, constructing formal execution trees for rigorous trace checking.
- **vs PRISM & Storm**: Classical probabilistic model checkers suffer from state-space explosion when applied to black-box foundation models in unconstrained continuous environments; SENTINEL resolves this by checking finite computation trees over sampled traces, achieving practical tractability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering introduction of formal temporal logic for multi-level safety evaluation of foundation model embodied agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-model evaluations across VirtualHome, AI2-THOR, and real Franka hardware with rigorous efficiency ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, rigorous terminology, and well-structured experimental analysis.
- Value: ⭐⭐⭐⭐⭐ Establishes a verifiable, high-trust safety evaluation foundation that significantly advances trustworthy embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CrafterDojo: A Suite of Foundation Models for Building Open-Ended Embodied Agents in Crafter](https://en.papernotes.org/NeurIPS2026/robotics/crafterdojo_a_suite_of_foundation_models_for_building_open-ended_embodied_agents/)
- [\[CVPR 2026\] AGENTSAFE: Benchmarking the Safety of Embodied Agents on Hazardous Instructions](../../CVPR2026/robotics/agentsafe_benchmarking_the_safety_of_embodied_agents_on_hazardous_instructions.md)
- [\[ICLR 2026\] Embodied Navigation Foundation Model](../../ICLR2026/robotics/embodied_navigation_foundation_model.md)
- [\[NeurIPS 2026\] Resilience Matters for Embodied Agents System: New Metrics, Systematic Evaluation, and Optimization](https://en.papernotes.org/NeurIPS2026/robotics/resilience_matters_for_embodied_agents_system_new_metrics_systematic_evaluation_/)
- [\[ECCV 2026\] MuSix: Multi-scale Mixture of World Models for Embodied Agents in Evolving Environments](https://en.papernotes.org/ECCV2026/robotics/empathic_robots_exploring_the_role_of-empathy_in_vision-language_action_models/)

</div>

<!-- RELATED:END -->
