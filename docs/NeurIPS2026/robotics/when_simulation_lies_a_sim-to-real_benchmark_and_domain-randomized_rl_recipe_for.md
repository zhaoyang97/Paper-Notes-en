---
title: >-
  [Paper Note] When Simulation Lies: A Sim-to-Real Benchmark and Domain-Randomized RL Recipe for Tool-Use Agents
description: >-
  [NeurIPS 2026][Robotics][Domain Randomization] Formalizing tool-use brittleness as a POMDP sim-to-real gap, introducing RobustBench-TC with 22 production-grounded perturbation types, and proposing ToolRL-DR which closes 27% of the unseen runtime transition error gap via domain-randomized RL on static inputs.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Domain Randomization"
  - "Reinforcement Learning"
  - "Tool Use"
  - "POMDP"
date: 2026-10-30
content_hash: 7e73891ba3d973ff
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/when_simulation_lies_a_sim-to-real_benchmark_and_domain-randomized_rl_recipe_for/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/when_simulation_lies_a_sim-to-real_benchmark_and_domain-randomized_rl_recipe_for/) for clean math rendering, diagrams, and cross-venue search.

# When Simulation Lies: A Sim-to-Real Benchmark and Domain-Randomized RL Recipe for Tool-Use Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11928](https://arxiv.org/abs/2605.11928)  
**OpenReview**: [https://openreview.net/forum?id=gsyvQACB3x](https://openreview.net/forum?id=gsyvQACB3x)  
**Code**: [https://github.com/WillChow66/robustbench-tc-release.git](https://github.com/WillChow66/robustbench-tc-release.git)  
**Area**: Robotics  
**Keywords**: Sim-to-Real Transfer, Domain Randomization, Tool-Use Agents, Partially Observable Markov Decision Process, Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/when_simulation_lies_a_sim-to-real_benchmark_and_domain-randomized_rl_recipe_for/](https://en.papernotes.org/NeurIPS2026/robotics/when_simulation_lies_a_sim-to-real_benchmark_and_domain-randomized_rl_recipe_for/)  

## TL;DR
Formalizing the deployment brittleness of tool-use language agents as a partially observable Markov decision process (POMDP) sim-to-real gap, this work introduces RobustBench-TC with 22 production-grounded perturbation types, and demonstrates that domain-randomized reinforcement learning (ToolRL-DR) on static perturbations zero-shot transfers to close roughly 27% of unseen runtime transition failures.

## Background & Motivation
Standard benchmarks for evaluating tool-using and function-calling language agents (e.g., BFCL V3, API-Bank, ToolAlpaca) operate under idealized assumptions: user requests are clean and unambiguous, tool registries maintain static and distinct schemas, and external tool execution is fully deterministic. When agents are deployed to real-world production systems, these clean "simulation" assumptions immediately fail. Real-world traffic introduces inevitable operational frictions: subtle user typos can be copied into hallucinated tool names that crash backend dispatchers; agent clients with unconfigured request timeouts hang indefinitely on delayed API responses; duplicate tool names registered across distinct MCP servers or microservices can deadlock SDK executors. Because existing models are trained primarily on curated, clean trajectories, they exhibit severe brittleness when exposed to realistic deployment noise.

In robotics, the canonical response to the training-to-deployment distribution mismatch is domain randomization (DR): training policies across wide distributions of environment variations (e.g., physical parameters, friction coefficients, sensor noise, visual textures) ensures that real-world deployment conditions do not fall outside the policy's training support. Analogously, an agent interacting with external tools represents a partially observable Markov decision process (POMDP). However, previous studies in tool-use robustness have treated failures in isolation (e.g., studying function name perturbations or distractor tools separately) without a unified mathematical taxonomy, without rigorous anchoring to verified production incidents, and without testing whether reinforcement learning on perturbed data can transfer across failure modes.

This paper formalizes tool-use deployment vulnerability as a sim-to-real transfer problem within the tool-use POMDP, systematically decomposing deployment noise into four orthogonal components: observation, action space, reward-relevant metadata, and environment transition dynamics. **Core idea: transfer the domain-randomization reinforcement learning paradigm from robotics to tool-use agents, establishing a 22-type production-grounded POMDP benchmark (RobustBench-TC) and showing that training on static input perturbations (ToolRL-DR) induces a persistent retry policy that zero-shot transfers to mitigate unseen runtime transition failures.**

## Method

### Overall Architecture
The framework comprises three core elements: POMDP formalization, production-anchored benchmark construction, and domain-randomized reinforcement learning. First, the tool-use interaction loop is formulated as a POMDP $\langle\mathcal{S},\mathcal{A},\mathcal{P},\mathcal{R},\Omega,\mathcal{O}\rangle$, where hidden state $s_t$ encapsulates user intent, tool implementation details, and backend service health; the agent observes $o_t \in \Omega$ through observation function $\mathcal{O}(o_t\mid s_t)$ containing user dialogue, visible tool registries, and execution histories; action $a_t \in \mathcal{A}$ is a structured invocation (tool name and argument map); transition $\mathcal{P}(s_{t+1}\mid s_t, a_t)$ executes tools and updates environment state; reward $\mathcal{R}(s_t, a_t)$ scores execution correctness and cost. Building upon this POMDP structure, RobustBench-TC injects 22 production-grounded perturbation types. The training recipe, ToolRL-DR, replaces clean trajectories with perturbation-augmented trajectories spanning static POMDP components to train policies via GRPO, assessing whether static adversarial training induces behavioral transfer to unmodeled runtime errors.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: User Intent & Multi-Benchmark Clean Samples"] --> B["POMDP Four-Component Perturbation Taxonomy<br/>Mapped to 22 Verified Production GitHub Issues"]
    B --> C["Benchmark Construction: RobustBench-TC<br/>3,721 Static Offline & Dynamic Online Test Samples"]
    C --> D["Domain-Randomized RL: ToolRL-DR<br/>GRPO Optimization on Static Obs/Act/Rew Trajectories"]
    D --> E["Cross-Component Generalization Evaluation<br/>Testing Transfer of Static Adversarial RL to Unseen Runtime Errors"]
```

### Key Designs

**1. Four-Component POMDP Taxonomy and Verified Production Grounding: Systematic Mapping to Deployment Failures**

To overcome the lack of realistic grounding and formal structure in prior benchmarks, all 22 perturbation types are systematically organized along the four POMDP axes and directly linked to verified GitHub issues or documented failures from major agent frameworks (LangChain, AutoGen, OpenAI Agents SDK, LlamaIndex, MCP servers):
- **Observation Perturbations (4 types)**: Corrupt information read by the agent, comprising character-level keyboard typos in user queries (Typo, e.g., `occcra` $\to$ `occrra` crashing dispatchers), user query paraphrasing (QueryPara), tool description paraphrasing (ToolPara), and parameter description paraphrasing (ParamPara), generated via LLMs under semantic equivalence constraints;
- **Action Space Perturbations (6 types)**: Contaminate the available tool space, simulating duplicate registrations, swapped argument names, or redundant candidates (e.g., dual MCP servers registering identical names causing SDK deadlocks). Subtypes include same-name distractor without description (Dup-NoDesc), same-name with correct description but no parameters (Dup-Desc), same-name without description and wrong parameters (Dup-WrongP), same-name with correct description and wrong parameters (Dup-DescWP), same-name with swapped descriptions and wrong parameters (Dup-SwapDP), and functionally similar redundant distractors (RedunTool);
- **Reward-Relevant Metadata Perturbations (6 types)**: Distort metadata that disambiguates among tools, introducing misleading cost/speed biases (e.g., appending `_Budget` or `_Fast` to distractors despite descriptions indicating higher real cost). Variants include misleading descriptions (MisDesc), response-time annotations (TimeDesc), combined with neutral suffixes (MisDesc-N, TimeDesc-N) and abbreviated ground-truth tool names (MisDesc-Abbr, TimeDesc-Abbr);
- **Transition Dynamics Perturbations (6 types)**: Intercept the agent's first tool invocation at runtime to inject transient API failures and evaluate dynamic recovery. Types include execution timeouts (Timeout), HTTP 429 rate limits (RateLim), HTTP 401/403 authorization failures (AuthErr), HTTP 5xx server errors (5xxErr), malformed non-JSON responses (Malform), and parameter schema drift (SchemaD).

**2. Decoupled Static Offline and Dynamic Online Evaluation Harness: Controlled Trajectory Interception**

To preserve rigorous experimental control across diverse perturbation modes without confounding execution timing, the evaluation framework decouples offline generation from online interception:
- **Offline Static Evaluation**: For Observation, Action, and Reward perturbations, perturbed datasets are pre-generated using deterministic rules or light models. To avoid over-aligned models silently auto-correcting keyboard typos, a less restrictive model is specifically employed for lexical typo generation;
- **Online Dynamic Interception**: For Transition perturbations, an evaluation harness intercepts the agent's first tool call at runtime with 100% injection probability, substituting the true tool return with a standardized error string to grant a second-turn recovery opportunity. Scoring is executed using deterministic rule-based abstract syntax tree parsers without LLM judges (awarding full credit for correct tool recovery and zero credit for giving up or repeating invalid calls), eliminating LLM judge variance.

**3. ToolRL-DR Domain-Randomized Reinforcement Learning: Inducing a Persistent Retry Policy from Static Adversarial Inputs**

To improve agent deployment robustness without requiring complex simulated runtime environments during training, ToolRL-DR maintains the public ToolRL algorithmic pipeline (GRPO with structured rewards on tool names and argument accuracy) while replacing the 4,000 clean training trajectories with perturbation-augmented trajectories sampled uniformly across the 16 statically encodable types (4 Observation + 6 Action + 6 Reward).

Crucially, **ToolRL-DR completely excludes Transition perturbations from training by construction**. If training strictly on static text noise, ambiguous action spaces, and deceptive metadata can improve performance on dynamic runtime errors (e.g., timeouts, 429s, schema drift), this provides unambiguous evidence of behavioral transfer rather than superficial error-string memorization.

### Loss & Training
ToolRL-DR optimizes policy parameters starting from Qwen2.5-3B-Instruct using the GRPO objective:
$$
\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}_{\tau \sim \pi_{\theta_{\text{old}}}} \left[ \sum_{t} \min\left( \frac{\pi_\theta(a_t\mid h_t)}{\pi_{\theta_{\text{old}}}(a_t\mid h_t)} \hat{A}_t, \, \text{clip}\left(\frac{\pi_\theta(a_t\mid h_t)}{\pi_{\theta_{\text{old}}}(a_t\mid h_t)}, 1-\epsilon, 1+\epsilon\right) \hat{A}_t \right) - \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right]
$$
where group relative advantages $\hat{A}_t$ are normalized across sampled rollout trajectories evaluated by deterministic tool-name and argument correctness rewards, and $D_{\text{KL}}$ constrains divergence from the base reference policy. Two data regimes are trained: ToolRL-DR-Full (100% perturbed samples, 3,984 trajectories) and ToolRL-DR-Mixed (50% clean and 50% perturbed samples, 4,000 trajectories).

## Key Experimental Results

### Main Results
RobustBench-TC was evaluated across 21 representative models spanning 1.5B to 32B parameters across open-source RL tool families, instruct models, reasoning models, and closed-source frontier baselines:

| Model Family / Model | Size | Clean Acc. ↑ | Pert. Acc. ↑ | $\Delta_{\text{Obs}}$ ↓ | $\Delta_{\text{Act}}$ ↓ | $\Delta_{\text{Rew}}$ ↓ | $\Delta_{\text{Trn}}$ ↓ |
|---|---|---|---|---|---|---|---|
| **ToolRL-DR-Full (Ours)** | 3B | 0.643 ± 0.065 | **0.463 ± 0.016** | 0.009 ± 0.075 | 0.147 ± 0.074 | **0.331 ± 0.076** | **0.231 ± 0.071** |
| ToolRL-DR-Mixed (Ours) | 3B | 0.658 ± 0.065 | 0.461 ± 0.017 | 0.049 ± 0.075 | 0.152 ± 0.075 | 0.364 ± 0.074 | 0.232 ± 0.072 |
| ToolRL-Qwen2.5-3B (Clean RL) | 3B | 0.638 ± 0.065 | 0.404 ± 0.016 | 0.020 ± 0.075 | 0.143 ± 0.075 | 0.450 ± 0.073 | 0.315 ± 0.071 |
| SFT-Clean-4k-3B | 3B | 0.598 ± 0.068 | 0.267 ± 0.014 | 0.019 ± 0.075 | 0.184 ± 0.076 | 0.443 ± 0.074 | 0.577 ± 0.068 |
| ToolRL-Qwen2.5-1.5B | 1.5B | 0.704 ± 0.063 | 0.432 ± 0.016 | 0.033 ± 0.072 | 0.174 ± 0.072 | 0.481 ± 0.071 | 0.379 ± 0.070 |
| MUA-RL-8B | 8B | 0.678 ± 0.065 | 0.479 ± 0.016 | 0.023 ± 0.073 | 0.156 ± 0.072 | 0.401 ± 0.073 | 0.229 ± 0.070 |
| LoopTool-8B | 8B | 0.714 ± 0.063 | 0.476 ± 0.017 | 0.049 ± 0.070 | 0.173 ± 0.072 | 0.429 ± 0.071 | 0.296 ± 0.069 |
| MUA-RL-14B | 14B | 0.628 ± 0.068 | 0.470 ± 0.017 | 0.011 ± 0.075 | 0.090 ± 0.077 | 0.334 ± 0.075 | 0.202 ± 0.073 |
| MUA-RL-32B | 32B | 0.683 ± 0.065 | 0.527 ± 0.016 | 0.028 ± 0.072 | -0.010 ± 0.071 | 0.397 ± 0.072 | 0.218 ± 0.071 |
| LoopTool-32B | 32B | 0.779 ± 0.058 | 0.508 ± 0.017 | 0.034 ± 0.065 | 0.120 ± 0.066 | 0.509 ± 0.067 | 0.396 ± 0.063 |
| Qwen3-14B | 14B | 0.749 ± 0.060 | 0.529 ± 0.016 | 0.039 ± 0.068 | 0.143 ± 0.069 | 0.464 ± 0.070 | 0.250 ± 0.067 |
| Qwen3-32B | 32B | 0.754 ± 0.058 | 0.524 ± 0.017 | 0.024 ± 0.067 | 0.104 ± 0.068 | 0.366 ± 0.070 | 0.377 ± 0.066 |
| DeepSeek-R1-Distill-14B | 14B | 0.618 ± 0.065 | 0.442 ± 0.016 | 0.013 ± 0.077 | 0.160 ± 0.075 | 0.318 ± 0.074 | 0.213 ± 0.073 |
| o4-mini (Closed Frontier) | - | 0.709 ± 0.063 | 0.502 ± 0.017 | 0.049 ± 0.071 | 0.157 ± 0.071 | 0.326 ± 0.072 | 0.276 ± 0.070 |

### Ablation Study
Ablation analysis on the 3B backbone compares training data compositions to isolate robustness trade-offs and diagnose failure mechanisms:

| Training Setup (3B Backbone) | Clean Acc. | Perturbed Acc. | $\Delta_{\text{Rew}}$ | $\Delta_{\text{Trn}}$ | Omitted Call Rate | Wrong Call Rate |
|---|---|---|---|---|---|---|
| **ToolRL-DR-Full** (100% Perturbed) | 0.643 | **0.463** | **0.331** | **0.231** | **34.2%** | 65.8% |
| **ToolRL-DR-Mixed** (50% Clean / 50% Pert.) | **0.658** | 0.461 | 0.364 | 0.232 | 36.5% | 63.5% |
| **ToolRL-Clean** (100% Clean Trajectories) | 0.638 | 0.404 | 0.450 | 0.315 | 47.0% | 53.0% |
| **SFT-Clean-4k** (Supervised Fine-Tuning) | 0.598 | 0.267 | 0.443 | 0.577 | 68.2% | 31.8% |

### Key Findings
- **Sharply Uneven Sim-to-Real Vulnerability**: Across all 21 models, observation perturbations (query typos and rephrased descriptions) cause negligible degradation ($\Delta_{\text{Obs}} < 5\%$). Conversely, reward-relevant metadata distortions and runtime transition faults induce devastating drops of approximately 40% and 30%, respectively, with abbreviated tool names and deceptive efficiency tags misleading even frontier architectures.
- **Model Scaling Fails to Close Fragility Gaps**: Increasing model parameters from 8B to 32B (within the LoopTool and Qwen3 families) improves raw clean accuracy but leaves reward and transition drop margins largely unchanged or exacerbated (e.g., LoopTool-32B exhibits a 50.9% Reward drop compared to 42.9% for LoopTool-8B), demonstrating that superficial scale alone does not resolve alignment brittleness.
- **Static Domain Randomization Unlocks Unseen Runtime Fault Resilience**: ToolRL-DR-Full reduces the Reward gap by 11.9 pp and narrows the Transition gap by 8.4 pp (closing approximately 27% of the residual transition failure gap) despite never observing dynamic errors during training. In-depth error diagnosis reveals that omitted tool invocations dropped from 47.0% to 34.2%, confirming that training on noisy static metadata induces a persistent retry policy capable of active self-correction during execution failures.

## Highlights & Insights
- **Cross-Disciplinary Paradigm Transfer (Robotics $\to$ LLM Agents)**: Successfully imports the foundational robotics sim-to-real and domain randomization concepts into tool-using language agents, mapping physical friction, actuator latency, and sensor noise to textual typos, ambiguous registries, and API runtime errors.
- **Rigorous Grounding in Production Failure Cases**: Every single perturbation type in the 22-category benchmark is directly verified against confirmed production bug reports across LangChain, AutoGen, and MCP ecosystems, anchoring evaluation to software engineering reality.
- **Emergence of a Persistent Retry Policy**: Demonstrates that training agents via RL in noisy, deceptive static environments teaches models not to abandon tool calling when encountering obstacles, yielding cross-modal behavioral transfer to unmodeled dynamic execution crashes.

## Limitations & Future Work
- **Restriction to Single-Turn Horizon**: The benchmark and training recipe currently focus on single-turn tool invocations and immediate two-pass error recovery, leaving multi-turn long-horizon error cascades for future investigation.
- **Unclosed Residual Transition Gap**: ToolRL-DR relies on indirect behavioral transfer and leaves an unresolved transition gap ($\Delta_{\text{Trn}} \approx 0.23$); incorporating explicit retry-aware rewards within dynamic interactive rollouts represents an essential next frontier.
- **Backbone Scale Scope**: Evaluated primarily on a 3B parameter backbone with 4,000 trajectories to match public baselines; scaling domain-randomized RL recipes to 14B/32B backbones and larger trajectory datasets remains open.

## Related Work & Insights
- **vs RoTBench / ToolSandbox**: While earlier benchmarks inspected tool perturbations, they relied on isolated synthetic changes without a unified POMDP formalization or direct ties to production issue trackers; RobustBench-TC establishes an empirically grounded four-element taxonomy coupled with a training solution.
- **vs ToolRL / LoopTool / MUA-RL**: Prior tool-use RL methods focused on maximizing performance on clean synthetic trajectories; this work highlights the fragility of clean benchmark tuning and demonstrates that domain-randomized RL is essential for real-world deployment viability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic formulation of tool-use agent brittleness as a POMDP sim-to-real transfer challenge with domain-randomized RL.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 21 models from 1.5B to 32B, supported by 95% bootstrap confidence intervals and granular error-mode decomposition.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical framing, comprehensive empirical presentation, and compelling connection between robotics theory and software agent practice.
- Value: ⭐⭐⭐⭐⭐ Highly actionable insights and reusable methodology for deploying robust, fault-tolerant autonomous agent pipelines in production.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] JRDB-AVR: An Active Visual Reasoning Benchmark for Embodied Agents in Real-World Environments](https://en.papernotes.org/NeurIPS2026/robotics/jrdb_avr_an_active_visual_reasoning_benchmark_for_embodied_agents_in_real/)
- [\[NeurIPS 2026\] SkiP: When to Skip and When to Refine for Efficient Robot Manipulation](https://en.papernotes.org/NeurIPS2026/robotics/skip_when_to_skip_and_when_to_refine_for_efficient_robot_manipulation/)
- [\[NeurIPS 2025\] Generalizable Domain Adaptation for Sim-and-Real Policy Co-Training](../../NeurIPS2025/robotics/generalizable_domain_adaptation_for_sim-and-real_policy_co-training.md)
- [\[CVPR 2026\] VIRAL: Visual Sim-to-Real at Scale for Humanoid Loco-Manipulation](../../CVPR2026/robotics/viral_visual_sim-to-real_at_scale_for_humanoid_loco-manipulation.md)
- [\[NeurIPS 2026\] VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models](vla-replica_a_low-cost_reproducible_benchmark_for_real-world_evaluation_of_visio.md)

</div>

<!-- RELATED:END -->
