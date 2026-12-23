---
title: >-
  [Paper Note] SkillGen: Verified Inference-Time Agent Skill Synthesis
description: >-
  [NeurIPS 2026][LLM Agent][Agent Skills] SkillGen synthesizes a single auditable inference-time skill from agent trajectories via contrastive induction and potential-outcome verification without weight updates.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Agent Skills
  - Inference-Time Intervention
  - Multi-Agent Systems
date: 2026-10-30
content_hash: c3985d7bb54c9c7e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/skillgen_verified_inference-time_agent_skill_synthesis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/skillgen_verified_inference-time_agent_skill_synthesis/) for clean math rendering, diagrams, and cross-venue search.

# SkillGen: Verified Inference-Time Agent Skill Synthesis

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10999](https://arxiv.org/abs/2605.10999)  
**OpenReview**: [https://openreview.net/forum?id=uhXX7721wa](https://openreview.net/forum?id=uhXX7721wa)  
**Code**: [https://github.com/yccm/SkillGen](https://github.com/yccm/SkillGen)  
**Area**: LLM Agent  
**Keywords**: Agent Skills, Inference-Time Intervention, Contrastive Induction, Causal Verification, Multi-Agent Systems  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/skillgen_verified_inference-time_agent_skill_synthesis/](https://en.papernotes.org/NeurIPS2026/llm_agent/skillgen_verified_inference-time_agent_skill_synthesis/)  

## TL;DR
SkillGen introduces a training-free, multi-agent framework that automatically synthesizes a single auditable inference-time skill from baseline agent trajectories via contrastive induction and a closed-loop generation-verification-refinement pipeline gated by causal net-effect evaluation.

## Background & Motivation
Large language models (LLMs) are increasingly deployed as autonomous agents to solve complex, multi-step interactive reasoning and tool-use challenges. In this setting, agent skills—modular inference-time procedures consisting of structured instructions, contextual knowledge, and optional helper scripts—have emerged as a compelling paradigm to enhance agent execution without updating model weights. Inference-time skills are inherently auditable and controllable, allowing human engineers to inspect behavioral rules, revise prompts directly, and evaluate operational changes prior to deployment. In practice, however, constructing high-quality skills remains predominantly reliant on manual trial-and-error by domain experts, severely hindering scalable adaptation across diverse environments.

Automated skill discovery and synthesis pipelines aim to extract reusable knowledge directly from agent trajectories. Nonetheless, prior approaches face two fundamental bottlenecks. First, existing methods predominantly extract lessons from successful trajectories alone; even when failure cases are considered, they are typically summarized in isolation rather than contrasted with neighboring successes on the same task. Consequently, agents miss fine-grained contrastive signals—such as intermediate sanity checks executed in successful rollouts but omitted in failed attempts. Second, existing frameworks lack empirical verification of the causal benefit of synthesized skills. Introducing a candidate skill can repair certain baseline failures while inadvertently inducing regressions on instances that the baseline model previously solved correctly.

To overcome these challenges, this paper formalizes automated skill synthesis through the lens of causal potential outcomes. **Core idea: model agent skills as inference-time interventions on the baseline trajectory kernel, employ contrastive induction across paired successful and failed rollouts to isolate pivotal behavioral divergences, and gate deployment through a closed-loop generation-verification-refinement loop that strictly requires a positive empirical net effect (repairs minus regressions).**

## Method

### Overall Architecture
SkillGen takes as input a base agent $\mathcal{A}$, an existing trajectory dataset split into an induction subset $\mathcal{D}_{\mathrm{ind}}$ and a construction-time verification subset $\mathcal{D}_{\mathrm{ver}}$, and a task-level evaluator $\mathcal{E}$. The framework coordinates three specialized agents across three phases: baseline trajectory elicitation, contrastive behavioral induction, and an iterative generation-verification-refinement loop. It outputs a single verified, human-readable skill $s^{\star}$ whose empirical net effect surpasses an absolute and relative margin threshold.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Baseline Rollout Elicitation<br/>Collect successes & failures"] --> B["Contrastive Behavioral Induction<br/>Cluster patterns & retrieve local pairs"]
    B --> C["Candidate Skill Generation<br/>Project into structured 3-part schema"]
    C --> D["Paired Verification<br/>Compute repairs vs. regressions"]
    D --> E{"Exceeds verification gate<br/>and budget exhausted?"}
    E -->|Iterate / Not converged| F["Structured Refinement<br/>Keep/remove/add/emphasize update"]
    F --> C
    E -->|Passes gate & maximum gain| G["Deploy Active Skill<br/>Inject into system prompt slot"]
    E -->|Fails gate threshold| H["Mark Deprecated<br/>Fall back to empty intervention"]
```

### Key Designs

**1. Local Contrastive Induction: Pinpointing Micro-Decisions Between Success and Failure**

Global summaries of isolated trajectories frequently overlook the exact operational missteps that turn a plausible plan into an execution failure. To bridge this gap, the induction agent compresses the induction rollouts into a structured diagnostic summary $\mathcal{Z} = (a_0, \mathcal{F}, \mathcal{S}, \mathcal{C})$. Beyond standard task-level abstraction $a_0$ and embedding-clustered failure/success summaries $\mathcal{F}$ and $\mathcal{S}$, SkillGen incorporates a local contrastive set $\mathcal{C}$. For every failure trajectory $i \in \mathcal{I}^-$, the agent retrieves its nearest successful neighbor $j(i) = \arg\min_{j \in \mathcal{I}^+} d(e_i^-, e_j^+)$ within the same task category using text embeddings, prompting an LLM to compare the paired trajectories:

$$c_i = \operatorname{Contr}(x_i, \tau_i^0, x_{j(i)}, \tau_{j(i)}^0)$$

This differential analysis isolates the decisive action present in the success but omitted in the failure (e.g., verifying tool output formats or intermediate object containment states), grounding subsequent instructions in behavioral patterns that the base agent has already demonstrated the capacity to perform.

**2. Standardized Auditable Skill Schema: Natural Language Body with Controlled Interfaces**

To guarantee that generated skills remain interpretable and auditable while preventing uncontrolled expansion of tool execution spaces, the generation agent projects the diagnostic summary $\mathcal{Z}$ into a standardized three-part prompt template $u = (u_{\mathrm{ctx}}, u_{\mathrm{succ}}, u_{\mathrm{fail}})$. Here, $u_{\mathrm{ctx}}$ specifies the task context and constraints; $u_{\mathrm{succ}}$ crystallizes robust execution workflows distilled from $\mathcal{S}$ and positive contrastive pairs; and $u_{\mathrm{fail}}$ encodes preventative guardrails and anti-patterns derived from $\mathcal{F}$ and negative contrastive instances. For tool-intensive or scientific domains, the skill can incorporate auxiliary executable scripts $\mathcal{P}$ and reference documents $\mathcal{R}$. Crucially, refinement edits across subsequent iterations are restricted exclusively to the natural language body $u$, freezing the tool API and script declarations to maintain architectural stability and deterministic execution.

**3. Potential-Outcome Paired Verification and Net-Gain Gating: Balancing Repairs and Regressions**

Skill interventions inherently exhibit side effects: an intervention that fixes some errors may simultaneously break previously working routines. Grounded in Rubin's potential outcome framework, SkillGen evaluates both the baseline potential outcome $Y^0(\tilde{x}_j)$ and the skill-augmented outcome $Y^s(\tilde{x}_j)$ under identical seeds for all verification inputs $\tilde{x}_j \in \mathcal{D}_{\mathrm{ver}}$. This paired comparison explicitly categorizes repairs $n_{01}(s)$ ($Y^0=0 \to Y^s=1$) and regressions $n_{10}(s)$ ($Y^0=1 \to Y^s=0$). The empirical net gain is formulated as:

$$G_m(s) = n_{01}(s) - n_{10}(s)$$

The verification agent summarizes these outcomes into actionable feedback $\Phi = (\Phi_{\mathrm{keep}}, \Phi_{\mathrm{remove}}, \Phi_{\mathrm{add}}, \Phi_{\mathrm{emphasize}})$ to steer targeted edits. Upon completing $K$ rounds, Best-of-$K$ candidate selection identifies the top candidate $s^{\star} = \arg\max_r G_m(s^{(r)})$. Before production deployment, the skill must satisfy a dual-threshold verification gate:

$$G_m(s^{\star}) \ge \gamma_m, \quad \text{where } \gamma_m = \max\{g_{\mathrm{abs}}, \lceil g_{\mathrm{rel}} m \rceil, 1\}$$

If the candidate fails to achieve the absolute repair count $g_{\mathrm{abs}}$ or the relative gain threshold $g_{\mathrm{rel}} m$, it is flagged as `deprecated` and replaced by the empty intervention $\varnothing$, eliminating the risk of deploying performance-degrading skills.

### Loss & Training
SkillGen is a fully non-parametric, inference-time framework that involves no parameter updates or gradient back-propagation. The optimization objective is maximizing the expected causal treatment effect $\Delta(s)$ over the task distribution:

$$\Delta(s) = \mathbb{E}_{x \sim p}\left[\mathbb{E}[Y^s(x) \mid x, s] - \mathbb{E}[Y^0(x) \mid x]\right]$$

During construction, auxiliary agent roles (induction, generation, verification) are performed by a frozen auxiliary model (GPT-5.4-Mini in standard runs) using temperature 0. The default configuration uses an induction/verification split of 70/30, maximum refinement budget $K=8$, cluster range $k \in [2, 8]$, maximum 20 contrastive pairs, and gate hyperparameters $g_{\mathrm{abs}}=2$, $g_{\mathrm{rel}}=0.05$. The mean one-time token construction cost is 5.6M tokens per benchmark-model pair ($\approx \$8.2$ API cost), with deployed per-call inference overhead remaining bounded within standard system prompt limits (median 5,919 tokens).

## Key Experimental Results

### Main Results
Evaluation spans interactive environments (ALFWorld, ScienceWorld), code generation (LiveCodeBench), web navigation (Mind2Web), tool usage (MCPBench, $\tau$-Bench), question answering and chemistry (PubMedQA, ChemLLMBench), and social simulation (SocialMaze) across 8 open-weight and proprietary base LLMs. Across 80 evaluated held-out benchmark-split-model entries, SkillGen achieves positive gains on 50, remains neutral on 25 (primarily due to verification gate rejection of harmful candidates), and exhibits minor regressions on only 5.

| Benchmark / Split | Base Model | Baseline Acc. (Base) | Skill-Augmented (Skill) | Net Delta ($\Delta$) |
|---|---|---|---|---|
| ALFWorld (OOD) | GPT-5.4-Nano | 72.94% | 94.90% | +21.96% |
| ALFWorld (OOD) | Gemma-4-26B | 82.35% | 93.73% | +11.37% |
| ScienceWorld | GPT-5.4-Nano | 29.00% | 54.00% | +25.00% |
| ScienceWorld | Gemma-4-26B | 18.00% | 34.00% | +16.00% |
| SocialMaze (FTS) | Claude-Haiku-4.5 | 58.00% | 80.00% | +22.00% |
| SocialMaze (FTS) | GPT-5.4-Mini | 56.00% | 80.00% | +24.00% |
| MCPBench (All) | Llama-3.1-8B | 17.50% | 40.00% | +22.50% |
| Macro Average (8 Models) | Open + Proprietary | 51.05% | 56.70% | +5.65% (Per-model range: +3.27% to +10.08%) |

When compared against state-of-the-art automatic skill-generation baselines (Trace2Skill, SkillX, EvoSkill, and CoEvoSkills) under an identical single-skill, natural-language prompt interface without external tool aids, SkillGen consistently delivers the highest accuracy improvements across ALFWorld IOD/OOD and ScienceWorld.

### Ablation Study
Ablations on ALFWorld (OOD) and ChemLLMBench yield prediction quantify the contribution of each architectural component:

| Configuration / Variant | ALFWorld (OOD) $\Delta$ | ChemLLMBench Yield $\Delta$ | Description |
|---|---|---|---|
| Full SkillGen | **+15.2%** | **+16.1%** | Complete contrastive induction and gated refinement |
| A1: Few-shot ICL ($k=3$) | +4.1% | +2.3% | Replaces induced skill with retrieved raw trajectories |
| A2: No Refinement ($K=1$) | +8.7% | +7.4% | Single-pass generation without closed-loop feedback |
| A3: No Verification Gate | +3.5% | -3.1% | Deploys latest round candidate directly without gating |
| A4: No Failure Lessons | +6.2% | +9.8% | Omits negative cluster and contrastive induction signals |
| A5: Plain-text Skill | +14.8% | +4.2% | Disables script and reference document bundles |

### Key Findings
- **Non-monotonicity of Refinement and Best-of-$K$ Necessity**: Successive refinement rounds exhibit high variance. By round 8, the average unselected candidate drops to an expected delta of $-3.1$ percentage points, whereas the Best-of-$K$ verified candidate attains $+8.1$ percentage points—an 11 pp gap. This confirms that the verification gate is not merely a fallback filter but an indispensable selector.
- **Cross-Model Skill Transferability**: In 120 cross-model transfer evaluations, 70% of transferred skills produce non-negative gains and 42% exceed $+5$ pp. Counterintuitively, the most capable baseline models do not necessarily author the most transferable skills: Qwen-2.5-7B produces the best transfer skills on ALFWorld, while GPT-5.4-Nano leads on ScienceWorld.
- **Task Boundaries and Failure Characteristics**: In procedural environments requiring long-horizon coordination (ALFWorld, ScienceWorld), skills effectively enforce sequential task dependencies. Conversely, in algorithmic coding (LiveCodeBench) and deep property classification, skills fail to rescue problems requiring absent foundational domain knowledge or non-obvious combinatorial structures.

## Highlights & Insights
- **Inference-Time Skills as Causal Interventions**: Framing skill induction through Rubin's potential outcomes shifts the optimization objective from raw win rates to verifiable net gains ($n_{01} - n_{10}$), systematically exposing regression hazards.
- **Micro-Contrastive Induction via Nearest Neighbors**: By pairing failed trajectories with their closest same-task successes, the system isolates subtle, actionable procedural nuances without relying on high-level speculative failure categorization.
- **Safety-First Deprecation Gate**: Building an explicit fallback gate into the deployment logic ensures that when a candidate skill fails to prove empirical utility during construction, the agent seamlessly reverts to its base behavior with guaranteed zero harm.

## Limitations & Future Work
- **Author-Admitted Limitations**: Accepted skills that pass verification can still occasionally overfit and cause regressions on held-out distributions; furthermore, freezing auxiliary script APIs after round 1 restricts dynamic tool synthesis.
- **Independent Observations**: The framework heavily assumes an accurate and low-latency task-level evaluator; noisy reward functions in open-ended creative domains could corrupt verification statistics.
- **Promising Improvements**: Future research could integrate dynamic code execution sandboxes into the refinement loop and explore sub-trajectory localized interventions for complex workflows.

## Related Work & Insights
- **vs Trace2Skill**: Trace2Skill merges independent summaries from success and error branches; SkillGen explicitly pairs nearest-neighbor failures and successes to extract localized behavioral deltas, backed by causal verification.
- **vs EvoSkill / SkillX**: These baselines maintain multi-skill libraries requiring test-time retrieval and routing; SkillGen synthesizes a single, auditable, high-density skill artifact, guaranteeing fixed context overhead and deterministic behavior.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering integration of potential-outcome causal verification and contrastive trajectory induction for agent skills.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exhaustive evaluation across 8 models, 10 benchmarks, 4 competitive baselines, and extensive transfer/ablation studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation, clear narrative, and detailed empirical reporting.
- Value: ⭐⭐⭐⭐⭐ Establishes a dependable, auditable paradigm for adapting and improving foundation agents without retraining.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Inductive Deductive Synthesis: Enabling AI to Generate Formally Verified Systems](inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems.md)
- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)
- [\[NeurIPS 2026\] Latent Action Reparameterization for Efficient Agent Inference](https://en.papernotes.org/NeurIPS2026/llm_agent/latent_action_reparameterization_for_efficient_agent_inference/)
- [\[NeurIPS 2026\] EvoChamber: Test-Time Co-Evolution of Multi-Agent System at Individual, Team, and Population Levels](https://en.papernotes.org/NeurIPS2026/llm_agent/evochamber_test_time_co_evolution_of_multi_agent_system_at_individual_team_and_p/)
- [\[NeurIPS 2026\] ROAR: Benchmarking LMM Agents under Real-Time Constraints in Multiplayer Action-Shooter Games](https://en.papernotes.org/NeurIPS2026/llm_agent/roar_benchmarking_lmm_agents_under_real-time_constraints_in_multiplayer_action-s/)

</div>

<!-- RELATED:END -->
