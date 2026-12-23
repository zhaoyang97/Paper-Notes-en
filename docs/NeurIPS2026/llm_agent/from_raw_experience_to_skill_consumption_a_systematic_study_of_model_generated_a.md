---
title: >-
  [Paper Note] From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills
description: >-
  [NeurIPS 2026][Others] This paper systematically investigates the full lifecycle of language agent skills across experience generation, skill extraction, and skill consumption, proposes the disentangled EE/TE evaluation metrics, reveals the empirical inversion between textual plausibility and downstream utility, and introduces utility-grounded meta-skill guidance to achieve consistent downstream gains.
tags:
  - "NeurIPS 2026"
  - "Others"
  - "Agent"
  - "LLM Agent"
  - "Skill Extraction"
  - "In-Context Learning"
date: 2026-10-30
content_hash: c5da43955a933c8b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/from_raw_experience_to_skill_consumption_a_systematic_study_of_model_generated_a/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/from_raw_experience_to_skill_consumption_a_systematic_study_of_model_generated_a/) for clean math rendering, diagrams, and cross-venue search.

# From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills

**Conference**: NeurIPS 2026  
**arXiv**: [2605.23899](https://arxiv.org/abs/2605.23899)  
**Code**: [https://github.com/agentskills/agentskills](https://github.com/agentskills/agentskills)  
**Area**: LLM Agent  
**Keywords**: Agent skills, skill extraction, experience distillation, negative transfer, meta-skill guidance  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/from_raw_experience_to_skill_consumption_a_systematic_study_of_model_generated_a/](https://en.papernotes.org/NeurIPS2026/llm_agent/from_raw_experience_to_skill_consumption_a_systematic_study_of_model_generated_a/)  

## TL;DR
This paper presents a systematic evaluation and mechanistic diagnosis of model-generated agent skills across the full "experience generation $\to$ skill extraction $\to$ skill consumption" lifecycle, proposes disentangled Extraction Efficacy (EE) and Target Evolvability (TE) metrics, exposes a severe negative correlation between textual plausibility and downstream utility, and validates a drop-in meta-skill prior based on failure mechanism encoding, actionable specificity, and risk blacklists that delivers consistent improvements across all domains.

## Background & Motivation
Large language model (LLM) agents increasingly accumulate expertise by reusing structured skills distilled from past execution trajectories without retraining. Unlike traditional manual curation or single-task supervised fine-tuning, domain-level skills package recurring execution patterns and procedural heuristics within a domain into reusable prompt artifacts, enabling fast adaptation across tasks via in-context learning. With the surge of automated skill distillation pipelines in open-source and commercial agent frameworks, model-generated skills have become a central pillar of scalable, self-evolving agent architectures.

However, existing empirical evaluations remain severely fragmented. Prior benchmarks (e.g., SkillsBench, SWE-Skills-Bench, Skills-in-the-Wild) focus almost exclusively on the skill consumption stage, quantifying marginal performance deltas when agents are equipped with human-crafted or pre-existing repository skills while leaving the upstream experience collection and skill extraction stages completely unexamined. Conversely, benchmarks targeting skill extraction (such as SkillCraft) restrict skills to executable Python tool-composition functions over tailored task suites, leaving it unclear whether findings generalize to broader, natural-language procedural agent tasks. Consequently, the research community lacks an end-to-end understanding of whether domain-level, model-generated skills reliably work, when and why negative transfer occurs, and what underlying properties govern downstream utility.

This study closes this gap by introducing a utility-grounded evaluation framework that strips away confounding scaffolding and prompt-engineering tricks. The study spans five distinct domains—embodied planning, productivity software, software engineering, web search, and multi-turn tool calling—systematically varying extractor and target models while evaluating performance deltas on held-out test splits. **The core idea is to establish an end-to-end, orthogonal evaluation framework across the experience generation, skill extraction, and skill consumption lifecycle, uncover the fundamental inversion between surface textual plausibility and downstream task utility, and operationalize utility-grounded dimensions into a drop-in meta-skill prior that consistently boosts skill extraction efficacy.**

## Method

### Overall Architecture
The framework establishes a clean, modular three-stage lifecycle to isolate model-intrinsic extraction capabilities from engineering artifacts:
1. **Experience Generation**: A target model $M$ executes training task instances $Q_{\mathcal{D}}^{\text{train}}$ in domain $\mathcal{D}$, generating an experience pool $\mathcal{T}_{M,\mathcal{D}}$ containing both successful and failed multi-turn trajectories;
2. **Skill Extraction**: An extractor model $E$ distills $\mathcal{T}_{M,\mathcal{D}}$ via a minimal two-phase protocol (independent per-trajectory analysis followed by hierarchical tree reduction) into a single domain-level skill artifact $\mathcal{S}_{E,M,\mathcal{D}}$ conforming to the open Agent Skills schema;
3. **Skill Consumption**: The generated skill is injected into the system prompt of the same target model $M$ and evaluated on a held-out test split $Q_{\mathcal{D}}^{\text{test}}$ to measure the net performance gain $\Delta(E,M,\mathcal{D})$ relative to a no-skill baseline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs: Target Model M and Training Tasks Q_train"] --> B["Stage 1: Experience Generation and Pool Construction<br/>Collect multi-turn success and failure traces"]
    B --> C["Stage 2: Minimal Two-Phase Skill Extraction<br/>Independent per-trajectory map and hierarchical merge"]
    C --> D["Stage 3: Skill Consumption on Held-Out Test Tasks<br/>System prompt injection and downstream Delta evaluation"]
    D --> E["Disentangled Bidirectional Metric Evaluation<br/>Compute Extraction Efficacy EE and Target Evolvability TE"]
    E --> F["Utility-Grounded Meta-Skill Prior Guidance<br/>Inject 3-dim validated rubric to boost extractor capability"]
```

### Key Designs

**1. Minimal Two-Phase Extraction Architecture: Isolating Inherent Distillation Capabilities**
Existing extraction pipelines frequently rely on multi-agent consensus, complex conflict arbitration, or reinforcement learning feedback, obscuring whether downstream gains stem from pipeline scaffolding or inherent model distillation ability. To ensure fair attribution, this paper adopts a strictly minimal extraction protocol:
In **Per-Trajectory Analysis**, the extractor $E$ processes each interaction trajectory $\tau_i$ independently, distilling up to $K$ behavioral patterns (success patterns encoding effective strategies or failure patterns capturing fatal traps) into pattern set $u_i = \{p_1, \dots, p_k\}$, which runs fully in parallel;
In **Hierarchical Consolidation**, pattern sets are merged via tree-structured reduction with a branching factor $G$ (default $G=10$):
$$U^{(0)} = U, \quad U^{(\ell+1)} = \left\{ \mathrm{Merge}_E \left( u_{G(j-1)+1}^{(\ell)}, \dots, u_{Gj}^{(\ell)} \right) \right\}_j, \quad \text{until } |U^{(L)}| = 1.$$
At each reduction step, $E$ deduplicates, reconciles conflicts, and generalizes overlapping patterns until a single unified pattern set remains. The final pattern set is translated via structured tool-calling operations into a standard schema containing name, description, Markdown instructions, and optional script references.

**2. Disentangled Bidirectional Evaluation Metrics: Decoupling Extraction Efficacy from Target Evolvability**
For any extractor $E$, target model $M$, and domain $\mathcal{D}$, the raw downstream delta is defined as:
$$\Delta(E,M,\mathcal{D}) = \mathrm{Perf}(M \mid \mathcal{S}_{E,M,\mathcal{D}}, Q_{\mathcal{D}}^{\text{test}}) - \mathrm{Perf}(M \mid Q_{\mathcal{D}}^{\text{test}}).$$
To disentangle whether an outcome is driven by the extractor's distillation strength or the target's consumption elasticity, two orthogonal metrics are introduced:
- **Extraction Efficacy (EE)**: For a fixed extractor $E$, EE evaluates its consistency in turning heterogeneous experience pools from different target models into beneficial downstream skills across the target set $\mathcal{M}$:
  $$\mathrm{EE}(E,\mathcal{D}) = \frac{1}{|\mathcal{M}|} \sum_{M \in \mathcal{M}} \Delta(E,M,\mathcal{D}).$$
- **Target Evolvability (TE)**: For a fixed target model $M$, TE measures how effectively $M$ can benefit from skills extracted by diverse extractors from its own past interaction history across extractor set $\mathcal{E}$:
  $$\mathrm{TE}(M,\mathcal{D}) = \frac{1}{|\mathcal{E}|} \sum_{E \in \mathcal{E}} \Delta(E,M,\mathcal{D}).$$
This formulation exposes asymmetries: a model can be an excellent executor but a poor extractor, and high-capacity targets often have higher evolvability than smaller models.

**3. Utility-Grounded Meta-Skill Prior Guidance: Overcoming the Textual Plausibility Trap**
The authors find that unguided LLM judges evaluating skill quality rely on surface textual fluency (e.g., clarity, grammatical structure, neutral tone), resulting in near-random preference accuracy (46.4%) and an inverse correlation on large-gap pairs ($\delta \ge 5\%$, where accuracy drops to 15.8%). By analyzing 151 high-gap skill pairs, the authors discover that downstream gains are driven by three concrete dimensions:
- **Failure Mechanism Encoding (65.5% better-rate)**: Articulating the root cause of execution failure rather than merely stating that an error occurred (e.g., explaining that headless spreadsheet environments do not recalculate formula strings);
- **Actionable Specificity (66.0% better-rate)**: Providing step-level procedural operations grounded in concrete environment tools and data structures (e.g., iterating in reverse order when deleting rows to prevent index shifting);
- **High-Risk Action Blacklist (64.6% better-rate)**: Explicitly forbidding destructive or deadlock-inducing action patterns.
Condensing these three validated dimensions into a compact meta-skill prior and inserting it directly into the extractor's system prompt boosts LLM judge accuracy to 73.8% and yields universal downstream task improvements without changing pipeline code.

## Key Experimental Results

### Main Results
The main evaluation spans five benchmarks: ALFWorld (embodied planning), SpreadsheetBench (productivity), SWE-bench-Verified (software engineering), SEAL-0 (web search QA), and BFCL-v4 (multi-turn tool calling), across 6 target models and 5 extractors. Table 1 reports the downstream performance gain $\Delta$ (percentage points) and aggregate EE and TE metrics.

| Domain / Benchmark | Target Model | Base (No Skill) | Ext: GPT-5.4 | Ext: 5.4-mini | Ext: 3.1-Pro | Ext: 3.1-FL | Ext: 3.5-35B | TE (Average Delta) |
|---|---|---|---|---|---|---|---|---|
| **ALFWorld** (Embodied) | GPT-5.4 | 68.66 | +1.49 | +6.47 | +7.46 | +4.98 | +4.23 | **+4.93** |
| | GPT-5.4-mini | 52.24 | +1.00 | +4.23 | +2.74 | +2.24 | +3.98 | **+2.84** |
| | Gemini-3.1-Pro | 87.56 | +0.50 | +0.75 | +0.00 | -0.75 | -1.24 | **-0.15** |
| | Gemini-3.1-FL | 51.99 | -2.49 | -1.24 | +1.49 | -2.49 | -3.23 | **-1.59** |
| | Qwen3.5-35B | 57.21 | -1.99 | -3.48 | -0.75 | +0.50 | -1.00 | **-1.34** |
| | Qwen3.5-9B | 36.07 | -2.49 | -2.99 | -1.24 | -1.99 | +0.25 | **-1.69** |
| | **EE (Extraction Efficacy)** | — | **-0.66** | **+0.62** | **+1.62** | **+0.42** | **+0.50** | — |
| **SpreadsheetBench** (Productivity) | GPT-5.4 | 37.17 | +4.33 | +9.00 | +14.00 | +14.66 | +6.33 | **+9.66** |
| | GPT-5.4-mini | 29.33 | +0.34 | +2.50 | +3.67 | +4.50 | +1.00 | **+2.40** |
| | Gemini-3.1-Pro | 35.83 | -0.50 | -2.67 | +6.50 | +5.33 | +5.83 | **+2.90** |
| | Gemini-3.1-FL | 25.00 | +2.67 | +1.83 | +1.50 | +6.17 | +7.33 | **+3.90** |
| | Qwen3.5-35B | 23.83 | +2.00 | +5.50 | +0.17 | +3.34 | -3.50 | **+1.50** |
| | Qwen3.5-9B | 13.67 | +1.16 | +3.16 | -1.17 | +1.16 | +3.00 | **+1.46** |
| | **EE (Extraction Efficacy)** | — | **+1.67** | **+3.22** | **+4.11** | **+5.86** | **+3.33** | — |
| **SWE-bench-Verified** (Coding) | GPT-5.4 | 68.40 | +4.67 | +1.33 | +2.00 | +4.00 | +2.27 | **+2.85** |
| | GPT-5.4-mini | 59.73 | +3.20 | +3.20 | +1.73 | +3.60 | +2.80 | **+2.91** |
| | Gemini-3.1-Pro | 66.53 | +2.00 | +2.80 | +2.13 | +3.47 | -1.60 | **+1.76** |
| | Gemini-3.1-FL | 55.47 | +2.67 | +3.33 | +2.93 | +3.47 | -0.93 | **+2.29** |
| | Qwen3.5-35B | 52.93 | +3.20 | +2.00 | +2.53 | +2.93 | +2.00 | **+2.53** |
| | Qwen3.5-9B | 33.33 | -1.07 | +2.40 | -1.60 | +1.20 | +0.93 | **+0.37** |
| | **EE (Extraction Efficacy)** | — | **+2.45** | **+2.51** | **+1.62** | **+3.11** | **+0.91** | — |
| **SEAL-0** (Web Search) | GPT-5.4 | 51.24 | +6.47 | +4.23 | +7.71 | +1.74 | +1.74 | **+4.38** |
| | GPT-5.4-mini | 45.27 | -1.49 | +3.23 | -3.98 | +3.98 | -4.23 | **-0.50** |
| | Gemini-3.1-Pro | 55.97 | -4.23 | -1.99 | +1.99 | +2.49 | -3.48 | **-1.04** |
| | Gemini-3.1-FL | 14.93 | +9.45 | +8.21 | +2.99 | -1.24 | +7.21 | **+5.32** |
| | Qwen3.5-35B | 40.55 | +1.74 | +6.47 | -3.73 | +4.73 | +2.24 | **+2.29** |
| | Qwen3.5-9B | 33.83 | +10.70 | +8.96 | -5.72 | +5.97 | -2.99 | **+3.38** |
| | **EE (Extraction Efficacy)** | — | **+3.77** | **+4.85** | **-0.12** | **+2.95** | **+0.08** | — |
| **BFCL-v4** (Tool Calling) | GPT-5.4 | 51.68 | +3.08 | +5.04 | +0.42 | +5.04 | -2.24 | **+2.27** |
| | GPT-5.4-mini | 53.50 | +3.92 | +6.16 | +7.56 | +5.18 | +2.94 | **+5.15** |
| | Gemini-3.1-Pro | 51.82 | +5.32 | +5.88 | -4.34 | +0.14 | +6.02 | **+2.60** |
| | Gemini-3.1-FL | 41.18 | +4.06 | +4.62 | +4.20 | +8.12 | +3.64 | **+4.93** |
| | Qwen3.5-35B | 57.56 | -0.70 | +0.84 | +1.54 | +2.80 | +1.82 | **+1.26** |
| | Qwen3.5-9B | 46.78 | +2.94 | +2.94 | +1.82 | -0.98 | -1.12 | **+1.12** |
| | **EE (Extraction Efficacy)** | — | **+3.10** | **+4.25** | **+1.87** | **+3.38** | **+1.84** | — |

### Ablation Study: Meta-Skill Guidance vs. Naive Plausibility
The authors compare the downstream effectiveness of skills generated under three conditions across three benchmark domains: unguided original extraction, extraction augmented with a 7-dimension plausibility rubric (clarity, completeness, conciseness, etc.), and extraction guided by the 3-dimension validated utility rubric.

| Domain | Target Model | Base (No Skill) | Original Skill | Plausibility Rubric (7-dim) | Validated Rubric (3-dim) | Delta: Plaus vs. Orig | Delta: Valid vs. Orig |
|---|---|---|---|---|---|---|---|
| **ALFWorld** | GPT-5.4 | 68.66 | 75.12 | 74.13 | **76.12** | -0.99 | **+1.00** |
| | Gemini-3.1-Pro | 87.56 | 88.31 | 87.81 | **88.81** | -0.50 | **+0.50** |
| | Qwen3.5-35B | 57.21 | 53.73 | 53.50 | **54.11** | -0.23 | **+0.38** |
| **SpreadsheetBench** | GPT-5.4 | 37.17 | 46.17 | 40.17 | **48.50** | -6.00 | **+2.33** |
| | Gemini-3.1-Pro | 37.50 | 33.17 | 34.33 | **36.75** | +1.16 | **+3.58** |
| | Qwen3.5-35B | 23.83 | 29.33 | 31.49 | **33.02** | +2.16 | **+3.69** |
| **SWE-bench** | GPT-5.4 | 68.40 | 69.72 | 68.64 | **70.10** | -1.08 | **+0.38** |
| | Gemini-3.1-Pro | 66.53 | 69.33 | 70.96 | **70.58** | +1.63 | **+1.25** |
| | Qwen3.5-35B | 52.92 | 55.00 | 53.51 | **55.87** | -1.49 | **+0.87** |
| **Average (9 configurations)** | — | — | — | — | — | **-0.59** | **+1.55** |

### Key Findings
- **Model-generated skills are helpful on average but carry substantial negative transfer risk**: Across all 150 experimental cells, 75% exhibit positive gains, while 25% suffer from performance degradation ($\Delta < 0$). Negative transfer rates vary drastically across task domains: SpreadsheetBench and SWE-bench-Verified exhibit low negative transfer rates (13%), whereas ALFWorld is particularly brittle (47% negative transfer).
- **Execution capability does not imply extraction capability**: Strong base task performance does not directly translate into high Extraction Efficacy (EE). For example, on SpreadsheetBench, the lightweight Gemini-3.1-Flash-Lite achieves the highest extraction score ($\mathrm{EE} = +5.86$), whereas GPT-5.4 ranks lowest ($\mathrm{EE} = +1.67$) despite having the highest base task score. Extraction is a distinct capability centered on distilling cross-sample structural failure causes.
- **Textual plausibility does not predict downstream utility**: Surface quality (structure, tone, fluency) does not correlate with task utility. Rewriting skills into ordered lists, checklists, bullet points, or prose yields no statistically significant performance difference (Friedman test $p > 0.34$). In unguided pairwise LLM judgments, models select the more fluent but lower-performing skill 84.2% of the time on large-delta pairs ($\delta \ge 5\%$).
- **Successes provide the scaffold, failures provide the boundaries**: Experience pool ablation reveals that all-failure pools consistently perform worst across all domains. However, in interactive environments like ALFWorld, failure trajectories expose dead-end actions and prerequisite failures, making mixed success-failure pools optimal.

## Highlights & Insights
- **Bidirectional EE/TE decomposition**: Separating extraction efficacy from target evolvability provides an empirical lens to assess knowledge distillation in agent systems, proving that skill extraction is not simply a byproduct of model size or reasoning benchmark scores.
- **Debunking the "fluent prompt" fallacy**: Demonstrating that high-level procedural advice (e.g., "modularize code", "verify contracts") offers minimal actionable guidance and can even degrade agent reasoning, whereas domain-specific failure constraints (e.g., "reverse iteration during row deletion") are responsible for genuine performance gains.
- **Drop-in meta-skill prior**: Operationalizing the three validated dimensions into a lightweight generation-time prior delivers universal improvements across all evaluated domains without changing the underlying extraction pipeline or requiring model fine-tuning.

## Limitations & Future Work
- **Single-skill single-turn injection boundary**: To cleanly isolate causal mechanisms without retrieval confounds, the study focuses on a single domain-level skill per target, leaving multi-skill dynamic retrieval, composition, and inter-skill conflict resolution for future investigation.
- **Absence of continuous multi-round evolution**: The experiments examine a single-step offline distillation and consumption loop; studying multi-step closed-loop evolution where consumption generates new trajectories for iterative re-distillation remains an open area.
- **Safety and failure shortcut propagation**: If an experience pool contains spurious correlations or unsafe environment shortcuts that accidentally succeeded, automated extraction may codify these patterns into persistent skills, necessitating rigorous safety auditing in large-scale deployments.

## Related Work & Insights
- **vs. Trace2Skill [9] / AutoRefine [4]**: While prior methods proposed specific multi-agent or prompt-based distillation architectures, this paper strips away pipeline engineering to rigorously isolate model-intrinsic extraction efficacy, cross-model transferability, and negative transfer mechanisms.
- **vs. SkillsBench [11] / SWE-Skills-Bench [12]**: Existing benchmarks focus exclusively on the consumption stage using pre-existing or human-curated skills; this paper closes the loop by examining the end-to-end lifecycle from raw trajectory generation to consumption.
- **vs. SkillCraft [14]**: SkillCraft evaluates extraction restricted to Python executable function tools on narrow synthetic tasks; this work establishes a broad evaluation across natural language procedural skills in heterogeneous embodied, software, and search domains.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First end-to-end systematic study examining the complete lifecycle of model-generated agent skills, establishing the foundational EE/TE metrics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-model evaluation across 5 domains, 6 target models, and 5 extractors, supported by rigorous behavioral and ablation analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression connecting the empirical discovery of plausibility inversion to actionable meta-skill interventions.
- Value: ⭐⭐⭐⭐⭐ Provides critical practical guidelines and diagnostic tools for building reliable, self-evolving LLM agent architectures in production.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[ICML 2026\] A Systematic Study of Behavioral Cloning for Scientific Data Annotation](../../ICML2026/llm_agent/a_systematic_study_of_behavioral_cloning_for_scientific_data_annotation.md)
- [\[ICML 2026\] Skill-Pro: Learning Reusable Skills from Experience via Non-Parametric PPO for LLM Agents](../../ICML2026/llm_agent/skill-pro_learning_reusable_skills_from_experience_via_non-parametric_ppo_for_ll.md)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)

</div>

<!-- RELATED:END -->
