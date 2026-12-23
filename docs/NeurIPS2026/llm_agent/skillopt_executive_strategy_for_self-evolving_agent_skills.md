---
title: >-
  [Paper Note] SkillOpt: Executive Strategy for Self-Evolving Agent Skills
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Agent][Agent Skills] SkillOpt frames external agent skill documents as trainable states and introduces a text-space optimizer with bounded edit budgets and validation gating.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Agent Skills
  - Text-Space Optimization
  - Self-Evolution
date: 2026-10-30
content_hash: 7fa61b24d38c4912
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills/) for clean math rendering, diagrams, and cross-venue search.

# SkillOpt: Executive Strategy for Self-Evolving Agent Skills

**Conference**: NeurIPS 2026  
**arXiv**: [2605.23904](https://arxiv.org/abs/2605.23904)  
**OpenReview**: [https://openreview.net/forum?id=bgUar0JP5t](https://openreview.net/forum?id=bgUar0JP5t)  
**Area**: LLM Agent  
**Keywords**: Agent Skills, Text-Space Optimizer, Domain Adaptation, Trajectory Reflection, Validation Gating  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills/](https://en.papernotes.org/NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills/)  

## TL;DR
SkillOpt treats the external skill document of a frozen agent as an optimizable state, proposes bounded edits from minibatch reflection, and accepts only versions that improve on a held-out selection split, achieving the best or tied-best result in all 52 measured model–benchmark–harness cells.

## Background & Motivation
A model that can solve a task may still pick the wrong evidence, skip a domain-specific check, or return an answer in a format the evaluator cannot use. These behaviors can often be described as procedures in natural language rather than learned through weight updates, an especially useful option when fine-tuning is unavailable. But a fix inspired by one failure may not generalize, and a wholesale rewrite may erase rules that already work.

Trace2Skill distills procedures from trajectories, while TextGrad and GEPA use textual feedback to optimize prompts. SkillOpt asks how a reusable skill document can improve incrementally on the basis of evidence. **The core idea is to let a frozen model generate behavioral evidence, have a separate optimizer role suggest a limited set of edits, and use different tasks to decide which version to keep.**

## Method

### Overall Architecture
SkillOpt takes an initial skill, a fixed target model and harness, and a partitioned set of tasks. The target model produces scored training trajectories with its current skill, which the optimizer turns into candidate skill text through minibatch reflection and bounded text updates. The selection gate changes the current version only when the score improves. At epoch boundaries, slow updates and optimizer memory consolidate evidence across rounds: a slow update must pass the same gate, whereas optimizer memory is not shown to the target. At deployment only the selected skill enters the target context; the optimization loop is no longer run.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training tasks and current skill"] --> B["Frozen model collects trajectories"]
    B --> C["Minibatch reflection"]
    C --> D["Bounded text updates"]
    D --> E{"Selection gate"}
    E -->|Update current version if improved| A
    E -.->|Record rejection otherwise| C
    E -->|At epoch end| F["Slow updates and optimizer memory"]
    F -->|Slow-update candidate| E
    F -.->|Optimizer guidance only| C
    E -->|Export best skill when training ends| G["Deployment: skill text and frozen model"]
```

### Key Designs

**1. Minibatch reflection: Find recurring patterns in successes and failures**

Each training run returns a trajectory and a task score between $0$ and $1$. A single trajectory makes it hard to distinguish a fluke from a recurring problem. The target model first runs a batch with the same skill; the optimizer groups successes and failures into separate reflection minibatches, looking for recurring defects in failures and procedures worth preserving in successes. Proposals are merged within each group before a final merge prioritizes systematic corrections and filters duplicate, contradictory, or instance-specific suggestions. An update can also aggregate several rollout batches rather than edit after every batch.

**2. Bounded text updates: Control how many edits can enter a step**

The textual learning rate $L_t$ is the maximum number of edits selected at step $t$, not a gradient step size or a direct cap on changed tokens. The optimizer ranks the merged proposals and selects only those within budget. The default patch mode makes local additions, removals, and replacements to preserve existing procedures; an alternative rewrites the skill from a bounded set of suggestions, so limiting proposal count does not bound semantic change in every mode. The default cosine schedule allows more edits early and fewer later; constant, linear, and autonomous schedules are also supported.

**3. Selection gate: Separate plausible suggestions from measured improvement**

The same frozen model, harness, and scorer evaluate candidates on the held-out selection split. A candidate must strictly improve the current version's mean score; ties are rejected, and an identical previously scored text can reuse a cached result. Rejected edits, associated failure patterns, and score changes are retained in an epoch-local buffer for later reflection and cleared at the next epoch. The feedback concerns the whole candidate update, not a causal diagnosis of any single edit within it.

**4. Slow updates and optimizer memory: Separate task procedures from lessons about editing**

Starting at the end of epoch 2, the slow update compares the previous and current epoch's skills on the same sampled training tasks. Paired outcomes distinguish improvements, regressions, persistent failures, and stable successes. The optimizer summarizes durable procedures in a protected region that ordinary step-level patches cannot overwrite, and the resulting candidate still goes through the selection gate. Optimizer memory serves a different audience: it records which editing patterns to carry forward into future reflection, merging, and ranking, and is not part of the deployed skill.

### A Worked Example
In the SpreadsheetBench case in §4.5, the initial skill already covered generic spreadsheet operations but did not fully account for the result format the scorer reads. The refined skill added constraints on workbook structure, cell results, and post-save checks: for instance, a formula that depends on recalculation and the static value read by the scorer are not necessarily equivalent. This representative run improved from 40.4 to 78.9 on held-out test tasks. It is not Table 1's 41.8→80.7 comparison, and no per-patch validation scores are given to attribute the improvement to any individual rule.

### Loss & Training
Equations (1)–(3) define a selection objective, not a differentiable loss. The training split supplies evidence for proposals. Let $r_x(s)$ denote the score of skill $s$ on task $x$; its mean on the selection split $D_{\mathrm{sel}}$ is:

$$
\widehat R_{\mathrm{sel}}(s)=\frac{1}{|D_{\mathrm{sel}}|}\sum_{x\in D_{\mathrm{sel}}} r_x(s).
$$

The gate uses this score to select the best among the initial skill and evaluated candidates; the final result is reported on the separate test split. What follows directly from the rule is that recorded accepted scores increase strictly. It does not prove that the search finds a global optimum or that test scores or real-world performance improve at each step. “Learning rate” and “momentum” are design analogies, not convergence theorems.

The default run uses 4 epochs, 40 tasks per rollout batch, reflection minibatches of 8, an initial edit budget of 4 with cosine decay down to 2, and 20 paired tasks for slow updates. Some benchmarks adjust these settings to fit their training pools and execution modes.

## Key Experimental Results

### Main Results
Table 1 covers 7 target models, 6 benchmarks, and 3 execution modes, but not all combinations: direct chat accounts for 42 cells, and each tool-backed harness covers 5 benchmarks with GPT-5.5. ALFWorld, which requires persistent embodied interaction, is not evaluated in those two harnesses. The table below excerpts GPT-5.5 test scores as percentages using each benchmark's native evaluator; average gains are percentage points over no skill in the same harness. Dataset-backed runs use deterministic splits (seed 42), with selection reserved for choosing skills and test reserved for reporting.

| Configuration | Execution mode | SearchQA | Spreadsheet | OfficeQA | DocVQA | LiveMath | ALFWorld | Average gain |
|---|---|---|---|---|---|---|---|---|
| No skill | Direct Chat | 77.7 | 41.8 | 33.1 | 78.8 | 37.6 | 83.6 | Baseline (58.8) |
| Human skill | Direct Chat | 81.8 | 72.9 | 66.9 | 90.1 | 38.4 | 91.8 | +14.9 |
| LLM skill | Direct Chat | 80.9 | 43.2 | 51.7 | 89.6 | 40.0 | 93.3 | +7.7 |
| Trace2Skill | Direct Chat | 82.4 | 49.6 | 65.7 | 90.6 | 52.0 | 87.3 | +12.5 |
| TextGrad | Direct Chat | 81.4 | 41.1 | 42.0 | 87.2 | 49.2 | 82.8 | +5.2 |
| GEPA | Direct Chat | 84.8 | 73.6 | 63.9 | 89.1 | 43.2 | 85.8 | +14.6 |
| **SkillOpt** | Direct Chat | **87.3** | **80.7** | **72.1** | **91.2** | **66.9** | **95.5** | **+23.5 (82.3)** |
| No skill | Codex Harness | 81.8 | 27.5 | 38.3 | 87.2 | 35.2 | – | Baseline (54.0) |
| EvoSkill | Codex Harness | 61.4 | 67.5 | 42.4 | 89.3 | 63.2 | – | +10.8 |
| **SkillOpt** | Codex Harness | **87.3** | **85.0** | **51.1** | **92.2** | **78.4** | – | **+24.8 (78.8)** |
| No skill | Claude Code | 81.9 | 22.1 | 57.6 | 86.6 | 40.8 | – | Baseline (57.8) |
| EvoSkill | Claude Code | 84.0 | 75.0 | 70.3 | 87.2 | 52.0 | – | +15.9 |
| **SkillOpt** | Claude Code | **85.9** | **80.4** | **71.5** | **90.1** | **56.5** | – | **+19.1 (76.9)** |

Average gains are computed from the displayed scores and rounded. Picking the strongest available baseline separately for each direct-chat benchmark yields 76.9 on average, 5.4 percentage points below SkillOpt. The average gains over EvoSkill in Codex and Claude Code are 14.0 and 3.2 percentage points, respectively. These are within-harness comparisons, not a ranking of the harnesses themselves.

### Ablation Study
Table 3 uses GPT-5.5 as both target and optimizer. These are held-out test scores (%) under the ablation protocol; its default row is not the headline result from Table 1.

| Configuration | SearchQA | SpreadsheetBench | LiveMath | Note |
|---|---|---|---|---|
| **Full default (initial $L_t=4$)** | **87.1** | **77.5** | **61.3** | Default cosine schedule |
| Dynamic learning rate | 85.8 | 71.8 | 54.0 | Table 3's dynamic lr variant |
| No edit budget | 84.6 | 75.7 | 57.3 | Table 3's without lr variant |
| No rejected-edit buffer | 85.5 | 72.9 | 58.9 | Drops of 1.6, 4.6, and 2.4 percentage points |
| No optimizer memory only | 85.1 | 75.7 | 58.1 | Keeps slow updates |
| No optimizer memory or slow updates | 86.3 | 55.0 | 59.7 | SpreadsheetBench drops by 22.5 percentage points |

### Key Findings
- **The ablations do not isolate every component.** Table 3 has no row that switches off only slow updates and no gate-off control. Relative to removing optimizer memory alone, also removing slow updates hurts SpreadsheetBench further, while SearchQA and LiveMath recover some ground but remain below the default. In Table 2(e), the constant schedule scores 80.7 on SpreadsheetBench versus 77.5 for default cosine. The Table 2(a) caption gives a 4:1:5 split for the training-size sweep, but Appendix C says 2:1:7, so the exact split for that sweep is unresolved.
- **Transfer depends on direction and reference.** In Table 4, the Codex→Claude Code SpreadsheetBench skill scores 81.8, up 59.7 percentage points from the target harness's no-skill score of 22.1 and slightly above the skill trained directly there (80.4). In the reverse direction, 27.5→71.1 improves over no skill but falls short of 85.0 from direct training in Codex. OlympiadBench→Omni-MATH yields 56.6→60.3 on GPT-5.4 and smaller positive gains on the other two models. Table 5 finds larger gains with the stronger optimizer in 4 matched cells; this is not a guarantee for all models.
- **A short deployed skill does not imply cheap training.** Across the six GPT-5.5 target/optimizer case studies in Table 6, final skills contain 379–1,995 tokens, with 1–4 accepted bounded updates per run (median 2.5); an update can contain multiple edits. The SpreadsheetBench skill grows from 224 to 1,995 tokens and takes 21.4M training tokens. Table 6's cost per point cannot always be reconstructed using Table 1's no-skill gains: for example, OfficeQA's 20.8M tokens divided by Table 1's 39.0-point gain does not yield Table 6's 1.1M tokens per point. Do not mix these figures.

## Highlights & Insights
- **Make the skill a separately verifiable adaptation state.** Different procedures can be tested with the same frozen model and task protocol, rather than selected on how persuasive the revised text sounds.
- **Reject the candidate without losing the evidence.** The buffer makes failed proposals useful during training without adding them to the deployed text. Deployment needs no optimizer calls, but adding a skill to the input does not guarantee unchanged inference token use or latency.

## Limitations & Future Work
- **Dependence on reliable scoring.** Reusing a selection split invites adaptation to that split, and noisy scores may alter acceptance decisions. The checkpoint trends in §4.2 provide limited empirical support, not a guarantee against overfitting; open-ended tasks would need trustworthy human or model judging.
- **One skill cannot cover arbitrarily heterogeneous tasks.** The paper tests transfer in selected directions across models, harnesses, and nearby benchmarks, so farther shifts require fresh evaluation. The authors propose skill libraries, preference-based gates, and distillation into weights as future work.

## Related Work & Insights
- **vs TextGrad / GEPA**: Both use reflection to optimize prompts. In this comparison, SkillOpt instead updates a persistent skill document and applies an explicit budget to each text update.
- **vs Trace2Skill / EvoSkill**: Trace2Skill derives skills from trajectories and the paper's baseline does not use SkillOpt's iterative selection gate. EvoSkill also evolves skills using failure analysis, but does not use this edit budget or rejection buffer. The benchmark comparison does not isolate the contribution of any one mechanism.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a rigorous, deep-learning-inspired text-space optimizer for agent procedural skills.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Sweeps 7 foundation models, 6 benchmarks, and 3 execution harnesses across 52 test scenarios with extensive transfer and ablation studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, elegant mapping between continuous optimization concepts and discrete text operations, and crisp empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately practical, weight-free domain-adaptation paradigm for production agent deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks](skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[NeurIPS 2026\] SePO: Self-Evolving Prompt Agent for System Prompt Optimization](sepo_self_evolving_prompt_agent_for_system_prompt_optimization.md)

</div>

<!-- RELATED:END -->
