---
title: >-
  [Paper Note] MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling
description: >-
  [ICLR 2027][LLM Agent][Meta Experience Learning] MetaExp scales verifiable Shared-Tool and Shared-Workflow task families to fine-tune agents for transferable cold-start skill acquisition and reuse, gaining +8.5 on SpreadsheetBench, +2.3 peak on APEX-Agents, and +14.8 on AutomationBench with frozen parameters.
tags:
  - ICLR 2027
  - LLM Agent
  - Meta Experience Learning
  - Self-Evolving Agents
  - Agent Skills
date: 2026-12-19
content_hash: b2523f38bbcbe88c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en/) for clean math rendering, diagrams, and cross-venue search.

# MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling

**Conference**: ICLR 2027  
**arXiv**: [2610.21492](https://arxiv.org/abs/2610.21492)  
**OpenReview**: [https://openreview.net/forum?id=ZJIqqHVTnE](https://openreview.net/forum?id=ZJIqqHVTnE)  
**Area**: LLM Agent  
**Keywords**: experience learning, self-evolving agents, cross-task environment scaling, agent skills, test-time adaptation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en/](https://en.papernotes.org/ICLR2027/llm_agent/metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en/)  

## TL;DR
MetaExp constructs verifiable Shared-Tool and Shared-Workflow cross-task families and collects sequential execution-and-reflection trajectories to fine-tune an LLM agent, enabling frozen-parameter models to self-improve from an empty skill bank on unseen task distributions (+8.5 on SpreadsheetBench, +2.3 peak on APEX-Agents, and +14.8 on AutomationBench).

## Background & Motivation
Large language model (LLM) agents can already invoke tools in interactive environments to solve long-horizon tasks and react to execution feedback, yet most remain episodic: completing one task does not make the next task easier, and hard-won interaction lessons vanish once an episode ends. Experience-driven self-evolution aims to externalize past trajectories and feedback into persistent artifacts such as structured Agent Skills. However, storing experience is not the same as learning from it—an agent must diagnose what caused an outcome, abstract knowledge that remains valid across tasks, maintain the experience bank over time, and invoke the right skills in future episodes.

Prior work tackles this challenge from two directions, both hitting a core bottleneck. System-level methods (e.g., Reflexion, ExpeL, EvoSkill, SkillGrad, Trace2Skill) freeze the backbone and optimize external extraction, revision, retrieval, or validation scaffolds, leaving experience quality bound by the pretrained model's own diagnostic and abstraction capacity—strong task solvers can even degrade as test-time experience accumulates. Model-level methods (e.g., EvolveR, SkillRL, Skill0) update parameters to improve experience acquisition or skill-conditioned execution, but typically train and evaluate on the same or closely related distributions, making it hard to disentangle general experience-learning ability from domain-specific adaptation. In realistic deployment, an agent encountering a new task distribution has neither a curated skill library nor target-domain retraining, and must improve incrementally from an empty bank with frozen weights.

Training such transferable meta experience learning requires supervision beyond isolated task trajectories, which teach in-episode problem solving without revealing which interaction lessons generalize to future tasks. **Core idea: scale verifiable cross-task families under the principle of transfer without direct solution reuse—pairing Shared-Tool families (fixed black-box tools) and Shared-Workflow families (fixed latent multi-step procedures)—collect sequential execution and feedback-driven reflection trajectories from a teacher starting from an empty skill bank, and fine-tune the model so that acquiring, updating, and reusing external experience becomes a transferable model capability.**

## Method

### Overall Architecture
MetaExp formalizes evaluation as Cold-Start Sequential Evolution (SeqEvo): after a single general training stage, model parameters stay frozen and the agent enters each unseen task distribution with an empty skill bank $B_0=\varnothing$. It processes $K$ adaptation tasks one by one—executing each task conditioned on the current file-based skill bank, receiving an outcome score and task-level feedback, and updating the bank—and is then evaluated with a frozen bank on a disjoint target set, using $\Delta(k;\theta)=S(k;\theta)-S(0;\theta)$ to separate experience-driven gains from zero-experience solving ability.

To generate cross-episode supervision, MetaExp builds two complementary cross-task family types from heterogeneous seeds, validates them in executable sandboxes, runs a teacher model through difficulty-ordered family sequences interleaved with cross-family distractors, and fine-tunes the base model on filtered trajectories using an assistant-token loss (discarding all training-time skill banks afterward so only the learned experience-learning behavior carries over).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Heterogeneous Seeds<br/>Corpora / Task Examples / Tool Schemas"] --> B["Cross-Task Family Design<br/>Shared-Tool + Shared-Workflow"]
    B --> C["Verifiable Family Scaling<br/>Scaffolding → Instantiation → Propose-Solve-Confirm"]
    C --> D["Sequential Experience Trajectory Collection<br/>Increasing Difficulty + Cross-Family Interleaving<br/>Execute → Verify/Feedback → Reflect & Update Bank"]
    D -->|Filter valid trajectories & skill artifacts| E["Meta-Experience Supervised Fine-Tuning<br/>Assistant-token loss; discard training banks"]
    E --> F["Cold-Start Sequential Evolution (SeqEvo)<br/>Frozen weights + empty initial skill bank"]
```

### Key Designs

**1. Cross-Task Family Design: Complementary structures for transfer without direct solution reuse**

Isolated tasks do not indicate which lessons remain useful later, whereas overly similar tasks let an agent copy prior solutions verbatim instead of abstracting reusable rules. MetaExp defines each task family around a shared reusable factor while independently varying task-specific realizations across members, instantiating this principle in two complementary ways.

Shared-Tool families keep a black-box tool library and its documentation fixed across all family members while varying task data and requests, eliciting concrete **operational experience** about tool semantics, argument conventions, and composition. Shared-Workflow families instead preserve a hidden multi-step procedure while changing the domain, APIs and documentation, data, and task prompt across members, eliciting abstract **procedural experience** that transfers across changing tools and domains. Together, they supervise reusable structure at both concrete operational and abstract procedural levels.

**2. Verifiable Family Scaling: Three-stage automated synthesis of executable sandbox environments**

Manually authoring thousands of correlated interactive environments is impractical, so MetaExp automates scaling from three heterogeneous seed pools: pretraining-style corpus passages across 28 domains for semantic context, task examples for procedural prototypes, and tool schemas for executable affordances. In the family scaffolding stage, the shared factor is constructed once per family—generating and validating an executable tool library with documentation for Shared-Tool, or abstracting a domain-independent latent workflow for Shared-Workflow.

In environment instantiation, five family members are generated per family by varying task-specific realizations, data scale, output structure, and difficulty. Finally, task-and-verifier synthesis runs a propose-solve-confirm loop: the generator explores the instantiated tools and data, proposes a task with a reference solution and executable checks, and reruns the full package in a clean sandbox, retaining it only if the reference solution passes verification. Validation is strictly asymmetric—reference solutions, verifiers, and latent workflows are never exposed to the solver.

**3. Sequential Experience Trajectory Collection: Jointly supervising execution and reflection with cross-family distractors**

Across 1,000 validated families (500 Shared-Tool and 500 Shared-Workflow, 5 tasks each), MetaExp orders each family's members by increasing difficulty and assigns them sequentially to a teacher model (GLM-5.2) starting from an empty bank. To discourage indiscriminate skill usage, each sequence interleaves a small fraction of tasks sampled from other families, injecting potentially irrelevant skills into the bank so the model learns selective reuse.

Each task runs in a fresh Linux sandbox with the current skill bank mounted. After the teacher solves the task and invokes `task_done`, the task-specific verifier runs and an LLM judge reviews failed rubric items to correct false negatives, returning a final score and detailed failure feedback. A fixed reflection prompt injects this feedback into the same session so the teacher can create, revise, or delete `SKILL.md` entries before carrying the updated bank forward. Filtering keeps only trajectories with coherent execution, evaluation, and reflection, verified completion, and valid skill artifacts, yielding 4,956 trajectories.

**4. Meta-Experience Supervised Fine-Tuning: Single-stage assistant-token objective decoupling capability from specific banks**

Every retained trajectory supervises both sides of the loop: execution-stage turns teach experience-conditioned task solving, and reflection-stage turns teach feedback-driven experience consolidation. MetaExp fine-tunes the base model over both stages using standard cross-entropy restricted to assistant-generated tokens, masking out system messages, user prompts, and environment observations:

$$\mathcal{L}_{\mathrm{ME}}(\theta)=-\sum_{x\in\mathcal{D}_{\mathrm{ME}}}\sum_{t\in\mathcal{A}(x)}\log p_{\theta}(x_{t}\mid x_{<t})$$

As discussed in Appendix C, although the synthesized environments support reinforcement learning, experience updates have delayed cross-episode utility—whether a skill edit helps only becomes observable on later tasks, creating hard credit assignment and expensive multi-task rollouts. Rejection sampling with executable verification followed by supervised fine-tuning therefore provides a practical, low-cost bootstrap. All training-time skill banks are discarded after fine-tuning so downstream cold-start adaptation relies solely on the learned parameters.

### Loss & Training
- **Backbone & Teacher**: GLM-5.2 serves as the teacher under a standardized agent harness; Qwen3.5-122B-A10B is the fine-tuned base model.
- **Training Setup**: 4,956 filtered trajectories, 2 epochs, 256K context window, assistant-token cross-entropy loss only.
- **SeqEvo Evaluation Protocol**: Strictly disjoint adaptation and evaluation splits, repeated across 3 independently randomized adaptation orders; each adaptation task is seen once with up to 3 reflection retries (falling back to the latest verified bank if all fail). Bank capacity is capped at 10 skills on SpreadsheetBench, 5 per domain on APEX-Agents, and 10 per domain on AutomationBench.

## Key Experimental Results

### Main Results
Cold-start sequential evolution results across SpreadsheetBench (40 adaptation / 350 test), APEX-Agents (3 domains, 40 adaptation / 120 test each), and AutomationBench (6 domains, 20 adaptation / 80 test each).

| Benchmark | Model | Protocol | $k=0$ (%) | Final $k$ (%) | Gain $\Delta$ | Note |
|-----------|-------|----------|-----------|---------------|---------------|------|
| SpreadsheetBench | GLM-5.2 | SeqEvo | 88.3±1.2 | 89.4±0.4 ($k=40$) | +1.1 | Peaks at 89.6 (+1.3) at $k=20$; turns +2.7 |
| SpreadsheetBench | Qwen3.6-Plus | SeqEvo | 76.0±0.9 | 74.3±3.1 ($k=40$) | -1.7 | Degrades as experience accumulates |
| SpreadsheetBench | Qwen3.5-122B-A10B | SeqEvo | 68.9±1.8 | 66.7±1.3 ($k=40$) | -2.2 | Matched backbone degrades under SeqEvo |
| SpreadsheetBench | **MetaExp-Qwen3.5-122B-A10B** | SeqEvo | 65.0±2.2 | **73.5±3.4** ($k=40$) | **+8.5** | Reaches +7.9 by $k=10$; turns only +0.5 |
| SpreadsheetBench | **Strict-OOD MetaExp** | SeqEvo | 62.7±1.4 | **72.0±0.8** ($k=40$) | **+9.3** | Related domains excluded; +9.8 at $k=20$ |
| SpreadsheetBench | GPT-5.4 (SkillGrad) | SkillGrad | 62.5 | 71.1±1.7 ($k=40$) | +8.6 | Reported under original protocol, not SeqEvo |
| APEX-Agents | **MetaExp-Qwen3.5-122B-A10B** | SeqEvo | 12.2±1.7 | **14.0±1.4** ($k=40$) | **+1.8** | Peaks at 14.5 (+2.3) at $k=20$; law +2.8, consulting +5.0, IB -2.5 |
| AutomationBench | **MetaExp-Qwen3.5-122B-A10B** | SeqEvo | 14.5±0.9 | **29.3±3.3** ($k=20$) | **+14.8** | ~2x gain of matched backbone; finance +32.9 |

On SkillsBench-v1.1 (87 expert tasks across 11 domains with fixed curated skills), MetaExp-Qwen3.5-122B-A10B improves average score from 33.3% to **41.4% (+8.1)** and pass rate from 47.1% to **62.1% (+15.0)** over the matched backbone, confirming better execution-time utilization of external experience as well.

### Ablation Study
Training separate models from the same base checkpoint on Shared-Tool or Shared-Workflow trajectories alone versus Full MetaExp (mean ± population std over 3 seeds; $\Delta = S_{\mathrm{final}} - S_{\mathrm{initial}}$).

| Config | SpreadsheetBench Success (%) | APEX-Agents Success (%) | AutomationBench Success (%) | AutomationBench Turns |
|--------|------------------------------|-------------------------|-----------------------------|-----------------------|
| Shared-Tool Only | 62.7 → 72.4 (+9.7) | 13.2 → 12.7 (-0.5) | 7.2 → 14.8 (+7.6) | 43.0 → 44.5 (+1.5) |
| Shared-Workflow Only | 63.6 → 69.7 (+6.1) | 12.2 → 12.6 (+0.4) | 8.5 → 15.6 (+7.1) | 45.7 → 43.3 (-2.4) |
| **Full MetaExp** | **65.0 → 73.5 (+8.5)** | **12.2 → 14.0 (+1.8)** | **14.5 → 29.3 (+14.8)** | **49.4 → 42.4 (-7.0)** |

### Key Findings
- **Strong task solving does not imply strong experience learning**: Untrained Qwen3.5-122B-A10B and Qwen3.6-Plus start higher on SpreadsheetBench (68.9 / 76.0) but degrade under SeqEvo (-2.2 / -1.7), and even the strongest solver GLM-5.2 gains only +1.1, showing that zero-shot capability does not automatically yield effective experience acquisition and reuse.
- **Shared-Tool and Shared-Workflow provide complementary supervision**: Shared-Tool drives the largest gain on tool-centric SpreadsheetBench (+9.7) but slightly hurts APEX-Agents (-0.5), whereas Shared-Workflow consistently trims long-horizon turns (-2.6 on APEX-Agents, -2.4 on AutomationBench). Combining both produces super-additive gains on AutomationBench (+14.8 with -7.0 turns).
- **Transfer persists under strict domain exclusion**: Removing Software Engineering & Programming, Finance & Business, and IT Software & Web Services via strict-prefix filtering (leaving 3,634 trajectories) still yields +9.8 at $k=20$ and +9.3 at $k=40$ on SpreadsheetBench, ruling out simple domain-knowledge leakage.
- **Behavioral analysis confirms changes on both sides of the loop**: On SpreadsheetBench, MetaExp maintains fewer skills (14 vs. 30 pooled at $k=40$) yet invokes them on 79.6% of tasks (vs. 14.1% for baseline) and as the first tool on 67.1% (vs. 4.8%). Paired against empty-bank runs, skill-invoked trajectories gain +9.5 points for MetaExp while dropping 4.2 points for the baseline. MetaExp's skills are also longer and better consolidated (2,225 vs. 989 tokens/skill), with nearly 4x more failure-diagnostic terms (5.42 vs. 1.42 per 1K tokens), more verification terms, and zero opaque instance IDs (0.00 vs. 2.26).

## Highlights & Insights
- **Cross-task families as the right supervision unit for experience learning**: Operationalizing "transfer without direct solution reuse" via Shared-Tool and Shared-Workflow families cleanly explains why standard isolated-task SFT teaches problem solving without teaching experience abstraction.
- **Clean disentanglement of zero-experience and evolution performance**: The SeqEvo protocol—frozen weights, empty initial bank, single-pass adaptation, disjoint test set, reporting both $S(0)$ and $\Delta(k)$—gives a rigorous yardstick for non-parametric post-deployment self-improvement.
- **Shift from local recipes to diagnostic-and-verification playbooks**: Behavioral inspection reveals that MetaExp spontaneously consolidates feedback into symptom-cause-repair-verification taxonomies rather than brittle task-local scripts, an organization pattern directly transferable to code debugging, DevOps triage, and scientific experimentation agents.

## Limitations & Future Work
- **Slight drop in zero-experience baseline**: MetaExp starts lower than its base model on SpreadsheetBench at $k=0$ (65.0% vs. 68.9%, and 62.7% for Strict-OOD), though it overtakes the baseline by $k=5$; mixing general task-solving data or light regularization could mitigate this SFT drift.
- **Local verification does not guarantee positive downstream transfer**: Current filtering checks whether the current task succeeded rather than whether the resulting skill update helps future tasks, which can allow case-specific skills to overgeneralize (as seen in the -2.5 dip on APEX-Agents investment banking).
- **Toward downstream-utility filtering and cross-episode RL**: As noted in Appendix C, reserving held-out family members to filter updates by downstream utility $\Delta_i^{\mathrm{exp}}=S_{\mathrm{val}}(B_i)-S_{\mathrm{val}}(B_{i-1})$ and introducing cross-episode RL with credit assignment are natural next steps; evaluating across smaller and larger backbones beyond a single 122B MoE model also remains open.

## Related Work & Insights
- **vs EvoSkill / SkillGrad (system-level skill evolution)**: They keep the model frozen and rely on heavier external search or gradient-like optimization scaffolds with more verification rollouts; MetaExp internalizes experience diagnosis, consolidation, and invocation into model weights so a simple sequential reflection loop suffices, making the two approaches orthogonal and composable.
- **vs SkillRL / EvolveR / Skill0 (in-distribution model-level training)**: Prior parameter-trained experience methods largely train and evaluate on overlapping or closely related distributions, confounding domain knowledge with meta-capability; MetaExp establishes cross-domain transferability through synthetic cross-task families and Strict-OOD testing.
- **vs Connect the Dots (CoD)**: CoD similarly studies cross-domain experience generalization via cross-episode RL in controlled games and simulated science/engineering environments; MetaExp offers a lower-cost SFT bootstrap via verifiable cross-task family scaling and validates cold-start skill evolution on heterogeneous, work-oriented agent benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates transferable meta experience learning cleanly and introduces an elegant Shared-Tool / Shared-Workflow family-scaling paradigm for cross-episode supervision.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers three heterogeneous work-oriented benchmarks, SkillsBench, strict domain-excluded OOD, and rich behavioral diagnostics, though limited to one base model scale and no direct cross-episode RL comparison.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, clear notation, disciplined experimental reporting, and high-signal appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a scalable data-synthesis and training recipe for non-parametric post-deployment self-improvement, highly relevant to practical agent skill ecosystems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?](servelearnbench_how_well_can_agents_self-improve_from_serving_experience.md)
- [\[ICLR 2027\] My Fault: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning](my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem.md)
- [\[ICLR 2027\] AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?](agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks.md)
- [\[ICLR 2026\] Scaling Agent Learning via Experience Synthesis](../../ICLR2026/llm_agent/scaling_agent_learning_via_experience_synthesis.md)
- [\[ICLR 2027\] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline](clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable.md)

</div>

<!-- RELATED:END -->
