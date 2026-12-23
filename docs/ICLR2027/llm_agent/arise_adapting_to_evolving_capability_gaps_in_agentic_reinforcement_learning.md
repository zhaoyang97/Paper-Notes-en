---
title: >-
  [Paper Note] ARISE: Adapting to Evolving Capability Gaps in Agentic Reinforcement Learning
description: >-
  [ICLR 2027][LLM Agent][Agentic RL] ARISE co-evolves trajectory-level rubrics and paired skills alongside capability-based adaptive sampling, raising Qwen3.5-27B to 45.6% on SkillsBench v1.1 and 50.6% on Terminal-Bench v2.1.
tags:
  - ICLR 2027
  - LLM Agent
  - Agentic RL
  - Rubric Evolution
  - Skill-Guided Exploration
  - Adaptive Task Sampling
date: 2026-12-19
content_hash: 5c42fbed26244fac
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/arise_adapting_to_evolving_capability_gaps_in_agentic_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/arise_adapting_to_evolving_capability_gaps_in_agentic_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# ARISE: Adapting to Evolving Capability Gaps in Agentic Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2609.35532](https://arxiv.org/abs/2609.35532)  
**OpenReview**: [https://openreview.net/forum?id=ALHjqZW9ak](https://openreview.net/forum?id=ALHjqZW9ak)  
**Area**: LLM Agent  
**Keywords**: Agentic RL, Rubric Evolution, Skill-Guided Exploration, Adaptive Task Sampling, Long-Horizon Tool Use  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/arise_adapting_to_evolving_capability_gaps_in_agentic_reinforcement_learning/](https://en.papernotes.org/ICLR2027/llm_agent/arise_adapting_to_evolving_capability_gaps_in_agentic_reinforcement_learning/)  

## TL;DR
This paper introduces ARISE (Adaptive Rubric-Skill Co-Evolution), an agentic reinforcement learning framework that continuously extracts paired evaluative rubrics and actionable skills from rollout trajectories while adaptively sampling weak task-type-capability pairs, lifting Qwen3.5-27B to 45.6% (+22.2pp) on SkillsBench v1.1 and 50.6% (+9.0pp) on Terminal-Bench v2.1.

## Background & Motivation
Long-horizon tasks involving multi-step tool invocations and containerized environment interactions require LLM agents to coordinate planning, execution, verification, and debugging. While reinforcement learning refines these behaviors through interactive trial and error, outcome-only rewards and static supervision struggle to sustain capability growth. Fixing an intermediate mistake leaves the final task reward at zero whenever a later step still fails, masking genuine behavioral progress. Static rubric pools (such as RuscaRL) lose discriminative power once consistently satisfied and fail to capture newly emerging bottlenecks; even adaptive rubric methods such as OnlineRubrics and DR Tulu operate mainly at the final-response level, overlooking intermediate tool-use and environment-feedback dynamics.

Finer-grained evaluation alone also fails to break repeated failures. Under group-relative policy optimization (GRPO), a rollout group in which all trajectories fail—or all succeed—produces zero task advantage, wasting rollout budgets. Existing adaptive sampling approaches such as DAPO (post-rollout filtering) and VADE (online difficulty estimation) allocate experience solely from task-level success rates, which cannot distinguish which underlying capability is lacking: two tasks with identical pass rates may fail for completely different reasons (e.g., argument debugging vs. output-format verification). Meanwhile, skill-library approaches like SkillRL retrieve skills by semantic relevance rather than actual policy weakness, repeatedly injecting redundant guidance for already mastered behaviors.

The key insight is to close the loop between bottleneck discovery, targeted exploration, and task allocation: full-trajectory diagnostics expose evolving weaknesses, each gap is encoded as a paired rubric and natural-language skill, and live rubric pass rates govern both when skills are activated, refined, hidden, or retired and which task types are sampled next. **Core idea: ARISE couples evidence-driven rubric-skill co-evolution with capability-based adaptive task sampling and separately normalized advantage estimation, continually aligning behavioral feedback, exploration scaffolds, and training data with the policy's evolving capability gaps.**

## Method

### Overall Architecture
ARISE organizes agentic RL into a continuous closed loop. At each training step, a capability-based sampler mixes coverage-guided discovery with adaptive selection to choose a batch of tasks targeting current weaknesses across task types and five behavioral capabilities. The policy generates grouped rollouts with currently active skills injected into its system prompt; a fixed judge/reflection model then evaluates applicable rubrics on the full interaction traces and diagnoses uncovered gaps. Separately normalized task and rubric advantages drive asynchronous GRPO updates, while periodic pool updates add new rubric-skill pairs, activate, hide, or refine skills, retire mastered criteria, and refresh capability sampling priorities.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training Corpus (1,728 tasks)<br/>Predefined Task-Type Tags"] --> B["Capability-Based Adaptive Sampling<br/>Coverage Discovery + Beta Capability Priority"]
    B --> C["Online Rollout Generation (G=8)<br/>Inject Active Skills into System Prompt"]
    C --> D["Rubric-Skill Co-Evolution<br/>Full-Trace Judging + Periodic Add/Activate/Refine/Retire"]
    D --> E["Separated Advantage & Async Policy Optimization<br/>Length Regularization + Task/Rubric Advantage + GRPO"]
    D -->|Update capability evidence & active pool| B
    D -->|Activate / hide / refine skills| C
    E -->|Update policy weights| C
```

### Key Designs

**1. Capability-Based Adaptive Sampling: Allocating training budgets by task-type and behavioral capability gaps**

Outcome-only difficulty estimates conflate distinct capability bottlenecks, whereas per-instance statistics fragment behavioral evidence too thinly. Before training, ARISE uses an offline annotator (GLM-5.2) to assign each of the 1,728 tasks multi-label tags from an 82-type operational workflow taxonomy (67 types covered in the corpus) based on required operations rather than application domain, while every rubric is mapped to one of five behavioral capabilities: Understanding, Execution, Verification, Debugging, and Efficiency. After each rollout evaluation, the mean pass rate of applicable rubrics for a capability is decomposed into success and failure increments and accumulated per task-type tag and per individual rubric using two-scale version decay ($\gamma_{\mathrm{obs}} = 0.2$ upon new observations across policy versions, $\gamma_{\mathrm{unobs}} = 0.999$ while unobserved). Storing evidence at the rubric level allows retired rubrics to be cleanly excised without distorting retained statistics.

For each batch position, ARISE computes evaluation coverage $C_k$ over active rubrics, tasks, and capabilities, taking a discovery branch with probability $\rho_k = \max(\rho_{\min}, 1 - C_k)$ ($\rho_{\min} = 0.1$) that prioritizes under-evaluated tasks inversely to their prior evaluation attempts. Otherwise, it draws a Thompson-style pass-rate sample $\tilde{p}_{d,c} \sim \operatorname{Beta}(1 + S_{d,c}, 1 + F_{d,c})$ for each eligible task-type-capability pair $(d, c)$ and weights pairs by:

$$w_{d,c} = \tilde{p}_{d,c}(1 - \tilde{p}_{d,c})^2$$

This weighting peaks at intermediate-low pass rates (around $1/3$), avoiding both hopeless and already mastered pairs, while a per-pair quota ($b = 25\%$, i.e., at most 8 of 32 tasks per batch) prevents any single bottleneck from monopolizing training.

**2. Rubric-Skill Co-Evolution: Turning full-trajectory diagnostics into dynamic criteria and on-demand exploration scaffolds**

Static rubrics saturate once mastered, and evaluative feedback alone cannot pull a policy out of all-failure rollout groups. Starting from an empty pool, ARISE employs a frozen DeepSeek-V4-Flash model as both judge and reflection model. The judge inspects full interaction traces—agent reasoning, tool calls and arguments, tool outputs, and environment feedback—producing binary pass/fail verdicts for applicable rubrics alongside diagnostics of uncovered failure patterns. Every $\Delta_{\mathrm{pool}} = 10$ training steps, the reflection model reads up to 256 compressed diagnostic records and skill-use summaries from the last 10 steps (without per-rollout task reward labels) and compares them against the active pool to propose up to 8 new rubric-skill pairs (pool cap: 64 pairs). New skills start hidden so their paired rubrics first establish baseline pass rates $\hat{p}_i$.

Each pair's lifecycle is governed directly by its empirical rubric pass rate $\hat{p}_i$ over applicable trajectories. When $\hat{p}_i \le \eta_{\mathrm{low}} = 0.3$, a hidden skill is activated and injected into the system prompt for subsequent rollouts to jump-start exploration; if an already active skill still stalls at $\hat{p}_i \le 0.3$, the reflection model refines the skill text using recent failure evidence while keeping the rubric fixed. Once $\eta_{\mathrm{low}} < \hat{p}_i < \eta_{\mathrm{high}}$, active skills are hidden while their rubrics stay active, forcing the policy to internalize the behavior without prompt scaffolding. When $\hat{p}_i \ge \eta_{\mathrm{high}} = 0.9$, the pair is retired from the pool, freeing evaluation and prompt capacity for newly emerging gaps.

**3. Separated Advantage Normalization & Asynchronous Policy Optimization: Combining outcome and behavioral signals without scale bias**

Task outcomes and multiple rubric verdicts have incompatible scales and differing applicability subsets within a rollout group. Within each group of $G = 8$ trajectories for a task, ARISE first applies length regularization to positive task rewards whenever the group mixes positive and non-positive outcomes and the maximum generated length exceeds $L_{\mathrm{th}} = 16{,}384$ tokens, linearly boosting shorter successful trajectories ($\alpha = 0.5$). It then normalizes length-regularized task rewards across the full group to obtain $A_j^{\mathrm{task}}$, while normalizing each rubric's binary verdicts strictly over the trajectories to which that rubric applies to yield $A_{ij}^{\mathrm{rub}}$. Letting $\mathcal{I}$ be the set of rubrics with non-zero within-group variance, the combined trajectory advantage is:

$$A_j = (1 - \lambda) A_j^{\mathrm{task}} + \frac{\lambda}{|\mathcal{I}|} \sum_{i \in \mathcal{I}} A_{ij}^{\mathrm{rub}}$$

with $\lambda = 0.3$; trajectories lacking applicable feedback from $\mathcal{I}$ fall back to $A_j^{\mathrm{task}}$.

Policy updates run on the asynchronous AReaL 2.0 RL framework using a GRPO-style objective without a learned value function or reference-policy KL penalty. To handle policy staleness from asynchronous rollouts, model-generated tokens whose importance ratio $\omega_{j,u}(\theta)$ falls outside $(0.5, 5.0)$ are masked out rather than clipped, and dual clipping ($\kappa = 3$) caps negative-advantage updates. Loss is computed exclusively over model-generated tokens, keeping tool outputs and environment observations in context without direct gradient flow.

### A Worked Example
A concrete lifecycle from Appendix F illustrates how these components interact on a Verification criterion ("Tool-response inspection"). In a telemedicine accessibility task, a text-to-speech tool returned test-mode metadata instead of audio, yet the agent blindly wrote placeholder files. At step 40, the reflection model synthesized 5 failure cases and 1 contrasting case into a rubric (fail if placeholder artifacts are written when a tool response lacks the expected payload) and a paired skill (inspect tool responses for empty payloads or test-mode markers before writing output files), initialized with the skill hidden.

By step 50, the rubric's pass rate was only 25.7% (below $\eta_{\mathrm{low}} = 0.3$), automatically activating the skill in the system prompt to steer exploration. At step 60, pass rate climbed to 43.2% (into $(0.3, 0.9)$), so ARISE hid the skill while retaining the rubric to encourage internalization via behavioral advantage. By step 100, pass rate reached 97.2% (above $\eta_{\mathrm{high}} = 0.9$), retiring the pair from the active pool. Follow-up evaluations in Appendix G confirm that retired behaviors remain above 90% pass rate at steps 100 and 150 even with all ARISE-generated skills removed.

### Loss & Training
ARISE initializes from `Qwen3.5-27B` and trains for 150 steps on 1,728 containerized executable tasks (explicitly excluding SkillsBench, Terminal-Bench, and paraphrased variants) across 32 NVIDIA H800 GPUs for roughly two days. Training uses BF16 precision, a 131,072-token context window, $B = 32$ tasks per step, $G = 8$ rollouts per task (temperature 1.0, top-$p$ 1.0), and a learning rate of $2 \times 10^{-6}$ (40-step warmup, then constant). Crucially, all ARISE-evolved skills are withheld at evaluation time so gains reflect internalized policy weights. SkillsBench v1.1 (87 tasks) is evaluated with Kilo Code under the curated-skills setting, and Terminal-Bench v2.1 (89 tasks) switches harnesses to Terminus-2, with all in-house runs averaged over 3 independent attempts.

## Key Experimental Results

### Main Results
Table 1 reports official verifier pass rates (%) on SkillsBench v1.1 (across eight domains and overall) and Terminal-Bench v2.1 (TB v2.1). Domain codes: SE (Software Engineering), NS (Natural Science), OW (Office & White Collar), IP (Industrial & Physical Systems), FE (Finance & Economics), MR (Math & Formal Reasoning), CS (Cybersecurity), MC (Media & Content Production).

| Model | Category | SE | NS | OW | IP | FE | MR | CS | MC | SkillsBench Overall | TB v2.1 Overall |
|-------|----------|----|----|----|----|----|----|----|----|---------------------|-----------------|
| GPT-5.5 | Proprietary | 63.4 | 77.9 | 76.2 | 57.5 | 37.0 | 95.0 | 69.0 | 60.0 | 67.3 | 84.3 |
| Claude Opus-4.7 | Proprietary | 58.3 | 83.3 | 54.8 | 54.8 | 44.4 | 50.0 | 57.1 | 53.3 | 58.6 | 83.1 |
| GPT-5.4 Mini | Proprietary | 27.1 | 35.7 | 45.2 | 21.4 | 25.9 | 41.7 | 33.3 | 66.7 | 34.5 | 59.2 |
| DeepSeek-V4-Pro | Large Open | 37.5 | 73.8 | 52.4 | 42.9 | 29.6 | 66.7 | 42.9 | 80.0 | 51.3 | 64.8 |
| Qwen3.5-397B-A17B | Large Open | 16.7 | 45.2 | 38.1 | 31.0 | 22.2 | 37.5 | 23.8 | 20.0 | 30.3 | 51.3 |
| Qwen3.5-122B-A10B | Large Open | 18.8 | 40.5 | 23.8 | 16.7 | 22.2 | 33.3 | 19.0 | 13.3 | 24.1 | 47.6 |
| Qwen3.5-27B (Base) | Comparable | 14.6 | 40.5 | 26.2 | 23.8 | 18.5 | 29.2 | 14.3 | 6.7 | 23.4 | 41.6 |
| VADE | Comparable | 25.0 | 54.8 | 38.1 | 31.0 | 33.3 | **50.0** | 23.8 | 73.3 | 38.7 | 43.8 |
| OnlineRubrics | Comparable | 29.2 | **64.3** | 38.1 | 31.0 | 37.0 | 33.3 | **28.6** | 73.3 | 40.2 | 46.1 |
| RuscaRL | Comparable | 33.3 | 57.1 | 42.9 | 26.2 | **40.7** | 29.2 | 23.8 | 73.3 | 39.5 | 44.9 |
| **ARISE (Ours)** | **Comparable** | **41.7** | 59.5 | **52.4** | **38.1** | **40.7** | 33.3 | 23.8 | **80.0** | **45.6** | **50.6** |

### Ablation Study
Under matched initialization, data, and per-step rollout budgets, the paper compares five ablated variants in Figure 3(a) (plotted without exact numeric labels) and reports exact 3-run stability (Table 6) and end-to-end step timing (Table 11):

| Evaluation / Analysis | Model or Config | Metric / Observation | Note |
|-----------------------|-----------------|----------------------|------|
| 3-Run Stability (SkillsBench) | Qwen3.5-27B (Base) | 23.4 ± 1.3% (21.8 / 24.1 / 24.1) | Mean ± sample std across 3 runs |
| 3-Run Stability (SkillsBench) | VADE / OnlineRubrics / RuscaRL | 38.7 ± 2.4% / 40.2 ± 2.3% / 39.5 ± 4.4% | Highest single run among baselines is 42.5% |
| 3-Run Stability (SkillsBench) | **ARISE (Ours)** | **45.6 ± 0.7%** (46.0 / 44.8 / 46.0) | Lowest ARISE run beats every baseline's best run |
| Training Efficiency (32×H800) | Outcome-only RL vs. ARISE | 16.46 min/step vs. 17.14 min/step (+4.2%) | ARISE matches step-150 outcome-only RL by step 50 (~65% time savings) |
| Ablation: Frozen Rubrics | Full lifecycle pool fixed from step 0 | Clearly below full ARISE (Fig. 3(a)) | Static access to all criteria cannot replace dynamic turnover |
| Ablation: w/o Skill Injection | Rubric rewards kept, skills removed | Clearly below full ARISE (Fig. 3(a)) | Higher all-failure rollout group rates across all stages, largest gap early |
| Ablation: w/o Adaptive / w/ VADE | Uniform or outcome-based VADE sampler | Both below full ARISE (Fig. 3(a)) | VADE improves over uniform sampling but trails capability-based sampling |

### Key Findings
- **Outperforming much larger models and transferring across harnesses**: At 27B parameters, ARISE outperforms all comparable-scale RL baselines (+5.4pp over OnlineRubrics and +6.1pp over RuscaRL on SkillsBench), surpasses much larger MoE siblings Qwen3.5-122B-A10B (24.1%) and Qwen3.5-397B-A17B (30.3%) as well as GPT-5.4 Mini (34.5%), and transfers cleanly from Kilo Code to Terminus-2 on Terminal-Bench v2.1 (41.6% → 50.6%).
- **Genuine dynamic turnover rather than criteria accumulation**: Starting from an empty pool, ARISE introduces 36 rubrics and retires 21 over 150 steps, leaving 15 active. Fixing all 36 rubrics from the start (Frozen Rubrics / RuscaRL) underperforms dynamic replacement, showing that timely introduction and retirement keep supervision focused on active bottlenecks.
- **Emergent stage-dependent curriculum**: Adaptive sampling heatmaps (Figure 5) show early training focusing on Execution and Verification, then shifting toward Debugging and Efficiency in middle and late stages as foundational competence solidifies and new rubrics enter the pool.
- **3× sample efficiency with minimal wall-clock overhead**: Judging, reflection, and sampling add only 4.2% to average step time (16.46 → 17.14 min/step), yet ARISE reaches the step-150 SkillsBench pass rate of outcome-only RL by step 50 and continues climbing, yielding an estimated 65% reduction in wall-clock training time to reach equivalent performance.

## Highlights & Insights
- **1:1 rubric-skill pairing gated by empirical pass rates**: Rather than treating rubrics purely as rewards or retrieving skills by static semantic similarity, ARISE uses each rubric's pass rate as a unified controller for skill activation, refinement, hiding, and retirement—providing exploration scaffolding only when needed and withdrawing it early enough for weight internalization.
- **Factorizing adaptive sampling into Task Type × Behavioral Capability**: Mapping tasks to operational workflows and rubrics to five capabilities with $w_{d,c} = \tilde{p}_{d,c}(1 - \tilde{p}_{d,c})^2$ lets the sampler target specific behavioral deficits in specific workflows rather than opaque task difficulty; this recipe transfers naturally to software-repair and GUI-agent RL pipelines.
- **Outcome-blind rubric elicitation paired with separated advantage normalization**: Withholding per-trajectory task rewards from the reflection model prevents reward-hacking rubrics tied to superficial outcomes, while normalizing task rewards and each applicable rubric separately before 0.7:0.3 blending cleanly resolves scale mismatch and partial rubric applicability.

## Limitations & Future Work
- **Author-acknowledged limitations**: Experiments are restricted to a single base model (`Qwen3.5-27B`) and two containerized benchmarks (SkillsBench and Terminal-Bench), leaving scaling behavior across model sizes/architectures and broader agent environments unverified; additionally, rubric generation, refinement, and judging depend heavily on a fixed external model (`DeepSeek-V4-Flash`), whose biases can propagate into supervision.
- **Methodological and reporting limitations**: Capability sampling relies on an offline 82-type operational taxonomy annotated by GLM-5.2 and five fixed capability categories, which may require redesign for open-ended domains. Moreover, exact numerical values for the five ablation bars in Figure 3(a) and sensitivity analyses for key thresholds ($\lambda = 0.3$, $\eta_{\mathrm{low}} = 0.3$, $\eta_{\mathrm{high}} = 0.9$, $\Delta_{\mathrm{pool}} = 10$) are not reported.
- **Future directions**: Replacing the external teacher judge/reflector with self-judging or lightweight specialized verifiers, discovering task-type clusters online without a predefined taxonomy, and testing longer training horizons for potential forgetting or rubric oscillation.

## Related Work & Insights
- **vs. OnlineRubrics / DR Tulu**: Both evolve rubrics online, but evaluate primarily at the final-response level and miss intermediate tool-use progress; ARISE judges full interaction traces and couples rubric pass rates directly to skill scaffolding and adaptive task sampling.
- **vs. RuscaRL**: RuscaRL also dual-purposes rubrics as rewards and exploration scaffolds, but fixes the underlying rubric pool and decays guidance on a preset schedule; ARISE evolves criteria from an empty pool and triggers skill activation, refinement, and retirement from live pass rates, outperforming RuscaRL by 6.1pp on SkillsBench and 5.7pp on Terminal-Bench v2.1.
- **vs. SkillRL**: SkillRL maintains a hierarchical skill library retrieved by semantic relevance, which can keep injecting instructions for behaviors the policy has already mastered; ARISE activates skills strictly when rubric pass rates fall below 0.3, hides them once progress resumes, and withholds all evolved skills at test time.
- **vs. VADE / DAPO**: DAPO filters zero-variance rollout groups post hoc and VADE estimates task-level difficulty pre-rollout via Beta posteriors; ARISE adapts VADE's two-scale decay and Beta uncertainty model to the finer `(task type, capability)` granularity, achieving higher sample efficiency and final pass rates.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies dynamic rubric evolution, pass-rate-gated skill scaffolding, and capability-based adaptive sampling into a single closed-loop agentic RL framework.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong cross-harness evaluation, 3-run variance reporting, post-retirement retention checks, and step-time accounting, tempered by single-model validation (27B) and missing exact ablation numbers / hyperparameter sensitivity.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous notation and algorithm specification, and thorough appendices detailing length regularization, two-scale decay, prompts, and concrete rubric-skill lifecycles.
- Value: ⭐⭐⭐⭐⭐ Delivers ~3× sample efficiency and large cross-harness gains for only 4.2% extra per-step wall-clock cost, offering a highly practical recipe for long-horizon agent post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] My Fault: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning](my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem.md)
- [\[ICLR 2026\] AlphaAgentEvo: Evolution-Oriented Alpha Mining via Self-Evolving Agentic Reinforcement Learning](../../ICLR2026/llm_agent/alphaagentevo_evolution-oriented_alpha_mining_via_self-evolving_agentic_reinforc.md)
- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)
- [\[ICLR 2026\] MobileRL: Online Agentic Reinforcement Learning for Mobile GUI Agents](../../ICLR2026/llm_agent/mobilerl_online_agentic_reinforcement_learning_for_mobile_gui_agents.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)

</div>

<!-- RELATED:END -->
