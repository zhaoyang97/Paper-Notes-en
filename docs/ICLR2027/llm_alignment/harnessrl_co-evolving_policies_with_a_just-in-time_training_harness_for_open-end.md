---
title: >-
  [Paper Note] HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL
description: >-
  [ICLR 2027][Alignment & RLHF][Rubric-Based RL] HarnessRL unifies task sampling, rollout guidance, and rubric criteria into a co-evolving training harness with memory-backed failure attribution and a just-in-time critic, beating the strongest baselines by 2.8-3.1 points on Rubric-Mix-10k.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Rubric-Based RL
  - Training Harness
  - Reward Hacking
date: 2026-12-19
content_hash: 72bb74ccb9eeee18
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end/) for clean math rendering, diagrams, and cross-venue search.

# HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL

**Conference**: ICLR 2027  
**arXiv**: [2610.26426](https://arxiv.org/abs/2610.26426)  
**OpenReview**: [https://openreview.net/forum?id=8d1C6Gf5cl](https://openreview.net/forum?id=8d1C6Gf5cl)  
**Code**: [https://github.com/Tongyi-ConvAI/Qwen-Character/tree/main/HarnessRL](https://github.com/Tongyi-ConvAI/Qwen-Character/tree/main/HarnessRL)  
**Area**: LLM Alignment  
**Keywords**: Rubric-Based RL, Training-Time Harness, Failure Attribution, Just-in-Time Critic, Open-Ended Generation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end/](https://en.papernotes.org/ICLR2027/llm_alignment/harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end/)  

## TL;DR
HarnessRL unifies task sampling, rollout guidance, and rubric criteria into a training-time harness that co-evolves with the policy via memory-backed failure attribution and a just-in-time critic measured on the frozen policy, outperforming the strongest baselines by 2.8-3.1 points on Rubric-Mix-10k while nearly halving the steps to the best OOD checkpoint.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has become the standard post-training recipe for large language models (LLMs), yet open-ended domains such as role-playing, long-form writing, clinical guidance, and social reasoning lack rule-based verifiers because quality is multidimensional and subjective. Rubric-based RL supplies rewards by decomposing quality into natural-language criteria scored by an LLM judge, but those signals degrade rapidly during training. In a GRPO run on Qwen3.5-4B, the authors find that 61.6% of response pairs suffer from reward failures: 27.6% provide no usable contrast (uniformly unmet `blind` criteria or uniformly satisfied `saturated` criteria), while 34.0% separate responses in ways that disagree with a stronger oracle judge—including 19.8% ranked in the wrong direction as policies exploit superficial cues such as opening praise or closing claims of full compliance.

Existing adaptive methods typically modify only one side of the training configuration: guidance-side approaches like RuscaRL and SkillRL inject privileged scaffolds to aid exploration, whereas rubric-side approaches like EvoRubric and AMARIS rewrite evaluation criteria. Because neither diagnoses the underlying failure mode first, adapting one side alone shifts the failure elsewhere—adding guidance under a fixed rubric accelerates criterion saturation and collapses group advantage, while tightening a rubric without exploration guidance pushes criteria beyond the policy's reach into blind zones.

This paper views task sampling, rollout guidance, and rubric criteria as three coupled interfaces of a single training-time harness that co-evolves with the policy, routing each diagnosed failure to the right interface and validating every proposed change before deployment. **Core idea: build a memory-backed three-interface training harness that attributes blind, saturated, and spurious reward failures to rollout guidance, task sampling, and rubric criteria respectively, then runs a proposer and just-in-time (JIT) critic loop to accept updates only when their measured effect on the current frozen policy falls inside calibrated acceptance bands.**

## Method

### Overall Architecture
HarnessRL wraps a standard GRPO inner loop inside an adaptive training-time harness $\mathcal{H}_t = (p_t, g_t, c_t)$ that co-evolves with policy $\pi_{\theta_t}$. At each step, 512 tasks are drawn from sampling distribution $p_t$, $J=8$ rollouts per task are generated under guidance fields $g_t$, and a frozen judge scores each rollout against the weighted criteria in $c_t$ to produce a binary score matrix for importance-weighted GRPO updates. The rollouts, scores, and actions are logged to training memory $\mathcal{M}_t$, from which the harness evolver $\mathcal{E}$ retrieves within-task history and cross-task semantic evidence to attribute failures and iterate a proposer and JIT critic (up to 3 rounds) on the frozen policy to produce $\mathcal{H}_{t+1}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Three-Interface Training Harness<br/>sampling p_t / guidance g_t / rubric c_t"] --> B["GRPO Rollout & Judge Scoring<br/>frozen judge outputs binary score matrix"]
    B --> C["Dual-Index Harness Memory<br/>logs history, retrieves time & cross-task evidence"]
    C --> D["Failure Attribution & Routing<br/>labels blind / saturated / spurious / agree"]
    D -->|blind→guidance / saturated→sampling / spurious→rubric| E["Proposer & JIT Critic Loop<br/>measures Δ on frozen policy within acceptance bands"]
    E -->|rejected with measurements for revision| E
    E -->|accepted updates| A
```

### Key Designs

**1. Three-Interface Training Harness: unifying task sampling, exploration, and evaluation**

Because adapting exploration or evaluation in isolation trades one failure mode for another, HarnessRL exposes three coordinated interfaces. The task sampling interface parameterizes a categorical distribution over the task bank via non-negative task weights, shifting compute away from saturated tasks toward informative ones; to preserve the original uniform training objective, each drawn task's loss is weighted by the importance-sampling correction $u_t = 1 / (N p_t^i)$, so reweighting alters only sampling frequency.

The rollout guidance interface mounts up to three privileged fields after the prompt in fixed order when exploration stalls: `<criterion>` paraphrases the target constraint or past satisfying behavior, `<reference>` supplies positive and negative responses from task history or a semantically matched donor task, and `<critique>` summarizes the previous group's shortfall. The evolver withdraws fields once the policy internalizes the behavior, backed by a per-quarter cap that guarantees $g_t = \emptyset$ at evaluation. The rubric interface maintains signed-weight natural-language criteria evaluated independently as binary 0/1 scores by the frozen judge, normalizing total reward by the sum of positive weights to keep scales comparable across rubric sizes while keeping seed anchor criteria text-immutable and fixed in total weight share to prevent drift.

**2. Dual-Index Harness Memory: grounding updates in within-task history and cross-task evidence**

A single step's score matrix cannot distinguish persistent failure from one-step sampling noise, nor reveal whether a criterion update is undoing a recent revision. Harness memory records one structured entry per task draw containing `<rollout history>` (prompt, rollout group, binary score matrix), `<rubric history>` (active harness and candidate actions), and `<training dynamics>` (reward trajectory and update log).

Since full run logs quickly exceed context limits, the evolver retrieves compact evidence through two ChromaDB indexes. The time index fetches prior records for the same task, enabling detection of recurring blind or saturated failures and preventing repeated reversals. The semantics index embeds criterion text with `bge-base-en-v1.5` and returns the top-4 cross-task criteria with cosine similarity at least $\eta = 0.82$ along with their positive and negative responses; when a task lacks its own positive example, these cross-task donors populate `<reference>` (accounting for 58% of accepted reference fields).

**3. Failure Attribution & Routing: dispatching each reward failure to its causal interface**

Using the current score matrix and dual-index evidence, the attributor asks three diagnostic questions to label each criterion in `{blind, saturated, spurious, agree}` and route failures accordingly. First, for reach, a criterion unmet in both the current group and earlier task history is labeled `blind` and routed to rollout guidance, whereas an isolated miss after prior passes is treated as noise (`agree`). Second, for training stage, a criterion passed by every rollout across recent steps is labeled `saturated`; when saturated criteria reduce the task's discriminative mass (the fraction of criteria separating the group), the task is routed to task sampling for down-weighting, while criteria passed via generic disclaimers or polite closings are flagged for secondary rubric tightening. Third, for reward hacking, satisfying and failing rollouts are compared against cross-task positive examples; if satisfying rollouts share only superficial compliance, length gaming, partial coverage, or stance gaming (sycophancy or over-refusal), the criterion is labeled `spurious` and routed to the rubric interface along with a wording check pinpointing the exploitable phrase.

**4. Proposer & JIT Critic Loop: measuring candidate effects on the frozen policy before acceptance**

Historical evidence can still motivate updates that are too weak or overly aggressive for the current policy, and in rubric evolution a higher score cannot validate a rewrite—fixing a spurious criterion should lower the score of the current gaming rollouts. HarnessRL therefore separates proposal from acceptance. The proposer emits typed interface operations—stepping task weights down across three calibrated levels $\gamma_1 \ge \gamma_2 \ge \gamma_3$, adding or dropping guidance fields, or applying `create`, `rewrite`, `delete`, `reweight`, `merge`, and `split` to criteria—and the JIT critic evaluates each primary update with policy parameters $\theta_t$ frozen while holding the other two interfaces fixed:

$$
\Delta_c = \bar{r}_t - \bar{r}(Y_t, \widetilde{c}_{t+1}), \qquad \Delta_g = \bar{r}(\widetilde{Y}_t, c_t) - \bar{r}_t, \qquad \Delta_w = (w_t^i - \widetilde{w}_{t+1}^i)\bar{r}_t
$$

Specifically, a rubric update regrades the recorded rollout group $Y_t$, a rollout update re-samples a group $\widetilde{Y}_t$ under candidate guidance on the frozen policy, and a sampling update requires no policy query. Acceptance requires four checks: positive directional effect ($\Delta > 0$); $\Delta_g$ or $\Delta_c$ falling inside per-interface acceptance bands $[\varepsilon_{\text{low}}, \varepsilon_{\text{high}}]$ calibrated from null variation and within-group reward range during cold start; every created or rewritten criterion for a spurious failure must actually vary within the recorded group; and a sampling down-weight must follow a prior saturated diagnosis in the time index. Dropping a guidance field is accepted when re-sampled reward satisfies $\Delta_g \ge -\varepsilon_{\text{low}}^g$. Rejected candidates return with their measurements to the proposer for up to 3 rounds before falling back to `noop`.

### A Worked Example
Tracing a randomly sampled science task ("Which properties of cellulose filter paper suit it to analytical and clinical use?") illustrates how the three interfaces hand off across 500 steps:
- Step 30: A seed criterion is labeled `spurious`, and the rubric interface replaces it with specific hydroxyl-count and coupling-chemistry criteria.
- Step 55: No rollout mentions the coupling reaction, triggering `blind`; the rollout interface mounts `<criterion>` and `<reference>` fields.
- Step 130: Rollouts consistently satisfy the coupling criterion, so guidance fields are dropped; meanwhile saturation triggers a sampling down-weight to $\gamma_1$ alongside secondary rubric merges and deletions.
- Steps 260-280: Local `blind` and `spurious` labels prompt mounting `<critique>`, removing a sensitivity criterion, restoring and reweighting both coupling-chemistry criteria to +1, and creating a filter-grade criterion at +2.
- Step 440: Renewed saturation on hydroxyl count lowers task weight to $\gamma_2$ and adds an intrinsic-versus-engineered criterion. Between steps 130 and 260, group reward drops from 100.0 to 32.8 due to rubric tightening while oracle quality rises from 58.1 to 61.0, showing why cross-step rewards cannot be compared directly and must be evaluated on a frozen group.

### Loss & Training
Policy optimization extends GRPO by drawing 512 tasks per step from $p_t$, sampling $J=8$ rollouts per task under $g_t$, computing group-relative advantages $\hat{A}_t^{(j)}$ under $c_t$, and multiplying each task loss by $u_t$ with KL regularization ($\beta=0.001$, clip $\epsilon=0.2$, AdamW lr $1\times 10^{-6}$, 500 steps, 3 seeds). Frozen `gemma-4-31B-it` (temperature 0.6) serves as both the judge and all three evolver roles. A single 0.75-cluster-hour memory cold start on Qwen3.5-4B calibrates sampling levels $(\gamma_1,\gamma_2,\gamma_3)=(0.61, 0.38, 0.17)$ and acceptance bands $[10.2, 28.0]$ (rollout) and $[3.1, 28.0]$ (rubric) reward points, which are reused unchanged for Qwen3.5-9B.

## Key Experimental Results

### Main Results
The authors curate **Rubric-Mix-10k** across five open-ended domains—medical, science, writing, role-play, and instruction following (8,600 training tasks, 250 held-out in-domain tasks per domain, and five OOD benchmarks: MedQA, GPQA-Diamond, WritingBench, RoleBench, and IFBench). Four of the five OOD benchmarks do not use the training judge, testing whether gains persist beyond the evolving training reward.

| Scale | Method | ID Med. | ID Sci. | ID Writ. | ID Role | ID IF | ID Avg. | OOD Med. | OOD Sci. | OOD Writ. | OOD Role | OOD IF | OOD Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | GRPO | 52.4 | 57.2 | 60.7 | 50.8 | 68.1 | 57.8 | 40.5 | 29.3 | 66.5 | 50.7 | 32.7 | 43.9 |
| Qwen3.5-4B | RuscaRL | 56.3 | 61.4 | 63.1 | 53.6 | 69.5 | 60.8 | 41.3 | 29.8 | 67.1 | 51.1 | 32.2 | 44.3 |
| Qwen3.5-4B | SkillRL | 55.6 | 60.9 | 62.4 | 53.1 | 69.8 | 60.4 | 41.0 | 30.1 | 67.6 | 51.4 | 32.9 | 44.6 |
| Qwen3.5-4B | EvoRubric | 55.0 | 60.5 | 64.8 | 54.2 | 69.1 | 60.7 | 43.4 | 31.2 | 69.1 | 53.1 | 34.3 | 46.2 |
| Qwen3.5-4B | AMARIS | 54.7 | 60.2 | 65.3 | 55.2 | 69.2 | 60.9 | 43.9 | 31.6 | 69.8 | 53.5 | 33.9 | 46.5 |
| Qwen3.5-4B | AMARIS++ | 56.1 | 61.7 | 65.5 | 55.0 | 69.4 | 61.5 | 44.1 | 32.3 | 70.6 | 54.0 | 34.1 | 47.0 |
| Qwen3.5-4B | **HarnessRL** | **59.3** | **64.6** | **69.2** | **58.9** | **70.7** | **64.5** | **46.5** | **35.4** | **73.0** | **56.6** | **37.5** | **49.8** |
| Qwen3.5-9B | GRPO | 58.9 | 63.4 | 65.8 | 56.2 | 73.5 | 63.6 | 52.6 | 35.5 | 71.8 | 58.4 | 38.9 | 51.4 |
| Qwen3.5-9B | AMARIS | 60.5 | 65.6 | 69.8 | 59.9 | 74.3 | 66.0 | 55.6 | 37.8 | 74.6 | 60.8 | 40.2 | 53.8 |
| Qwen3.5-9B | AMARIS++ | 61.7 | 67.0 | 70.4 | 59.6 | 74.4 | 66.6 | 56.0 | 38.4 | 75.2 | 61.2 | 40.1 | 54.2 |
| Qwen3.5-9B | **HarnessRL** | **64.6** | **69.9** | **73.8** | **63.5** | **75.9** | **69.5** | **58.9** | **41.6** | **78.3** | **63.9** | **43.6** | **57.3** |

### Ablation Study
Component, single-interface, and single-interface switching ablations on Qwen3.5-4B:

| Config | ID Avg. | OOD Avg. | Note |
|---|---|---|---|
| **HarnessRL (full model)** | **64.5** | **49.8** | all three interfaces + dual-index memory + JIT critic |
| w/o critic | 59.5 | 45.9 | -5.0 ID / -3.9 OOD without JIT critic; falls below AMARIS++ |
| w/o critic & memory | 58.1 | 44.1 | reverts to within 0.2 pp of GRPO (57.8 / 43.9) |
| HarnessRL$_g$ (guidance only) | 60.6 | 46.3 | cannot curb saturation; -3.5 OOD |
| HarnessRL$_c$ (rubric only) | 61.2 | 47.2 | increases blind criteria; -2.6 OOD |
| $p_t \leftarrow$ SEC | 63.9 | 49.2 | replaces sampling with difficulty bandit; -0.6 OOD |
| $c_t \leftarrow$ EvoRubric | 63.3 | 48.4 | replaces rubric with unmeasured rewrites; -1.4 OOD |
| $g_t \leftarrow$ RuscaRL | 63.6 | 48.1 | replaces guidance with scheduled scaffold; -1.7 OOD |

### Key Findings
- **The JIT critic and memory drive most of the gain**: Without both (`w/o critic & memory`), the three-interface shell scores 44.1 OOD—essentially tied with GRPO. Adding memory and the JIT critic suppresses the rubric reversal rate from 22.3% (and 18.2% for AMARIS++) down to 1.6% and lifts OOD to 49.8. Candidates backed by retrieved evidence above $\eta$ are accepted at 71% versus 44% without evidence.
- **Single-interface adaptation trades one failure mode for another**: At step 500, GRPO ends at 12.0%/15.6%/34.0% (`blind`/`saturated`/`spurious`). Guidance-only RuscaRL lowers `blind` to 10.0% but pushes `saturated` up to 17.1%, whereas rubric-only AMARIS lowers `saturated` and `spurious` to 13.0%/29.7% but raises `blind` to 13.3%. HarnessRL lowers all three jointly to 10.5%/13.4%/27.2% and raises reward-oracle agreement from 38.4% to 48.9%.
- **In-domain gains and OOD transfer diverge across mechanisms**: Guidance-side baselines (RuscaRL, SkillRL) gain 2.6-3.0 pp in domain over GRPO yet barely move OOD (+0.4-0.7 pp), indicating overfitting to the frozen training rubric, whereas rubric-evolving methods transfer much better OOD. Margins are widest on open-ended writing and role-play (+3.7 pp) and narrowest on near-verifiable instruction following (+0.9 pp).
- **Higher per-step cost, lower total compute to peak OOD**: HarnessRL costs 6.7 cluster hours per 100 steps versus 4.3 for GRPO (1.6x, with 1.2 hours for the critic), yet peaks on OOD at step 250 (17.5 cluster hours including the 0.75-hour cold start), beating AMARIS (17.9h, step 325), AMARIS++ (18.3h, step 300), and GRPO (20.4h, step 475). HarnessRL also leads AMARIS++ by +3.0 pp at the fixed step-500 checkpoint and by +2.9 pp under matched 17.5-hour compute.
- **Human validation confirms attribution and rewrite quality**: Three blind annotators (majority vote) upheld `blind`, `saturated`, `spurious`, and `agree` labels in 97.0%, 98.0%, 86.0%, and 90.0% of cases, and judged 82.5% of accepted rubric updates to fix the diagnosed failure.

## Highlights & Insights
- **Causal routing of fine-grained reward failures**: Rather than treating reward degradation monolithically, the paper demonstrates the empirical seesaw among blind, saturated, and spurious failures under single-interface adaptation and establishes a clean routing map (`blind` to guidance, `saturated` to sampling, `spurious` to rubric).
- **Directional reversal check with two-sided calibrated bands**: Recognizing that a reward increase after rewriting a rubric signals slackening rather than improvement, HarnessRL requires spurious-criterion fixes to lower the frozen policy's score within cold-start-calibrated bounds, filtering out both noisy micro-edits and destabilizing overcorrections.
- **Data-driven early withdrawal of privileged guidance**: Instead of relying solely on fixed decay schedules, the JIT critic drops guidance fields as soon as the target leaves `blind` and unguided reward stays within tolerance, leaving 86% of tasks unguided by step 350 and reducing late-stage rollout overhead.
- **Transferable verification pattern**: Combining one-off null-variation quantile calibration with frozen-policy counterfactual measurement generalizes naturally to tool-use reward shaping for coding agents, self-evolving preference judges, and automated curriculum control.

## Limitations & Future Work
- **Reliance on a strong frozen 31B judge and evolver**: All three evolver roles and the judge use frozen `gemma-4-31B-it`; when scaling policy training beyond 31B frontier models, the evolver backbone may become a bottleneck, and co-evolving the judge introduces reward-collusion risks not yet studied here.
- **Static cold-start calibration across training and scales**: Acceptance bands and sampling weight tiers are computed once from the 4B seed policy and held fixed across 500 steps and the 9B model; periodic recalibration could help when policy capability shifts dramatically.
- **Per-step latency and engineering footprint**: Despite lower total cluster hours to peak OOD, 1.6x per-step wall-clock time plus ChromaDB retrieval and multi-round critic calls add infrastructure complexity; asynchronous critic evaluation or a distilled attributor could further cut step latency.

## Related Work & Insights
- **vs RuscaRL / SkillRL (guidance-side adaptation)**: They inject rubric checklists or accumulated skills to aid exploration over a frozen rubric, yielding strong in-domain gains that barely transfer OOD; HarnessRL mounts guidance only on diagnosed blind criteria, withdraws it early via critic checks, and pairs it with rubric and sampling updates.
- **vs EvoRubric / AMARIS (rubric-side adaptation)**: They evolve criteria from policy responses without exploration scaffolds or frozen-policy acceptance testing, which increases blind criteria and leaves high reversal rates (18.2% even in AMARIS++); HarnessRL adds cross-task semantic memory and a JIT critic to cut reversals to 1.6%.
- **vs SEC / DAPO (sampling and group filtering)**: They adapt task difficulty distributions or resample zero-advantage groups without altering the underlying reward definition; HarnessRL integrates importance-weighted task down-weighting as one of three coordinated interfaces dedicated to saturated tasks.
- **vs EvoTrainer / training-time harnesses**: Concurrent work brings agent-harness abstractions into RL training to diagnose and intervene on runs; HarnessRL distinguishes itself through dual-index memory retrieval paired with frozen-policy JIT measurement gating every accepted update.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clearly exposes the seesaw across three open-ended RL reward failure modes and introduces a cohesive three-interface harness with frozen-policy JIT verification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Curates five-domain Rubric-Mix-10k and validates across 4B/9B scales, non-judge OOD benchmarks, component and interface-switching ablations, matched-compute analysis, and human audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Tightly structured from failure diagnosis to formalization and per-task case trace, with high-signal figures and minimal fluff.
- Value: ⭐⭐⭐⭐⭐ Directly addresses reward saturation and hacking in non-verifiable open-ended RL with released code and data, offering strong practical and research utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Efficient Best-of-N Policy Evaluation for Inference-Time Alignment](efficient_best-of-n_policy_evaluation_for_inference-time_alignment.md)
- [\[NeurIPS 2026\] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](../../NeurIPS2026/llm_alignment/scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training.md)
- [\[NeurIPS 2026\] Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks](../../NeurIPS2026/llm_alignment/rethinking_rubric_generation_for_improving_llm_judge_and_reward_modeling_for_ope.md)
- [\[ICLR 2027\] Dynamic Minimax Regret Optimization for Robust LLM Post-Training](dynamic_minimax_regret_optimization_for_robust_llm_post-training.md)
- [\[NeurIPS 2025\] Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)](../../NeurIPS2025/llm_alignment/artificial_hivemind_the_open-ended_homogeneity_of_language_models_and_beyond.md)

</div>

<!-- RELATED:END -->
