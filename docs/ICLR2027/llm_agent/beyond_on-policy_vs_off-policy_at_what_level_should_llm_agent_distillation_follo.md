---
title: >-
  [Paper Note] Beyond On-Policy vs. Off-Policy: At What Level Should LLM Agent Distillation Follow the Student?
description: >-
  [ICLR 2027][LLM Agent][On-Policy Distillation] Hierarchical agent distillation framework decoupling interaction-history and action-prefix sources into TT/ST/TS/SS, showing ST is strongest standalone, pairing matters beyond marginal on-policy ratio, and front-loading TT while delaying SS beats static mixtures.
tags:
  - ICLR 2027
  - LLM Agent
  - On-Policy Distillation
  - Privileged Information Self-Distillation
  - Curriculum Scheduling
date: 2026-12-19
content_hash: a87bbfc14f25e86a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/beyond_on-policy_vs_off-policy_at_what_level_should_llm_agent_distillation_follo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/beyond_on-policy_vs_off-policy_at_what_level_should_llm_agent_distillation_follo/) for clean math rendering, diagrams, and cross-venue search.

# Beyond On-Policy vs. Off-Policy: At What Level Should LLM Agent Distillation Follow the Student?

**Conference**: ICLR 2027  
**arXiv**: [2610.31918](https://arxiv.org/abs/2610.31918)  
**OpenReview**: [https://openreview.net/forum?id=gJbDXyh1pV](https://openreview.net/forum?id=gJbDXyh1pV)  
**Area**: LLM Agent  
**Keywords**: LLM agent distillation, on-policy distillation, privileged-information self-distillation, hierarchical on-policiness, curriculum scheduling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/beyond_on-policy_vs_off-policy_at_what_level_should_llm_agent_distillation_follo/](https://en.papernotes.org/ICLR2027/llm_agent/beyond_on-policy_vs_off-policy_at_what_level_should_llm_agent_distillation_follo/)  

## TL;DR
Arguing that the binary on-policy vs. off-policy framing is too coarse for interactive LLM agents, this paper introduces hierarchical agent distillation to decouple interaction-history and current-action-prefix sources into four configurations (TT/ST/TS/SS) and demonstrates via a three-stage controlled study that student histories with teacher actions (ST) perform best standalone, fully on-policy (SS) is weakest alone yet valuable in mixtures, cross-level pairing matters beyond total on-policy ratio, and front-loading TT while delaying SS outperforms static allocations.

## Background & Motivation
Knowledge distillation—particularly privileged-information (PI) distillation—has become a primary post-training recipe for interactive LLM agents: a teacher receives task guidance, tool-use tips, and common failure modes during training, while the student learns to reproduce the teacher's behavior without that guidance at deployment. Yet deciding which policy should generate the distillation contexts remains contentious. Off-policy distillation trains on coherent teacher demonstrations that follow explicit rules well, but rarely exposes the student to the erroneous states it encounters during deployment. On-policy distillation (OPD) collects supervision on student-generated experience to narrow training–deployment mismatch, but early student mistakes can produce degraded histories or partial actions from which even the teacher struggles to generate helpful continuations.

Existing studies largely treat on-policiness as a trajectory-level binary switch, overlooking the nested structure of an interactive agent's training context. At any decision step, next-token prediction depends on two distinct levels: the outer **interaction history** accumulated across preceding turns, which determines the environment state and unresolved issues, and the inner **action prefix** already generated inside the current action (such as a ReAct reasoning segment and partial tool call), which directly constrains subsequent tokens. These two levels need not come from the same policy—a teacher can generate a fresh action from a student-induced history, or a student can generate an action prefix from a teacher-induced history. The real design question is therefore not simply whether to be on-policy, but at which level, in what proportion, and at what stage of training distillation should follow the student.

To answer this cleanly without confounding differences in architecture, parameter count, or initialization, the authors study PI self-distillation where teacher and student start from the same checkpoint and the frozen teacher exclusively receives task guidance. **Core idea: formalize hierarchical agent distillation by independently specifying the history source and action-prefix source into four configurations ($TT, ST, TS, SS$) under a shared distillation objective, and conduct a three-stage controlled study—isolating standalone sources, fixed-budget pairing and mixtures, and temporal curricula—to establish practical principles for where, how much, and when agent distillation should follow the student.**

## Method

### Overall Architecture
Rather than proposing a new neural architecture, the paper establishes a unified parameterized distillation framework and a three-stage controlled experimental pipeline. Given an interactive task and teacher-only privileged guidance, each training round builds four context pools ($TT, ST, TS, SS$) by independently choosing the history source $H \in \{T, S\}$ and current-action-prefix source $A \in \{T, S\}$. The learner samples action-level training exercises from these pools according to static or round-dependent mixture weights $w^{(k)}$ and updates the student's LoRA adapters under a single token-level KL divergence objective. After every round, all student-dependent trajectories and continuations are refreshed using the latest student policy before the next round begins.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Task instruction + teacher-only guidance g<br/>Frozen teacher π_T & same-init student π_θ"] --> B
    subgraph B["Two-Level On-Policiness Decomposition"]
        direction TB
        B1["History source H ∈ {T, S}<br/>Cached teacher vs. latest student trajectories"] --> B2["Action-prefix source A ∈ {T, S}<br/>Four exercise pools: TT / ST / TS / SS"]
    end
    B --> C["Unified Distillation Objective<br/>Align π_T(·|h,u,g) and π_θ(·|h,u) on (h, u)"]
    C --> D["Pairing & Mixture Allocation<br/>Control joint weights w_HA & marginals α, β"]
    D --> E["Cross-Round Curriculum Scheduling<br/>Vary w^(k) over rounds: front-load TT, delay SS"]
    E -->|Refresh student-dependent pools each round| B
    E -->|After 8 training rounds| F["Deployed student agent without guidance g"]
```

### Key Designs

**1. Two-Level On-Policiness Decomposition: decouple interaction histories from current-action prefixes**

Trajectory-level on-policy vs. off-policy labels bundle "which states the agent visits" with "how the current action begins," obscuring whether student errors help by exposing corrective states or hurt by trapping teacher continuations. The framework splits each training context $(h, u)$ into two independent choices: the history source $H \in \{T, S\}$ determines which policy induces the preceding multi-turn history $h$, while the action-prefix source $A \in \{T, S\}$ determines which policy generates token prefixes $u$ inside the current action (student generation always ignores privileged guidance $g$).

Combining both levels yields four configurations: $TT$ (teacher history, teacher prefix) corresponds to standard teacher-trajectory context distillation; $SS$ (student history, student prefix) recovers fully on-policy self-distillation (OPSD); $ST$ (student history, teacher prefix) queries the teacher for a complete action from states visited by the student, mirroring DAgger-style expert correction in imitation learning; and $TS$ (teacher history, student prefix) generates student action prefixes from teacher-induced histories, corresponding to prefix replay. Operationally, three frozen-teacher trajectories per task are cached before training to supply $TT$ and $TS$ histories, whereas $SS$ trajectories, $ST$ teacher continuations, and $TS$ student continuations are regenerated with the updated student after each round.

**2. Unified Distillation Objective: apply identical token-level teacher supervision across all four sources**

To ensure performance differences stem purely from context distributions rather than supervision format, all four configurations share one optimization objective. Given a history $h$ from source $H$ and a current action from source $A$ expanded into its token prefixes $u$, the sampled context and teacher distribution are held fixed while gradients update only the student's next-token distribution:

$$\mathcal{L}_{HA}(\theta) = \mathbb{E}_{(h,g)\sim d_H}\mathbb{E}_{u\sim r_A(\cdot\mid h,g)}\!\left[\mathcal{D}\!\left(\pi_T(\cdot\mid h,u,g),\,\pi_\theta(\cdot\mid h,u)\right)\right]$$

Here $\mathcal{D}$ is either forward KL ($D_{\mathrm{KL}}(p\|q)$) or reverse KL ($D_{\mathrm{KL}}(q\|p)$), kept orthogonal to the context-source choice. For every task visit, eight action positions are sampled uniformly (with replacement when needed) so that every task contributes an equal number of exercises regardless of trajectory length.

**3. Pairing & Mixture Allocation: separate marginal on-policiness from cross-level pairing**

Because standalone configurations may cultivate complementary strengths, the framework forms fixed-budget mixtures via $\mathcal{L}_w(\theta) = \sum_{H,A} w_{HA}\mathcal{L}_{HA}(\theta)$ with nonnegative weights summing to one. Two marginal on-policiness proportions are defined: student-history weight $\alpha = w_{ST} + w_{SS}$ and student-prefix weight $\beta = w_{TS} + w_{SS}$.

This parameterization isolates pairing from total on-policy volume by holding $\alpha = \beta = 0.5$ fixed across three distinct mixtures: Diagonal $(0.5, 0, 0, 0.5)$ using only $TT$ and $SS$, Crossed $(0, 0.5, 0.5, 0)$ using only $ST$ and $TS$, and Independent $(0.25, 0.25, 0.25, 0.25)$ splitting weight equally across all four. Further targeted comparisons—TT-more vs. SS-more, Hybrid-heavy $(0.125, 0.375, 0.375, 0.125)$, and ST-more vs. TS-more—dissect each configuration's marginal contribution inside mixed training.

**4. Cross-Round Curriculum Scheduling: shift configuration exposure over training under a matched total budget**

Standalone learning curves reveal contrasting temporal dynamics: $TT$ drives the fastest progress in rounds 1–3, whereas $SS$ starts slowly but continues improving in later rounds. Allowing mixture weights $w^{(k)}$ to vary across the eight training rounds enables controlled schedules that preserve each configuration's cumulative allocation relative to the static Independent baseline $(0.25, 0.25, 0.25, 0.25)$. Specifically, TT-first places roughly 80% of the $TT$ budget in rounds 1–4 (20% in rounds 5–8), SS-later places 20% of $SS$ early and 80% late, and TT-first + SS-later combines both—isolating the pure effect of exposure timing.

### Loss & Training
- **Backbones & self-distillation setup**: Evaluated on Qwen3-8B (thinking mode disabled), Qwen3-14B (thinking mode disabled), and Ministral-3-14B-Instruct-2512. Teacher and student share the same initial checkpoint; the frozen teacher receives benchmark-specific privileged guidance covering solution strategies, tool-use tips, and common failure modes.
- **Interaction & optimization**: Agents use a ReAct-style format (reasoning segment + tool/code/environment command). Rank-128 LoRA adapters are applied to all linear layers, trained in BF16 with Adam, distillation temperature 1.0, max 2,048 tokens per action, and global batch size 64. Learning rates are $10^{-5}$ for Qwen3 (linear warmup then constant) and $2\times 10^{-5}$ for Ministral-3 (weight decay 0.01).
- **Rounds & update budget**: Training spans 8 rounds with between-round student-data refresh, performing 32, 16, 96, and 96 optimizer updates per round (256, 128, 768, and 768 total updates) on ToolQA, OfficeBench, ALFWorld, and WebShop, respectively. Main experiments use forward KL, with reverse KL verified in the appendix.

## Key Experimental Results

### Main Results
Stage 1 standalone forward-KL results across ToolQA, OfficeBench, ALFWorld, and WebShop (three evaluation trials per test task; SR is mean success rate in %, with official Task Score additionally reported for WebShop):

| Model | Config | ToolQA SR / pass@3 | OfficeBench SR / pass@3 | ALFWorld SR / pass@3 | WebShop SR / pass@3 / Score |
|-------|--------|--------------------|-------------------------|----------------------|-----------------------------|
| Qwen3-8B | Initial | 17.2 / 20.1 | 7.0 / 8.1 | 37.2 / 48.2 | 6.6 / 9.4 / 38.1 |
| Qwen3-8B | + TT | **81.7** / 89.2 | 70.9 / 76.7 | 69.7 / 77.4 | 70.2 / 78.0 / 78.5 |
| Qwen3-8B | + ST | 81.1 / **91.3** | **74.8** / **84.9** | **71.7** / **79.9** | **73.3** / **83.2** / **82.2** |
| Qwen3-8B | + TS | 79.8 / 87.9 | 71.7 / 80.2 | 69.3 / 75.5 | 69.1 / 79.2 / 75.0 |
| Qwen3-8B | + SS | 74.5 / 82.4 | 65.9 / 73.3 | 60.8 / 67.9 | 58.9 / 66.8 / 73.1 |
| Qwen3-14B | Initial | 19.8 / 24.1 | 7.8 / 10.5 | 42.3 / 52.9 | 9.1 / 13.8 / 50.6 |
| Qwen3-14B | + TT | 84.9 / 91.3 | 75.2 / 84.9 | 72.1 / 80.7 | 75.6 / 81.2 / 82.7 |
| Qwen3-14B | + ST | **85.2** / **92.6** | **77.5** / **89.5** | **74.5** / **83.9** | **79.4** / **86.8** / **85.0** |
| Qwen3-14B | + TS | 84.3 / 88.9 | 74.8 / 82.6 | 72.6 / 80.3 | 76.0 / 83.0 / 81.9 |
| Qwen3-14B | + SS | 79.1 / 85.1 | 70.9 / 79.1 | 67.8 / 76.6 | 67.9 / 77.0 / 78.8 |
| Ministral-3 | Initial | 15.4 / 21.1 | 8.5 / 10.5 | 38.4 / 49.6 | 9.7 / 12.6 / 38.9 |
| Ministral-3 | + TT | **82.4** / 90.1 | 73.3 / 81.4 | 71.0 / 79.9 | 72.6 / 79.6 / 79.9 |
| Ministral-3 | + ST | 81.8 / **93.2** | **76.0** / **86.0** | **74.3** / **81.8** | **75.5** / **83.4** / **80.8** |
| Ministral-3 | + TS | 80.9 / 85.4 | 73.6 / 82.6 | 71.5 / 79.6 | 71.9 / 80.0 / 77.2 |
| Ministral-3 | + SS | 78.2 / 84.8 | 71.3 / 79.1 | 66.5 / 75.9 | 64.4 / 74.4 / 73.4 |

### Ablation Study
Summary of key mechanism diagnostics and Stage 2/3 mixture and scheduling ablations:

| Diagnostic / Ablation | Comparison | Quantitative Metric | Note |
|-----------------------|------------|---------------------|------|
| Corrective exposure (Table 6) | ST vs. TT | Histories with unresolved errors: 82.7%–85.0% vs. 14.0%–19.1% | ST exposes 4–6× more corrective opportunities while keeping similar Addressed rates (82.9%–84.5%) |
| Prefix constraint on teacher (Table 8) | None (ST) → Reasoning → Reasoning + half op | Qwen3-8B Appropriateness: 80.2% → 70.7% → 56.2%<br/>Qwen3-14B Appropriateness: 83.8% → 76.0% → 60.2% | Retaining more student prefix steadily degrades teacher continuation executability and appropriateness |
| Pairing at fixed marginals (Stage 2, $\alpha=\beta=0.5$) | Independent vs. Diagonal / Crossed | Independent wins across all settings, beating standalone ST by 0.5–3.3 SR points | Marginal on-policy proportion is insufficient; joint source pairing matters |
| Hybrid emphasis (Table 9) | Hybrid-heavy $(0.125,0.375,0.375,0.125)$ vs. Independent | ToolQA +0.1–0.3 / OfficeBench +0.6–1.4 / ALFWorld +0.7–1.9 / WebShop +0.5–0.9 | Raising hybrid share to 75% while keeping 12.5% TT and 12.5% SS improves SR in every setting |
| Curriculum schedule (Stage 3, Val SR) | TT-first / SS-later / Combined vs. Static Independent | TT-first: +8.7–13.2 at round 4, +0.7–2.0 final; SS-later: +2.0–2.9 final; Combined: highest final SR on all 3 benchmarks | Front-loading TT speeds early learning while delaying SS boosts late and final performance |

### Key Findings
- **The value of student histories depends on the action-prefix source**: Replacing teacher histories with student histories improves SR when prefixes are teacher-generated ($TT \to ST$ wins in 10/12 settings and achieves the highest pass@3 in all 12), but consistently degrades SR when prefixes are student-generated ($TS \to SS$ drops in all 12 settings). On student histories, teacher prefixes outperform student prefixes by 3.6–14.4 points, with the smaller Qwen3-8B suffering a larger average deficit relative to $ST$ than Qwen3-14B (10.2 vs. 7.7 points).
- **Hierarchy holds under reverse KL**: Appendix Table 5 shows that switching to reverse KL preserves the exact source-level ordering ($ST$ strongest, $SS$ weakest), with forward KL generally matching or outperforming reverse KL except for slight 0.1–0.3 point gains in a few $SS$ settings.
- **Complementary error profiles explain why weak standalone sources help in mixtures**: Table 7 shows $TT$ achieves the lowest rule inconsistency (1% on Qwen3-14B), while $ST$ minimizes repeated failures (7%) and planning mistakes (5%) and leads both error correction and eventual success when resumed from shared erroneous histories. Although $SS$ is weakest alone, keeping a modest share of $SS$ improves over TT-more; regional KL analysis further reveals that $TS$ concentrates teacher–student disagreement on the error span itself, whereas $SS$ spreads disagreement earlier before the error.
- **Three concrete mixture principles**: Retaining both $TT$ and $SS$ beats giving their combined budget to either alone (Independent > TT-more > SS-more); emphasizing hybrid configurations at 75% (Hybrid-heavy) beats Independent across all 12 settings, whereas dropping $TT/SS$ completely (Crossed) hurts; within the hybrid budget, favoring student histories (ST-more: $0.125, 0.5, 0.25, 0.125$) outperforms favoring student prefixes (TS-more: $0.125, 0.25, 0.5, 0.125$) in every setting.

## Highlights & Insights
- **Decoupling on-policiness into history vs. action prefix resolves a noisy debate cleanly**: Instead of treating OPD as a monolithic trade-off between exposure alignment and rollout noise, the $(H, A) \in \{T, S\}^2$ grid pinpoints that history-level on-policiness is beneficial while prefix-level on-policiness often harms corrective supervision, unifying context distillation ($TT$), DAgger-like correction ($ST$), prefix replay ($TS$), and OPSD ($SS$).
- **Fixed-marginal pairing controls ($\alpha = \beta = 0.5$) give rigorous causal evidence**: Showing that Independent consistently beats Diagonal and Crossed at identical student-history and student-prefix totals directly refutes the intuition that tuning overall on-policy fraction alone is sufficient.
- **Truncated-prefix continuation audits nail why standalone $SS$ fails**: Table 8 demonstrates that at identical erroneous student histories, keeping the student's reasoning and half of its operation drags teacher continuation appropriateness down from 80.2%–83.8% to 56.2%–60.2%, proving that student prefixes lock the teacher into suboptimal continuations.
- **Directly transferable post-training recipe**: Any multi-turn tool-use, coding, or GUI agent distillation pipeline can adopt this three-part recipe—prioritize $ST$ exercises (student rollouts paired with fresh teacher actions), mix with modest $TT$ and $SS$ shares favoring $ST$ over $TS$, and schedule $TT$ early while ramping up $SS$ late.

## Limitations & Future Work
- **Restricted to same-checkpoint PI self-distillation at 8B–14B scale**: Experiments use frozen teachers initialized from the student checkpoint on three 8B–14B models; whether the exact $ST$ advantage and mixture ratios generalize to cross-size distillation (e.g., 70B+ teacher to 7B student) or non-PI settings remains open.
- **No exhaustive mixture search or Stage 2 + Stage 3 combination**: The mixture study establishes directional principles through targeted comparisons rather than a globally optimal allocation, and Stage 3 schedules are only evaluated on top of the uniform Independent mixture—leaving test-set gains from combining ST-more with TT-first + SS-later unreported.
- **Uniform single-step sampling and LLM-based diagnostics**: Sampling eight action positions per trajectory treats steps independently without long-horizon credit assignment, and privileged-guidance refinement plus trajectory diagnostics rely on Qwen3-235B-A22B and GPT-5.4 without reported human-agreement calibration.
- **Promising extensions**: Future work can adaptively switch between $ST$, $TS$, and $SS$ based on environment error signals or student uncertainty (routing failed states to $ST$ and near-optimal states to $SS$), and test how hierarchical on-policiness behaves when long-CoT thinking modes are enabled.

## Related Work & Insights
- **vs. Teacher-trajectory context distillation (e.g., Alakuijala et al., 2026)**: Prior work internalizes privileged hints primarily on teacher trajectories ($TT$); this paper shows that while $TT$ accelerates early learning and preserves rule adherence, adding $ST$ and curriculum scheduling substantially strengthens error recovery and final success rates.
- **vs. On-policy self-distillation (OPSD, Zhao et al., 2026; Skill-SD, Wang et al., 2026)**: Standard OPSD corresponds to $SS$, which works well on single-turn reasoning but performs worst standalone on multi-turn agents due to prefix lock-in; this paper shows $SS$ is best used as a delayed component inside a mixed regime.
- **vs. ReOPD (Liao et al., 2026)**: Concurrent work ReOPD generates student actions on replayed teacher histories ($TS$) to avoid new environment rollouts; the controlled comparison here demonstrates that $TS$ underperforms $ST$ in error recovery and should receive less weight than $ST$ in mixed training.
- **vs. DAgger in imitation learning (Ross et al., 2011)**: DAgger queries expert actions on learner-visited states, directly inspiring the history-level intuition of $ST$; this work extends that principle to autoregressive LLM agents' nested history-and-token-prefix structure and adds systematic pairing and scheduling analyses.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly decomposes agent distillation on-policiness into history and action-prefix levels, directly addressing multi-turn OPD failure modes
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong 3-model × 4-benchmark matrix with forward/reverse KL checks and rich behavioral diagnostics, missing only cross-scale teachers and a combined ST-more + schedule test
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp three-stage progression with well-aligned figures, tables, and mechanistic explanations
- Value: ⭐⭐⭐⭐⭐ Delivers immediately actionable principles for sourcing, mixing, and scheduling multi-turn LLM agent distillation data

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] DivOPD: Spread Wide, Look Close for Asynchronous On-Policy Distillation of Multi-turn Agents](divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t.md)
- [\[ICLR 2026\] Exploratory Memory-Augmented LLM Agent via Hybrid On- and Off-Policy Optimization](../../ICLR2026/llm_agent/exploratory_memory-augmented_llm_agent_via_hybrid_on-_and_off-policy_optimizatio.md)
- [\[ICLR 2027\] Agent-Reflex: Teaching Language Agents to Act Reflectively](agent-reflex_teaching_language_agents_to_act_reflectively.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)
- [\[ICLR 2027\] EviScene: Beyond “Is It AI?” for Agentic Image Factuality Assessment](eviscene_beyond_is_it_ai_for_agentic_image_factuality_assessment.md)

</div>

<!-- RELATED:END -->
