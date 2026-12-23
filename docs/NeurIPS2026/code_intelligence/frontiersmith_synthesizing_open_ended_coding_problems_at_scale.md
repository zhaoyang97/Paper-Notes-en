---
title: >-
  [Paper Note] FrontierSmith: Synthesizing Open-Ended Coding Problems at Scale
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Code Intelligence / Open-Ended Coding] FrontierSmith synthesizes graded optimization tasks from closed-ended competitive programming problems by changing goals, output constraints, or input domains, screening candidates by idea divergence, and cross-checking test cases and verifiers.
tags:
  - "NeurIPS 2026"
  - "Code Intelligence"
  - "Large Language Models"
  - "Reinforcement Learning"
  - "GRPO"
  - "Open-Ended Coding"
  - "Idea Divergence"
  - "Data Synthesis"
content_hash: 7300b6d47ed70975
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/frontiersmith_synthesizing_open_ended_coding_problems_at_scale/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/frontiersmith_synthesizing_open_ended_coding_problems_at_scale/) for clean math rendering, diagrams, and cross-venue search.

# FrontierSmith: Synthesizing Open-Ended Coding Problems at Scale

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14445](https://arxiv.org/abs/2605.14445)  
**Paper**: [https://arxiv.org/abs/2605.14445](https://arxiv.org/abs/2605.14445)  
**Code**: [https://github.com/FrontierCS/FrontierSmith](https://github.com/FrontierCS/FrontierSmith)  
**Area**: Code Intelligence  
**Keywords**: open-ended coding, data synthesis, idea divergence, reinforcement learning, agent  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/frontiersmith_synthesizing_open_ended_coding_problems_at_scale/](https://en.papernotes.org/NeurIPS2026/code_intelligence/frontiersmith_synthesizing_open_ended_coding_problems_at_scale/)  

## TL;DR

FrontierSmith turns closed-ended contest problems into graded optimization tasks and screens them using idea divergence and cross-checks of the testing environment; Qwen3.5-9B and 27B trained on 200 synthetic problems outperform their respective base models on FrontierCS and ALE-bench.

## Background & Motivation

Closed-ended contest problems typically have definite answers, so evaluation can report pass or fail. In optimization tasks like cluster job scheduling, checking whether an assignment meets the constraints is different from proving that it is globally optimal. Two feasible assignments can vary widely in completion time. The FrontierCS algorithmic-track scores cited in §1 illustrate the gap: 95.41 for human experts versus 29.37 for Gemini 3.0 Pro. These are not the model results in Table 1.

Closed-ended contest archives already supply many verifiable tasks. An open-ended problem needs an objective, a test distribution, and a verifier that distinguishes solution quality. FrontierCS and ALE-bench have about 240 and 40 human-curated problems, respectively. Prior work such as AutoCode can generate closed-ended tasks or build tests, but binary correctness cannot rank multiple feasible solutions.

**Core idea: borrow well-specified inputs and constraints from closed-ended problems, reformulate them to support graded scores, then examine whether solvers use different strategies and whether the testing environment can distinguish their behavior.**

## Method

### Overall Architecture

FrontierSmith generates not only problem statements but also tasks whose submissions can be scored at scale. Algorithm 1 samples from a seed pool, applies formulation mutation and coarse screening, then uses semantic divergence ranking to narrow the pool before building environments. Only candidates that pass test–verifier cross-checks reach execution divergence reranking. Selected tasks return to the seed pool for the next round and are used separately for downstream GRPO training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Seed pool<br/>Initialized with closed-ended contest problems"] --> B["Formulation mutation<br/>and coarse screening"]
    B --> C["Semantic divergence ranking"]
    C -->|Keep top N_div| D["Test–verifier cross-checks"]
    D -->|Validated tasks only| E["Execution divergence reranking"]
    E -->|Keep top N_final| F["Open-ended task set<br/>Used for downstream GRPO training"]
    F -.->|Return for next round| A
```

### Key Designs

**1. Formulation mutation and coarse screening: make feasible solutions comparable by quality**

A formulation is a tuple $(\mathcal{O},\mathcal{C}_{I},\mathcal{C}_{O})$: computational goal, input domain, and constraints on valid outputs. An LLM extracts these from the seed statement, then changes one or more axes. It can change the goal, as when 2-SAT is adapted to minimize the number of true variables subject to satisfying the formula; tighten the output constraints, as when a minimum spanning tree gains vertex degree bounds; or generalize the input, as when maximum independent set moves from bipartite to arbitrary graphs. The last example's general-graph optimization problem is NP-hard; the corresponding decision problem is NP-complete. These examples draw on known complexity results. They do not prove that every generated task is hard to optimize or lacks an efficient optimality certificate.

Before building tests, an LLM therefore screens for a meaningful optimization score, no known practical exact method at the intended scale, and several plausible strategies. This is a heuristic judgment, not a complexity proof or a measurement of strategic diversity.

**2. Semantic divergence ranking: ask whether solutions use different algorithms**

Idea divergence $d(c)$ is the probability that two independent draws from a specified solver's output distribution for candidate $c$ use different core algorithmic strategies. It depends on the solver rather than being an intrinsic property of the task. In the first stage an LLM judge compares every pair among $n$ sampled solutions: 1 for different strategies and 0 for the same strategy. The estimate is the fraction of the $\binom{n}{2}$ pairs marked as different. Batching reduces judge calls without reducing the number of pairs compared. Only the top $N_{\text{div}}$ candidates advance to the more expensive environment-building stage.

**3. Test–verifier cross-checks: give strategic differences a chance to show up in scores**

The test-case agent generates inputs of varying size and structure, such as sparse and dense graphs, and uses the sampled solutions to identify cases that expose their weaknesses. The verifier agent turns the optimization objective into a scoring program. Equation (4) gives one baseline normalization scheme: assume positive objective values (shifted if needed), then divide the signed improvement over the baseline by the larger of the two objective values. The sign measures submission minus baseline for maximization and the reverse for minimization. No improvement, crashes, timeouts, and unparseable output all score zero; positive improvements score below 1. Not every task uses this formula.

The agents cross-check against the same sampled solutions: the test-case agent reviews inputs associated with run failures or parsing problems, while the verifier agent reviews scores that cluster too tightly or order solutions implausibly. Candidates are dropped if validation does not converge within the round limit. Section 3.3 reports that about 10% of candidates **entering this stage** produce a validated test–verifier pair. Passing these checks does not guarantee that every score is correct.

**4. Execution divergence reranking: check which tests distinguish the solutions**

For each validated task, collect the scores of solution $s_i$ on $m$ tests into $\mathbf q_i$. Equation (3) reranks candidates by the average pairwise root-mean-square score difference:

$$
\hat d_{\mathrm{exec}}(c)=\frac{1}{\binom{n}{2}}\sum_{i<j}\frac{\lVert\mathbf q_i-\mathbf q_j\rVert_2}{\sqrt m}.
$$

This proxy depends on the test distribution and scoring scale; it is not the probability of different strategies. Similar algorithms can diverge on hard cases after parameter changes, while different algorithms can score similarly on a given suite. Algorithm 1 truncates the pool with the semantic estimate and then selects the top $N_{\text{final}}$ by the execution estimate; it does not add them into a combined score.

### A Worked Example

The string construction task in Appendix §7.1 asks for a small program that generates all target strings. Instead of Equation (4), it scores the ratio of baseline cost to submission cost, with a cap. For `haha`, `ahaha`, and `hahahaha`, constructing the targets separately costs 20 under the baseline; the example that reuses intermediate strings costs 8 and reaches the task's score cap of $2\times10^6$. Program validity can be checked directly, while valid programs can still be ranked by cost. Hitting the score cap does not prove the cost is minimal.

### Loss & Training

Section 4.1 reports 4 synthesis rounds: each samples 1,000 seeds from the pool and 10 solutions per candidate, with $N_{\text{div}}=100$ and $N_{\text{final}}=50$, for 200 resulting tasks. The paper does not explain how the roughly 10% validation yield in §3.3 reconciles with producing 50 tasks per round, so those figures do not establish how many environments must be built per round.

Training uses single-turn Group Relative Policy Optimization (GRPO) in veRL with continuous verifier rewards. Both models train for 100 steps, with evaluation every 10 steps, rollout batch size 8, and group size 8. The 9B model uses a learning rate of $10^{-6}$, up to 16,000 response tokens, and 8 A100 GPUs; the 27B model uses $5\times10^{-7}$, up to 32,000 response tokens, and 32 H200 GPUs.

## Key Experimental Results

### Main Results

FrontierCS evaluates only its 172 local algorithmic problems on a 0–100 score scale. ALE-bench uses 10 ALE-bench-lite tasks and reports Elo-rating-based performance, not percentages. In Table 1, Avg@5 averages five samples per problem and Best@5 takes the highest; the best checkpoint is reported separately for each metric and need not be the same step. The 172 human-curated FrontierCS training tasks overlap with evaluation on that benchmark. The 40 human-curated ALE-bench training tasks use public tests for rewards and overlap with ALE-bench-lite at the task level. The ALE-bench and random-reward training baselines are not reported for 27B.

| Model & Training Data | FrontierCS (Avg@5) | FrontierCS (Best@5) | ALE-bench (Avg@5) | ALE-bench (Best@5) |
|---|---|---|---|---|
| **Qwen3.5-9B** | | | | |
| Base (No RL) | 1.80 | 5.00 | 327.22 | 327.22 |
| FrontierCS (172 human-curated problems) | 11.17 | 16.29 | 558.49 | 762.28 |
| ALE-bench (40 human-curated problems) | 10.64 | 15.70 | 657.40 | 750.15 |
| **FrontierSmith (200 synthetic problems)** | **10.62** | **15.73** | **633.58** | **782.30** |
| HardTests (200 closed-ended problems, binary rewards) | 5.38 | 11.19 | 397.18 | 512.83 |
| Random Reward (172 FrontierCS problems, random rewards) | 3.04 | 6.93 | 376.82 | 466.73 |
| **Qwen3.5-27B** | | | | |
| Base (No RL) | 7.70 | 13.91 | 352.52 | 498.00 |
| FrontierCS (172 human-curated problems) | 13.98 | 21.92 | 543.80 | 843.80 |
| **FrontierSmith (200 synthetic problems)** | **19.82** | **29.38** | **661.64** | **938.10** |
| HardTests (200 closed-ended problems, binary rewards) | 11.20 | 18.37 | 529.12 | 922.50 |

### Ablation Study

Figure 4 compares three Qwen3.5-9B training configurations with 200 problems each. No Filter removes both coarse screening and idea-divergence filtering but still builds test infrastructure, so the gap cannot be attributed to divergence ranking alone. The table uses the precision reported in §4.3.

| Training Configuration | FrontierCS (Avg@5) | ALE-bench (Avg@5) |
|---|---|---|
| FrontierSmith full pipeline | 10.62 | 633.6 |
| No Filter: neither coarse nor divergence filtering | 8.57 | 564.4 |
| HardTests: original closed-ended problems, binary rewards | 5.38 | 397.2 |

Section 4.3 separately tests the coarse screen: 9 of 100 closed-ended HardTests problems were incorrectly retained (9% false-positive rate), and 19 of 100 open-ended FrontierCS problems were incorrectly rejected (19% false-negative rate). The divergence analysis in Figure 5 uses 10 tasks per source and 10 sampled solutions per task. The semantic estimates for FrontierSmith, FrontierCS, and HardTests are 0.42, 0.40, and 0.14. Their execution estimates are 0.14, 0.11, and 0.08, with ALE-bench at 0.24. This supports divergence as a screening signal, not a guarantee for arbitrary task sets or solvers.

### Key Findings

- **Gains over the base models**: In Table 1, 9B gains 8.82 FrontierCS score points and 306.36 ALE-bench rating-based performance points on Avg@5; 27B gains 12.12 and 309.12, respectively.
- **The comparison with human-curated data depends on the metric**: 9B trails the in-domain training baselines on FrontierCS Avg@5 (10.62 vs. 11.17) and ALE-bench Avg@5 (633.58 vs. 657.40), but has the highest ALE-bench Best@5 among 9B runs (782.30). The 27B model exceeds the FrontierCS-trained baseline on both benchmarks. Different task sources and counts prevent a general claim that synthesis beats human curation.
- **Filtering and reward controls**: Removing both filters lowers FrontierCS Avg@5 by 2.05 points. Synthetic training also beats closed-ended HardTests and the 9B random-reward control on FrontierCS tasks. Neither control changes only the reward on the same synthetic tasks, so it cannot isolate the separate causal effects of formulation and reward.
- **Long-horizon behavior is evaluated separately**: Figure 5 uses the same 40 tasks and three coding agents in Harbor, reporting geometric means of turns and tokens for each task-source/agent pair. Claude SDK reaches 113 turns and about 6.3 million tokens on FrontierSmith; all three agents exceed 100 turns and 3 million tokens on ALE-bench. HardTests and FrontierCS stay short-horizon in this experiment. These are behavior measures, not accuracy or training trajectories from single-turn GRPO.

## Highlights & Insights

- **A learning signal without a known optimum**: Even a simple baseline gives the verifier a reference for separating different feasible solutions. The score measures improvement over that reference on the given tests, not distance to the global optimum.
- **Reserve environment construction for promising tasks**: Semantic ranking needs no tests or verifier. Execution reranking then checks whether the resulting tests can actually observe differences in performance. The two stages answer different questions.

## Limitations & Future Work

- **Self-contained algorithmic tasks only**: The pipeline uses standard text input and output. It does not cover engineering tasks that depend on cloud services, GPU kernel tuning, or multi-file repositories; those would also require reproducible execution environments.
- **Single-turn rather than multi-turn training**: The paper runs only 100 steps of single-turn GRPO and does not test whether allowing multiple tool interactions during training improves the policy.
- **Filtering depends on the sampled solver and test suite**: High divergence can reflect implementation or parameter differences, while low divergence can reflect solver preferences. Cross-checks cover the sampled solutions and generated tests, so shared blind spots remain possible.

## Related Work & Insights

- **vs HardTests / CodeContests+**: These works extend test coverage for closed-ended tasks whose outcomes remain pass/fail. FrontierSmith also reformulates problems and builds verifiers that compare feasible solutions by quality.
- **vs NP-Engine**: NP-Engine uses ten hand-selected classes of NP-hard problems with hand-built verifiers. FrontierSmith reformulates seed problems and generates their verifiers, but does not establish that it can generalize to arbitrary seeds or domains.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates formulation-level mutations from closed seeds and introduces the idea divergence metric.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates across multiple model scales (9B/27B), compares against human benchmarks and negative controls, and analyzes long-horizon agent dynamics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formalization of formulation tuples, clear algorithmic pseudo-code, and cohesive presentation.
- Value: ⭐⭐⭐⭐⭐ Solves the critical training data scarcity for open-ended, continuous-reward programming tasks in LLM research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] MLR-Bench: Evaluating AI Agents on Open-Ended Machine Learning Research](../../NeurIPS2025/code_intelligence/mlr-bench_evaluating_ai_agents_on_open-ended_machine_learning_research.md)
- [\[AAAI 2026\] Why Do Open-Source LLMs Struggle with Data Analysis? A Systematic Empirical Study](../../AAAI2026/code_intelligence/why_do_open-source_llms_struggle_with_data_analysis_a_systematic_empirical_study.md)
- [\[ICML 2026\] SWE-rebench V2: Language-Agnostic SWE Task Collection at Scale](../../ICML2026/code_intelligence/swe-rebench_v2_language-agnostic_swe_task_collection_at_scale.md)
- [\[ICLR 2026\] An Agentic Framework with LLMs for Solving Complex Vehicle Routing Problems](../../ICLR2026/code_intelligence/an_agentic_framework_with_llms_for_solving_complex_vehicle_routing_problems.md)
- [\[NeurIPS 2026\] Solver-Aware Decompositions for Programming-by-Example: When Dividing Requires Knowing How to Conquer](https://en.papernotes.org/NeurIPS2026/code_intelligence/solver-aware_decompositions_for_programming-by-example_when_dividing_requires_kn/)

</div>

<!-- RELATED:END -->
