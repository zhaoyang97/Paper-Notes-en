---
title: >-
  [Paper Note] Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling
description: >-
  [ICLR 2027][LLM Reasoning][Test-Time Scaling] PGLA introduces Condorcet-inspired pairwise confidence comparisons into sampling-based LLM answer aggregation via a KL-regularized objective, yielding a closed-form plug-and-play logit adjustment that improves accuracy by ~2% across 10 benchmarks and 7 models.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Test-Time Scaling
  - Pairwise Comparison
  - Logit Adjustment
  - Self-Consistency
date: 2026-12-19
content_hash: eea22720eda54238
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/) for clean math rendering, diagrams, and cross-venue search.

# Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling

**Conference**: ICLR 2027  
**arXiv**: [2610.18583](https://arxiv.org/abs/2610.18583)  
**OpenReview**: [https://openreview.net/forum?id=3jRtNUf9T6](https://openreview.net/forum?id=3jRtNUf9T6)  
**Area**: LLM Reasoning  
**Keywords**: Test-Time Scaling, Pairwise Comparison, Logit Adjustment, Self-Consistency, Confidence Aggregation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/](https://en.papernotes.org/ICLR2027/llm_reasoning/compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/)  

## TL;DR
Inspired by the Condorcet principle in social choice theory, this paper introduces Pairwise-Guided Logit Adjustment (PGLA), a plug-and-play framework that compares path confidences across competing answers and fuses the resulting comparative advantage with any base voting distribution via a closed-form KL-regularized logit adjustment, gaining ~2% accuracy across 10 benchmarks and 7 models while enabling online early stopping that cuts sampling cost by 50%–75%.

## Background & Motivation
Sampling-based test-time scaling has become a standard lever for improving LLM reasoning by drawing multiple reasoning paths for the same query and aggregating their evidence into a single prediction. Existing aggregators fall into three main families: Best-of-$N$ picks the answer of the single highest-confidence path, Self-Consistency (SC) selects the most frequent answer by majority vote, and confidence-based voting methods (such as Self-Certainty, DeepConf, and RPC) weight or filter path contributions within each answer group. Viewed through a path–answer evidence matrix where each path populates only the column of its output answer, all three families operate strictly inside each answer's diagonal block—taking its maximum, size, or weighted sum—without explicitly modeling head-to-head comparisons between competing candidates.

Relying solely on intra-group statistics leaves a major blind spot. As captured by the Condorcet principle in social choice theory, the plurality winner with the most first-choice votes can still lose to a rival in direct pairwise comparisons, and identical majority-vote counts can correspond to completely different pairwise outcomes. The authors show this failure mode is pervasive in LLM reasoning: across three math-specialized models and three benchmarks, 69.87%–91.62% of recoverable SC errors (candidate pools containing at least one correct path) exhibit an incorrect answer receiving at least as many votes as the correct answer while paths supporting the correct answer systematically outscore it in pairwise confidence comparisons. Yet each sampled path only reveals its top-1 answer and a scalar confidence rather than a complete preference ranking over all candidates, preventing naive application of Condorcet voting, whereas abandoning vote counts altogether (Best-of-$N$) exposes selection to isolated high-confidence errors.

This paper bridges the gap by reconstructing an approximate answer-level preference structure from cross-answer confidence comparisons and reconciling it with voting support through distribution regularization. **Core idea: compute an opponent-weighted comparative advantage from pairwise confidence comparisons across answer groups and combine it with any base voting distribution under a KL-regularized objective, yielding a closed-form logit adjustment $\log s_u^{\mathsf{PGLA}} = \log s_u^{\mathcal{V}} + s_u^{\mathrm{Pair}}$ that corrects voting errors without overriding strong consensus.**

## Method

### Overall Architecture
Given $K$ sampled reasoning paths with their extracted answers and scalar confidence scores, PGLA operates as a training-free, plug-and-play post-processing layer on top of any voting-based aggregator (such as SC, confidence-weighted SC, DeepConf-Filter, Borda, or external PRM voting). It first constructs a cross-answer pairwise comparison matrix from path confidences and summarizes it into an opponent-weighted comparative advantage per candidate; next, it solves a KL-regularized objective in closed form to add this comparative advantage directly to the base voting logits; finally, an exact sorting-and-prefix-sum implementation lowers complexity to $O(K \log K + U)$ and extends naturally to online early-stopping sampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sampled Path Pool<br/>answers and confidence scores"] --> B["Base Voting Aggregator<br/>compute voting support per answer"]
    A --> C["Pairwise Confidence Comparisons & Weighted Comparative Advantage<br/>cross-group matrix and opponent weighting"]
    B --> C
    B --> D["KL-Regularized Fusion & Closed-Form Logit Adjustment<br/>add comparative advantage to voting logits"]
    C --> D
    D --> E["Exact Prefix-Sum Acceleration & Online Early-Stopping Extension<br/>O(K log K) sorting or stability stopping"]
    E --> F["Final Selected Answer"]
```

### Key Designs

**1. Pairwise Confidence Comparisons & Weighted Comparative Advantage: Reconstructing latent candidate preferences from single-answer paths**

Because each sampled reasoning path outputs only its first-choice answer and a scalar confidence (internal PPL, Self-Certainty, DeepConf, or external PRM score), its ranking over alternative answers is unobserved. PGLA approximates these missing preferences by comparing path confidences across distinct answer groups. Letting $C_u$ denote the set of paths producing answer $u$, the pairwise comparison entry $Y_{uv} \in [-1, 1]$ between two distinct candidates $u \neq v$ averages the sign of confidence differences over all cross-group path pairs:

$$Y_{uv} = \frac{1}{|C_u||C_v|} \sum_{i \in C_u} \sum_{j \in C_v} \operatorname{sgn}(p_i - p_j)$$

A positive $Y_{uv}$ indicates that paths supporting $u$ more often achieve higher confidence than paths supporting $v$. Rather than averaging $Y_{uv}$ uniformly—which would treat beating a single-vote outlier on par with beating a major contender—PGLA weights each opponent $v$ by its share of the remaining base voting support $s_v^{\mathcal{V}}$ to form the answer-level comparative advantage $s_u^{\mathrm{Pair}} \in [-1, 1]$:

$$s_u^{\mathrm{Pair}} = \sum_{v \neq u} \pi_{v \mid u} Y_{uv}, \qquad \pi_{v \mid u} = \frac{s_v^{\mathcal{V}}}{\sum_{k \neq u} s_k^{\mathcal{V}}}$$

Using the sign function $\operatorname{sgn}(\cdot)$ instead of raw confidence margins makes the comparison invariant to monotone rescaling across different confidence metrics and shields it from extreme outlier scores. The comparative aggregation rule itself is modular and can be swapped with uniform averaging, Copeland, or Maximin rules without altering the rest of the pipeline.

**2. KL-Regularized Fusion & Closed-Form Logit Adjustment: Balancing majority consensus against pairwise confidence evidence**

Relying on $s_u^{\mathrm{Pair}}$ alone ignores how many paths back each answer, leaving it vulnerable to Case I errors where an incorrect candidate has a single unusually high-confidence path; conversely, pure voting suffers from Case II errors where a wrong majority outvotes a higher-confidence correct minority. PGLA reconciles both signals by optimizing an adjusted distribution $\bar{\mathbf{s}}$ over candidate answers that maximizes expected comparative advantage while staying close in KL divergence to the normalized base voting distribution $\bar{\mathbf{s}}^{\mathcal{V}}$:

$$\bar{\mathbf{s}}^{\mathsf{PGLA}} = \arg\max_{\bar{\mathbf{s}}} \left[ \sum_{u \in \mathcal{A}} \bar{s}_u s_u^{\mathrm{Pair}} - D_{\mathrm{KL}}\!\left(\bar{\mathbf{s}} \,\|\, \bar{\mathbf{s}}^{\mathcal{V}}\right) \right]$$

Proposition 3.1 proves that under positive voting support, this objective is strictly concave with a unique closed-form maximizer $\bar{s}_u^{\mathsf{PGLA}} \propto s_u^{\mathcal{V}} \exp(s_u^{\mathrm{Pair}})$. Taking logarithms yields an additive rule in logit space:

$$\log\!\left(s_u^{\mathsf{PGLA}}\right) = \log\!\left(s_u^{\mathcal{V}}\right) + s_u^{\mathrm{Pair}}$$

This form directly mirrors classical post-hoc Logit Adjustment from long-tailed classification, replacing class-prior offsets with pairwise comparative advantages. It induces an explicit overturning condition: a lower-voted answer $u$ overtakes $v$ if and only if $s_u^{\mathrm{Pair}} - s_v^{\mathrm{Pair}} > \log(s_v^{\mathcal{V}} / s_u^{\mathcal{V}})$. Consequently, close voting races are easily resolved by pairwise confidence, whereas overturning an overwhelming majority requires disproportionately strong comparative evidence. Under unweighted SC, the authors further prove that $s_u^{\mathrm{Pair}} = (2\bar{R}_u - K - 1)/(K - |C_u|)$ (where $\bar{R}_u$ is the mean ascending confidence rank of paths in $C_u$), clarifying its exact relationship to Borda rank voting while keeping the ordering as a bounded correction term rather than an unbounded rank sum.

**3. Exact Prefix-Sum Acceleration & Online Early-Stopping Extension: Sub-millisecond overhead and dynamic sampling savings**

Direct evaluation of all cross-answer path pairs requires $O(K^2)$ time. Recognizing that every path in the same answer group shares the same per-path comparison weight $w_i = s_{a_i}^{\mathcal{V}} / |C_{a_i}|$—causing all within-group signed comparisons to cancel by antisymmetry—the authors sort all $K$ confidence scores once, group ties into blocks, and use prefix and suffix sums of block weights to compute every path's net winning margin $d_i$, followed by a group-wise reduction. This yields the exact same $s_u^{\mathrm{Pair}}$ in $O(K \log K + U)$ time and $O(K + U)$ memory, cutting median CPU latency at $K=128$ from 108.3 μs to 60.3 μs ($1.80\times$ speedup), which is negligible relative to autoregressive generation.

To reduce inference compute directly, PGLA also extends to online sampling. As reasoning paths arrive, PGLA updates $s_{u,j}^{\mathsf{PGLA}}$ every 8 paths on the observed prefix and tracks the unique highest-scoring answer. Sampling terminates as soon as the unique leader remains unchanged for $L=3$ consecutive updates (ties reset the streak, making $K=24$ the earliest stopping point), allowing the same label-free stopping rule to be paired with both Online SC and Online SC + PGLA.

### A Worked Example
Consider a math problem where 5 paths are sampled under unweighted SC: an incorrect answer $A$ appears 3 times with confidences $\{0.40, 0.45, 0.50\}$, while the correct answer $B$ appears 2 times with confidences $\{0.80, 0.85\}$. Majority voting selects $A$ ($3 > 2$). In cross-group comparisons, both paths for $B$ outscore all three paths for $A$, giving $Y_{BA} = +1$ and $Y_{AB} = -1$, hence $s_B^{\mathrm{Pair}} = +1$ and $s_A^{\mathrm{Pair}} = -1$. Applying the logit adjustment gives $\log s_A^{\mathsf{PGLA}} = \ln 3 - 1 \approx 0.099$ versus $\log s_B^{\mathsf{PGLA}} = \ln 2 + 1 \approx 1.693$; because the comparative margin $2$ exceeds $\ln(3/2) \approx 0.405$, PGLA flips the decision to the correct answer $B$ (resolving Case II).

Conversely, in a Case I scenario where the correct answer $A$ receives 10 votes and a wrong outlier $B$ receives 1 vote with the single highest confidence, $B$ still achieves the maximum possible comparative margin $s_B^{\mathrm{Pair}} - s_A^{\mathrm{Pair}} = 2$. However, $\ln(10/1) \approx 2.303 > 2$, so $\log s_A^{\mathsf{PGLA}} \approx 1.303$ stays above $\log s_B^{\mathsf{PGLA}} = 1.000$, protecting the majority consensus from a lone confident mistake.

## Key Experimental Results

### Main Results
Evaluations span 10 challenging benchmarks—competition math (AIME24, AIME25, HMMT25, historical AIME, MATH, MathOdyssey), graduate STEM reasoning (GPQA-D), and code generation (HumanEval, MBPP, LiveCodeBench V6, plus EvalPlus strengthened suites)—across 7 backbones (Qwen3-1.7B/4B/8B/32B, InternLM2-Math-Plus-1.8B/7B, and DeepSeek-Math-RL-7B). With internal confidence scores, PGLA improves accuracy by roughly 2% on average over voting baselines across 33 model–benchmark settings. Representative Qwen3 reasoning-mode results ($K=32$) are summarized below:

| Model & Method | AIME24 | AIME25 | HMMT25 | GPQA-D | HumanEval | MBPP | LiveCodeBench |
|---|---|---|---|---|---|---|---|
| **Qwen3-1.7B** SC | 69.50 | 47.33 | 27.00 | 44.44 | 83.84 | 83.07 | 29.90 |
| **Qwen3-1.7B** SC + PGLA (DeepConf) | **75.00** | 51.33 | 30.00 | 46.72 | **88.11** | 85.45 | 34.29 |
| **Qwen3-1.7B** DeepConf-Filter (90%) | 70.33 | 50.67 | 27.00 | 44.44 | 86.28 | 85.19 | 33.90 |
| **Qwen3-1.7B** DeepConf-Filter + PGLA | **75.00** | **52.33** | **33.67** | **47.22** | 87.50 | **85.71** | **34.48** |
| **Qwen3-4B** SC | 80.00 | 76.33 | 51.50 | 58.25 | 93.60 | 93.92 | 41.71 |
| **Qwen3-4B** SC + PGLA (Self-Certainty) | 82.00 | 78.67 | **55.67** | **61.28** | 95.73 | **94.31** | **48.00** |
| **Qwen3-4B** DeepConf-Filter (90%) | 80.00 | 78.67 | 52.67 | 58.59 | 94.66 | 94.23 | 47.24 |
| **Qwen3-4B** DeepConf-Filter + PGLA | **83.33** | **79.00** | **55.67** | 61.11 | **96.04** | 94.29 | 47.43 |
| **Qwen3-8B** SC | 81.50 | 75.67 | 55.94 | 63.22 | 93.90 | 94.71 | 44.57 |
| **Qwen3-8B** SC + PGLA (DeepConf) | 86.67 | **79.67** | 58.67 | **64.98** | 96.14 | 95.68 | 49.90 |
| **Qwen3-8B** SC + PGLA (Self-Certainty) | 86.00 | 76.67 | 60.00 | 64.31 | **96.54** | **96.12** | **52.38** |
| **Qwen3-8B** DeepConf-Filter (90%) | 81.67 | 78.00 | 59.00 | 63.30 | 94.31 | 94.97 | 49.14 |
| **Qwen3-8B** DeepConf-Filter + PGLA | **87.00** | 79.33 | **61.67** | 64.31 | 96.14 | 95.68 | 49.90 |

Gains scale to Qwen3-32B as well, where PGLA lifts SC on HMMT25 from 59.50% to 65.00% (with Self-Certainty) and DeepConf-Filter (90%) from 64.00% to 65.00%. On the three math-specialized backbones using PPL confidence (MATH $K=64$; MathOdyssey and AIME $K=128$), PGLA delivers an average accuracy gain of +1.96% while reducing Expected Calibration Error (ECE) by 1.42% across SC, Weighted SC, Adaptive SC, and RPC. With an external process reward model (Qwen2.5-Math-PRM-7B), PGLA raises full-budget average accuracy from 33.98% to 35.51% on PRM-Weighted SC and from 34.30% to 35.55% on PRM-RPC.

### Ablation Study
The first table compares alternative comparative-advantage rules on InternLM2-Math-Plus-7B under SC, and the second reports online early-stopping efficiency on InternLM2-Math-Plus-1.8B and 7B:

| Config (InternLM2-Math-Plus-7B, SC base) | MATH Acc. | MathOdyssey Acc. | AIME Acc. | Avg. Acc. ↑ | Avg. ECE ↓ | Note |
|---|---|---|---|---|---|---|
| Base SC | 50.57 | 28.30 | 9.40 | 29.42 | 11.08 | Majority voting only |
| + PGLA (Voting-Weighted, default) | **53.99** | **35.30** | 9.95 | **33.08** | 9.90 | Highest macro-avg across 3 models (29.06%) |
| + PGLA (Uniform) | 53.72 | 33.62 | 10.04 | 32.46 | **9.02** | Macro-avg 28.70%, lowest ECE |
| + PGLA (Copeland) | 52.98 | 34.37 | **10.21** | 32.52 | 9.58 | Sign-only win–loss rule |
| + PGLA (Maximin) | 52.56 | 31.79 | 9.17 | 31.17 | 10.38 | Most conservative, weakest gain |

| Model & Dataset | Full-Budget SC (Acc. / $K$) | Online SC (Acc. / $\bar{K}$) | Online SC + PGLA (Acc. / $\bar{K}$) | Budget Saving |
|---|---|---|---|---|
| InternLM2-1.8B / MATH | 36.48 / 64.0 | 36.38 / 33.4 | **39.32** / **31.5** | 50.8% |
| InternLM2-1.8B / MathOdyssey | 14.57 / 128.0 | 14.47 / 37.4 | **18.20** / **34.5** | 73.1% |
| InternLM2-1.8B / AIME | 2.66 / 128.0 | 2.55 / 45.4 | **2.94** / **38.3** | 70.1% |
| InternLM2-7B / MATH | 50.57 / 64.0 | 50.51 / 30.2 | **53.49** / **29.0** | 54.7% |
| InternLM2-7B / MathOdyssey | 28.30 / 128.0 | 27.79 / 35.3 | **34.19** / **32.0** | 75.0% |
| InternLM2-7B / AIME | 9.40 / 128.0 | 9.04 / 42.0 | **9.50** / **36.3** | 71.7% |

### Key Findings
- **Opponent-weighted aggregation maximizes accuracy while all rules help**: Every comparative-advantage variant outperforms the base voting aggregator in most settings, confirming that cross-answer comparisons drive the core gain. Weighting opponents by voting support prevents noisy single-vote answers from skewing the comparison and achieves the best overall accuracy, whereas uniform averaging slightly improves ECE calibration.
- **Gains grow monotonically with confidence ranking quality**: Controlled permutation of PRM scores shows that on InternLM2-Math-Plus-7B, raising path-level ranking AUC ($\hat{\rho}$) from 0.496 (near random) to 0.729 (unperturbed) shifts PGLA's accuracy delta over PRM-Weighted SC from -0.54% to +2.17%, confirming that any better-than-random confidence signal translates directly into stronger aggregation.
- **Robust across budgets, temperatures, and online stopping**: Gains widen at moderate-to-large sampling budgets ($K=16 \sim 128$) and persist under higher decoding temperatures ($T=1.1, 1.3$). In the online setting, Online SC + PGLA uses fewer paths than Online SC in every benchmark while beating even full-budget SC with 50.8%–75.0% compute savings.

## Highlights & Insights
- **Social-choice framing exposes a concrete blind spot**: Casting existing aggregators as diagonal-block statistics on the path–answer matrix and invoking the Condorcet principle—backed by the empirical finding that 69.87%–91.62% of recoverable SC errors satisfy the Case II condition—gives a crisp, principled diagnosis of why voting fails.
- **Hyperparameter-free closed-form logit adjustment**: Rather than heuristically blending vote counts and confidence scores, KL regularization naturally yields $\log s_u^{\mathcal{V}} + s_u^{\mathrm{Pair}}$, bridging test-time aggregation with post-hoc Logit Adjustment and providing a transparent log-odds threshold for overturning majorities.
- **Drop-in generality with negligible latency**: Because PGLA is agnostic to both the base voting rule (SC, DeepConf-Filter, RPC, Borda) and confidence source (PPL, Self-Certainty, DeepConf, PRM) and runs in $O(K \log K + U)$ time on CPU, it can be transferred directly to multimodal reasoning, code execution clustering, or multi-agent debate voting.

## Limitations & Future Work
- **Dependence on confidence ranking reliability**: Controlled perturbation experiments show that when confidence scores are near-random (AUC $\approx 0.5$) or systematically miscalibrated toward wrong answers, PGLA can slightly hurt accuracy (around -0.5%); moreover, as a reranking rule, it cannot recover queries whose sampled pool contains no correct answer.
- **Fixed unit KL regularization strength**: The objective fixes the tradeoff weight between comparative advantage and KL penalty to 1; adapting this strength dynamically based on estimated confidence reliability or verifier calibration is a natural extension.
- **Requires discrete answer grouping**: Constructing cross-answer path groups assumes responses can be partitioned into equivalence classes (exact normalized answers or execution outputs), so open-ended long-form generation would require semantic clustering or LLM-based equivalence grouping first.

## Related Work & Insights
- **vs DeepConf / Self-Certainty / RPC**: These approaches improve per-path confidence estimation, weighting, or pruning inside each candidate's answer group; PGLA is orthogonal and stacks directly on top of their voting scores to add cross-answer pairwise comparisons, delivering consistent further gains.
- **vs Self-Certainty Borda / Ranked Voting SC**: Borda sums global confidence ranks directly, while Ranked Voting SC prompts each generation to emit an ordered list of candidates; PGLA works with standard single-answer sampling, acts as a bounded log-space correction under SC, and still improves accuracy when layered directly onto Borda.
- **vs Adaptive SC / Early-Stopping SC**: Prior adaptive methods reduce sample count by monitoring majority-vote stability without fixing voting errors; pairing early stopping with PGLA stabilizes around the correct leader sooner, simultaneously improving accuracy and cutting sampling cost.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegant integration of the Condorcet principle and KL regularization into a closed-form test-time logit adjustment.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 10 math, STEM, and code benchmarks, 7 models from 1.7B to 32B, internal and PRM scores, online stopping, and controlled AUC perturbations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, clean derivations, intuitive Case I / Case II analysis, and complete proofs in the appendix.
- Value: ⭐⭐⭐⭐⭐ Training-free, hyperparameter-free, sub-millisecond CPU overhead, and immediately composable with every strong voting and filtering baseline.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] SolverLLM: Solving Optimization Problems via Test-Time Scaling with LLM-Guided Search](../../NeurIPS2025/llm_reasoning/solverllm_leveraging_test-time_scaling_for_optimization_problem_via_llm-guided_s.md)
- [\[ICLR 2026\] CaTS: Calibrated Test-Time Scaling for Efficient LLM Reasoning](../../ICLR2026/llm_reasoning/cats_calibrated_test-time_scaling_for_efficient_llm_reasoning.md)
- [\[ICLR 2027\] Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory](test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory.md)
- [\[NeurIPS 2025\] Atom of Thoughts for Markov LLM Test-Time Scaling](../../NeurIPS2025/llm_reasoning/atom_of_thoughts_for_markov_llm_testtime_scaling.md)
- [\[AAAI 2027\] Test-Time Calibration for Parallel Sampling in LLM Reasoning](../../AAAI2027/llm_reasoning/test-time_calibration_for_parallel_sampling_in_llm_reasoning.md)

</div>

<!-- RELATED:END -->
