---
title: >-
  [Paper Note] Predictable performance is suboptimal, and what it means for model routing
description: >-
  [ICLR 2027][LLM Evaluation][Performance Prediction] Proves that a separate predictor's gain over self-confidence transfers exactly to answer log loss and is bounded by model suboptimality plus added predictor capacity, with the same limit governing two-model cascades.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Performance Prediction
  - Model Routing
  - Confidence Calibration
date: 2026-12-19
content_hash: ba34e9b122cc792c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/predictable_performance_is_suboptimal_and_what_it_means_for_model_routing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/predictable_performance_is_suboptimal_and_what_it_means_for_model_routing/) for clean math rendering, diagrams, and cross-venue search.

# Predictable performance is suboptimal, and what it means for model routing

**Conference**: ICLR 2027  
**arXiv**: [2610.31428](https://arxiv.org/abs/2610.31428)  
**OpenReview**: [https://openreview.net/forum?id=YESnLwnbDF](https://openreview.net/forum?id=YESnLwnbDF)  
**Code**: [https://github.com/socialfoundations/performance-prediction](https://github.com/socialfoundations/performance-prediction)  
**Area**: LLM Evaluation  
**Keywords**: Performance Prediction, Model Routing, Confidence Calibration, Model Suboptimality, Model Cascading  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/predictable_performance_is_suboptimal_and_what_it_means_for_model_routing/](https://en.papernotes.org/ICLR2027/llm_evaluation/predictable_performance_is_suboptimal_and_what_it_means_for_model_routing/)  

## TL;DR
This paper proves theoretically and verifies empirically that a separate performance predictor's advantage over a model's own self-confidence is bounded by the model's suboptimality plus the capacity gain from the predictor's added parameters, and shows that the same bound governs extra weak-model errors captured in two-model cascades, with task-specific finetuning sharply shrinking both advantages.

## Background & Motivation
Large language models span a wide spectrum of capabilities and inference costs, motivating adaptive routing and cascading systems that select a model per query. At the heart of these systems lies performance prediction: estimating whether a candidate model will answer a given query correctly so the system knows when to trust a cheap model and when to escalate to a stronger one. Most existing routing methods (such as RouteLLM, FrugalGPT, learned routers in RouterBench, and standalone correctness assessors) train a separate predictor to outperform simple heuristics like the candidate model's own confidence.

Yet the field has lacked a principled account of where error predictability actually comes from and what it reveals about the candidate model. A key tension sits beneath standard routing setups: if an external predictor can judge a model's correctness more accurately than the model's self-confidence (the probability it assigns to its chosen answer), then feeding that signal back into the model should directly lower its answer prediction loss. Consequently, when a learned predictor beats self-confidence by a wide margin, the gain may reflect the candidate model being far from optimal on the task at its parameter budget—or the predictor injecting substantial extra parameter capacity—rather than an intrinsic advantage of external routing.

This paper formalizes that intuition by treating self-confidence as the baseline and measuring a predictor's advantage in correctness log loss, termed excess predictability. By linking performance prediction to probability recalibration, a neural scaling loss floor, and two-model cascades, the authors unify prediction and routing under a single analytical and empirical lens. **Core idea: any performance predictor that beats a model's self-confidence can be converted via recalibration into an equal reduction in the model's answer log loss, bounding both excess predictability and learned cascade routing gains by the candidate model's suboptimality plus the capacity gain from the predictor's added parameters.**

## Method

### Overall Architecture
Rather than proposing a new routing algorithm, the paper builds a theoretical framework connecting performance prediction, answer-loss improvement, and two-model cascade accuracy, and tests it across 16 open-weight language models (7B–12B) on four benchmarks. The analysis proceeds in three stages: first, a probability recalibration operator shows that any correctness log-loss reduction over self-confidence transfers 1:1 into an answer log-loss reduction; second, assuming a parameter-budgeted scaling floor bounds excess predictability by model suboptimality plus added capacity gain; third, a logit-shift construction reduces any cascade router that captures extra weak-model errors into an effective performance predictor, extending the same bound to two-model cascades.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Candidate model f & query x<br/>Answer distribution and self-confidence"] --> B["Probability Recalibration & Exact Transfer<br/>Replace chosen-answer mass with predictor g"]
    B --> C["Scaling Floor & Suboptimality Bound<br/>Joint budget P+Q caps loss reduction"]
    D["Two-Model Cascade Router r<br/>Decision difference u vs. confidence"] --> E["Cascade-to-Predictor Reduction<br/>Logit shift along u yields predictor g_lambda"]
    E --> C
    C --> F["Empirical Verification Framework<br/>16 models pre/post finetuning & cascades"]
```

### Key Designs

**1. Probability Recalibration & Exact Transfer: turning prediction gains into equal answer-loss reductions**

To formalize what beating self-confidence implies, the authors take a model $f$'s top-probability prediction $\hat{f}(x)$ and define its self-confidence baseline as $f_Z(1|x) = f(\hat{f}(x)|x)$, scoring any performance predictor $g$ by its binary correctness log loss $L_Z(g, f)$. The predictor's advantage over self-confidence is defined as excess predictability, $E(f) = L_Z(f) - L_Z(g, f)$. The authors introduce a minimal recalibration operator $\mathcal{C}_g(f)$ that replaces the probability assigned to $\hat{f}(x)$ with $g(1|x)$ and redistributes the remaining mass $g(0|x)$ across the non-chosen answers in their original relative proportions $f_{\mathrm{Alt}}(y|x)$.

Because recalibration alters only the binary correctness probability while leaving the conditional distribution over alternative answers untouched, decomposing the answer log loss $L_Y$ causes the alternative-answer loss term to cancel identically before and after recalibration, yielding an exact transfer identity (Proposition 1):

$$L_Y(\mathcal{C}_g(f)) = L_Y(f) - \big(L_Z(f) - L_Z(g, f)\big)$$

Thus, any predictor that lowers correctness log loss relative to self-confidence immediately produces a recalibrated model whose answer log loss drops by the exact same amount. Proposition 2 further shows that any model outperforming $\mathcal{C}_g(f)$ in answer loss must either predict $f$'s correctness better than $g$ or predict better among the alternative answers when $f$ is wrong.

**2. Scaling Floor & Suboptimality Bound: decomposing excess predictability into suboptimality and capacity gain**

Exact transfer becomes an upper bound once parameter budgets are accounted for. Motivated by empirical neural scaling laws, the authors assume a task-specific scaling floor $L_Y^*(P)$ representing the lowest achievable answer loss within parameter budget $P$ (Assumption 1), and define a model's suboptimality as $\delta_P(f) = L_Y(f) - L_Y^*(P)$. Recalibrating a budget-$P$ model $f$ with a budget-$Q$ predictor $g$ yields a combined model $\mathcal{C}_g(f)$ using at most $P+Q$ parameters (counting shared weights once and fixed arithmetic as zero parameters), so its loss cannot fall below $L_Y^*(P+Q)$. Combining this floor with exact transfer gives the main bound (Theorem 1):

$$L_Z(f) - L_Z(g, f) \leq \big[L_Y^*(P) - L_Y^*(P+Q)\big] + \delta_P(f)$$

This separates excess predictability into two distinct sources: the capacity gain from expanding the budget by $Q$ parameters along the optimal frontier, and the candidate model's suboptimality $\delta_P(f)$. Under diminishing returns (a convex floor, Corollary 1), when $Q \ll P$ the capacity correction is small and excess predictability is governed essentially by $\delta_P(f)$; conversely, any zero-parameter predictor with positive excess predictability certifies $\delta_P(f) > 0$. Proposition 3 also clarifies that this is an upper bound rather than an equivalence: in multi-class settings, a model can lower its suboptimality by improving its distribution over non-chosen alternatives without changing its maximum excess predictability.

**3. Cascade-to-Predictor Reduction: extending the suboptimality bound to cascade error rates**

In two-model cascades, performance is judged by accuracy at a fixed escalation rate $\rho$ rather than log loss, and a learned router $r$ need not output calibrated probabilities. Comparing a budget-$Q$ router's escalation decision $B_r$ against self-confidence routing $B_f$ at equal rate $\rho$ (with difference $u = B_r - B_f$), the cascade error-rate gap splits cleanly into additional weak-model errors captured minus additional strong-model errors encountered. Since self-confidence routing already maximizes the weak model's own predicted errors captured, any router capturing more true weak-model errors must identify where self-confidence misestimates the true error probability $\epsilon_1(x)$.

The authors turn this routing disagreement into a valid performance predictor $g_\lambda$ by shifting the weak model's error-probability logit along $u(x)$ with strength $\lambda$:

$$\operatorname{logit} g_\lambda(0|x) = \operatorname{logit} f_{1,Z}(0|x) + \lambda u(x)$$

Using the $1/4$ curvature bound of binary log loss (Lemma 1), positive extra weak-error capture guarantees a choice of $\lambda > 0$ with a strictly positive lower bound on excess predictability. Because recalibrating $f_1$ with $g_\lambda$ adds only $Q+2$ parameters (the router plus scalars $\rho$ and $\lambda$), applying Theorem 1 bounds the additional weak-model errors captured (Theorem 2):

$$\mathbb{E}[u \epsilon_1(X)] \leq \sqrt{\min\{\rho, 1-\rho\}\left[\delta_{P_1}(f_1) + L_Y^*(P_1) - L_Y^*(P_1 + Q + 2)\right]}$$

Whenever the learned router encounters at least as many strong-model errors as confidence routing ($\mathbb{E}[u\epsilon_2(X)] \geq 0$, which holds on average in 91 of 118 evaluated model versions), the exact same upper bound applies to the net cascade accuracy gain (Corollary 2).

**4. Empirical Verification Framework: cross-family models, finetuning, and predictor capacity**

To test whether the theoretical upper bound manifests as a strong empirical association, the authors evaluate 16 base and instruction-tuned models (7B–12B) from eight families (Qwen3.5, Gemma 3, Llama 3.1, Apertus, OLMo 3, Falcon3, Mistral 7B, and Mistral-NeMo-Minitron) on four benchmarks under 5-shot evaluation: WinoGrande and CommonsenseQA (option likelihood scoring), plus GSM8K and MMLU-Pro (answer frequencies from 128 sampled solutions per query). Empirical suboptimality $\widehat{\delta}(f)$ is proxied as the gap to the best observed answer log loss among similar-size models on each task.

Each model is then LoRA-finetuned on task data (using gold completions for option-scoring tasks and accepted Qwen3.5-122B-A10B reasoning traces for generation tasks), retaining the 59 model-task pairs whose development accuracy improves (16, 16, 14, and 13 pairs across the four tasks). Separate Qwen3-Embedding predictors (4B main, plus 0.6B and 8B capacity comparisons) are trained from scratch for every model, task, and training stage: taking the question, final answer, option probabilities or sampled frequencies, and one majority-answer trace, a linear head initialized from Platt calibration adjusts the self-confidence logit. Cascades pair each weak model with Qwen3.5-122B-A10B and measure routing advantage $100D$ as the cascade accuracy gain in percentage points averaged over all escalation rates $\rho \in [0, 1]$.

## Key Experimental Results

### Main Results

Summary of 4B predictor correlations and cascade routing advantages across the 59 retained model-task pairs (suboptimality $\widehat{\delta}$ and excess predictability $E$ in nats; routing advantage $100D$ in percentage points):

| Dataset | Retained Pairs | $\widehat{\delta}$ vs. $E$ (Pearson $r$) | $\Delta\widehat{\delta}$ vs. $\Delta E$ ($r$) | $\widehat{\delta}$ vs. $D$ ($r$) | Released $100D$ | Finetuned $100D$ |
|---------|----------------|------------------------------------------|----------------------------------------------|----------------------------------|-----------------|------------------|
| WinoGrande | 16 | 0.98 ($p<0.001$) | 0.99 ($p<0.001$) | 0.79 ($p<0.001$) | 1.38 | 0.18 |
| CommonsenseQA | 16 | 0.98 ($p<0.001$) | 0.99 ($p<0.001$) | 0.66 ($p<0.001$) | 1.09 | 0.18 |
| GSM8K | 14 | 0.93 ($p<0.001$) | 0.78 ($p<0.001$) | 0.91 ($p<0.001$) | 0.52 | 0.20 |
| MMLU-Pro | 13 | 0.65 ($p<0.001$) | 0.49 ($p=0.044$) | 0.82 ($p<0.001$) | 0.94 | 0.07 |

Finetuning reduces answer log loss in all 59 retained pairs, reduces excess predictability in 55 of 59 pairs (14/16 on WinoGrande, 16/16 on CommonsenseQA, 12/14 on GSM8K, and 13/13 on MMLU-Pro), and reduces cascade routing advantage in 53 of 59 pairs. Along the finetuning trajectory of Llama-3.1-8B on CommonsenseQA, self-confidence rapidly catches up to separately retrained 4B predictors, with excess predictability dropping from 0.107 to 0.004 nats.

### Ablation Study

Decomposition of the 4B predictor's cascade routing advantage into weak-model error capture and strong-model error offset (Table 8, percentage points averaged over escalation rates), alongside predictor-capacity comparisons (0.6B, 4B, 8B):

| Dataset | Stage | Net Routing Advantage $100D$ | Extra Weak Errors Captured | Extra Strong Errors Encountered | Weak-Error Term vs. $\widehat{\delta}$ ($r$) |
|---------|-------|------------------------------|----------------------------|---------------------------------|----------------------------------------------|
| WinoGrande | Released | 1.38 | 1.80 | 0.42 | 0.80 (pooled) |
| WinoGrande | Finetuned | 0.18 | 0.21 | 0.03 | — |
| CommonsenseQA | Released | 1.09 | 1.26 | 0.17 | 0.72 (pooled) |
| CommonsenseQA | Finetuned | 0.18 | 0.17 | -0.01 | — |
| GSM8K | Released | 0.52 | 0.59 | 0.07 | 0.91 (pooled) |
| GSM8K | Finetuned | 0.20 | 0.24 | 0.03 | — |
| MMLU-Pro | Released | 0.94 | 1.75 | 0.82 | 0.86 (pooled) |
| MMLU-Pro | Finetuned | 0.07 | 0.94 | 0.87 | — |

### Key Findings
- **Strong-model errors offset much of the routing gain**: Averaged over escalation rates, the strong-error term is nonnegative in 91 of 118 retained model versions, meaning queries escalated by the predictor instead of self-confidence are also harder for the strong model. On MMLU-Pro (where the strong model is 87.6% accurate), finetuned weak models gain 0.94 percentage points from extra weak-error capture but lose 0.87 points to strong-model errors, leaving only a 0.07-point net advantage.
- **Larger predictors help more, but their edge still shrinks after finetuning**: Across 0.6B, 4B, and 8B Qwen3-Embedding backbones, the 0.6B predictor adds little over two-parameter Platt calibration and shows inconsistent correlations on WinoGrande and MMLU-Pro, whereas 4B and 8B models consistently beat Platt calibration. However, finetuning lowers mean excess predictability on every task at all three sizes, and no predictor size beats Platt calibration on average for finetuned WinoGrande models.
- **Associations hold within released models alone**: Restricting to released models still yields strong correlations between empirical suboptimality and excess predictability (1.00, 0.98, 0.89, and 0.49 across the four tasks), confirming that the relationship is not merely an artifact of contrasting pre- and post-finetuning groups. The weaker correlation on MMLU-Pro aligns with Proposition 3, as 10-way choice leaves more room for alternative-answer loss to vary independently of correctness predictability.

## Highlights & Insights
- **Exact transfer ties routing directly to model optimization**: Proposition 1 uses a single conditional-probability decomposition without approximations to show that beating self-confidence is mathematically equivalent to lowering the model's own answer log loss. A large advantage for a lightweight external predictor is therefore often a diagnostic signal that the candidate model is under-optimized on the target task.
- **Clean logit-shift reduction from discrete routing to continuous prediction**: Bridging accuracy-based 0/1 cascade decisions to log-loss bounds via a one-parameter logit shift along $u = B_r - B_f$ and the $1/4$ curvature bound of binary cross-entropy is an elegant technique that unifies performance prediction and selective escalation under a single suboptimality bound.
- **Practical guidance for LLM deployment**: When self-confidence is accessible (via logprobs or sampled-answer agreement) and lightweight task finetuning is feasible, improving the weak model can eliminate most of the value of maintaining a separate learned router. When self-confidence is unavailable (e.g., closed APIs without probabilities), a separate predictor remains valuable primarily for recovering self-confidence, secondarily for exploiting suboptimality or adding capacity.

## Limitations & Future Work
- **Upper bound rather than necessity**: As the authors note, Theorems 1 and 2 establish upper bounds, so reducing answer loss does not guarantee a monotonic drop in excess predictability for every individual model or task, especially when improvements occur in the alternative-answer distribution.
- **Dependence on strong-model error sign for full cascade bounds**: Theorem 2 strictly bounds extra weak-model errors captured; carrying that bound over to net cascade accuracy (Corollary 2) requires the strong-error term to be nonnegative. Routers explicitly trained to predict the performance gap between strong and weak models could potentially gain by avoiding queries where both models fail.
- **Scope limited to verifiable tasks and a single size band**: Experiments cover objective multiple-choice and math benchmarks with 7B–12B weak models. Extending the suboptimality framework to open-ended generation (where answer log loss and self-confidence are harder to define) and multi-model non-cascade routing remains open.

## Related Work & Insights
- **vs RouteLLM / FrugalGPT / RouterBench**: Prior routing work focuses on training stronger external routers from preference data, benchmark logs, or reward scores over fixed model pools. This paper questions where those gains originate, demonstrating that much of the advantage over confidence routing on off-the-shelf models stems from task suboptimality and largely disappears once weak models are finetuned.
- **vs Calibration and Multicalibration (Platt, Gopalan et al., Melo et al.)**: Earlier calibration and grouping-loss studies show that correcting predictable errors in risk scores reduces loss and informs deferral. This paper adds parameter-budget accounting and a scaling loss floor, explicitly bounding excess predictability by model suboptimality plus capacity gain and quantifying how task-specific finetuning closes the gap.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Connects performance prediction, probability recalibration, scaling floors, and model cascading in a remarkably clean and counterintuitive theoretical framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 16 models across 8 families and 4 benchmarks before and after finetuning, with 0.6B/4B/8B capacity ablations and weak/strong error decomposition.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined prose with transparent assumptions, exact proofs, and well-aligned empirical figures and tables.
- Value: ⭐⭐⭐⭐⭐ Directly reshapes how practitioners and researchers evaluate learned LLM routers by separating genuine routing value from weak-model suboptimality.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ProactBench: Beyond What The User Asked For](../../NeurIPS2026/llm_evaluation/proactbench_beyond_what_the_user_asked_for.md)
- [\[ICLR 2026\] GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks](../../ICLR2026/llm_evaluation/gdpval_evaluating_ai_model_performance_on_real-world_economically_valuable_tasks.md)
- [\[ICLR 2027\] Does Steering Break Your Model? A Multi-Dimensional Evaluation Suite for LLM Steering Methods](does_steering_break_your_model_a_multi-dimensional_evaluation_suite_for_llm_stee.md)
- [\[NeurIPS 2026\] Soft Contamination Means Benchmarks Test Shallow Generalization](../../NeurIPS2026/llm_evaluation/soft_contamination_means_benchmarks_test_shallow_generalization.md)
- [\[ICLR 2027\] Oracle Gaps in Reliability Coverage: Sampling Noise or Policy Specialization?](oracle_gaps_in_reliability_coverage_sampling_noise_or_policy_specialization.md)

</div>

<!-- RELATED:END -->
