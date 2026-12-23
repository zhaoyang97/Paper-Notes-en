---
title: >-
  [Paper Note] CoCA: Criterion-Aware Credit Assignment for Rubric-Based Reinforcement Learning
description: >-
  [ICLR 2027][Alignment & RLHF][Rubric-Based RL] CoCA decomposes group-relative rubric outcomes into signed criterion credits and allocates them to relevant tokens via criterion-induced JSD shifts, outperforming standard rubric-based RL by +4.2% across seven medicine and science benchmarks.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Rubric-Based RL
  - Credit Assignment
  - GRPO
date: 2026-12-19
content_hash: c43e4479b034c13b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# CoCA: Criterion-Aware Credit Assignment for Rubric-Based Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.17733](https://arxiv.org/abs/2610.17733)  
**OpenReview**: [https://openreview.net/forum?id=BzSjz4MgZ3](https://openreview.net/forum?id=BzSjz4MgZ3)  
**Code**: [https://github.com/gczhu/CoCA](https://github.com/gczhu/CoCA)  
**Area**: LLM Alignment  
**Keywords**: rubric-based reinforcement learning, credit assignment, GRPO, LLM post-training, open-ended QA  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/](https://en.papernotes.org/ICLR2027/llm_alignment/coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/)  

## TL;DR
To resolve the mismatch between fine-grained rubric evaluation and coarse response-level updates in open-ended RL, CoCA decomposes group-relative outcomes into signed criterion-level credit budgets and allocates them across tokens using criterion-induced next-token Jensen-Shannon divergence (JSD), achieving a +4.2% average gain over standard rubric-based RL across seven medicine and science benchmarks.

## Background & Motivation
Scaling reinforcement learning (RL) to open-ended domains such as medical consultation and scientific explanation remains a core bottleneck in large language model (LLM) post-training. Unlike verifiable math or coding tasks with deterministic checks, open-ended responses admit diverse valid solutions and require multidimensional quality assessment. Rubrics address this by breaking response quality into explicit, weighted, independently assessable criteria. Yet standard rubric-based RL pipelines (such as RaR) aggregate criterion-level LLM-judge scores into a single scalar reward and broadcast the resulting GRPO response-level advantage uniformly to every token. This creates a structural mismatch: evaluation is fine-grained, while policy learning is coarse. Two responses with opposite criterion strengths can receive identical scalar rewards as opposing criteria cancel out, and a positive response-level advantage will inadvertently reinforce criterion-violating spans while a negative advantage suppresses criterion-satisfying spans—a credit conflict observed on 54.6% of medical rollouts and 50.4% of science rollouts.

Recent work attempts to recover token-level supervision via rubric-conditioned on-policy self-distillation (OPSD), where the policy acts as its own teacher conditioned on the rubric as privileged context and minimizes reverse-KL divergence on its own rollouts, either standalone or as an auxiliary loss to GRPO. However, the authors show both empirically and theoretically that OPSD degrades reward in both settings. Even when a rubric-conditioned teacher generates higher-quality responses overall, matching its next-token distribution locally does not guarantee higher criterion satisfaction: OPSD decides what to reinforce or suppress from teacher-student log-probability differences rather than observed criterion outcomes. When the covariance between the matching signal and true reward under the student policy is negative, reducing the KL loss strictly lowers expected reward, with logit-level gradient misalignment occurring on roughly 49% of criterion-token pairs.

This diagnosis motivates reframing privileged rubric information from a source of imitation targets to a relevance cue for credit allocation. **Core idea: decouple credit determination from credit allocation by using group-relative rubric outcomes to establish a signed credit budget per criterion (credit grounding), and using the magnitude of criterion-induced next-token JSD shifts as an unsigned relevance cue to redistribute each criterion's budget across tokens (credit resolution), aggregating the resolved credits into outcome-grounded, token-level advantages for GRPO.**

## Method

### Overall Architecture
CoCA replaces the response-level advantage computation in standard rubric-based GRPO with a criterion-aware credit assignment pipeline consisting of credit grounding, Top-K criterion selection, criterion-conditioned credit resolution, and token-level advantage aggregation. For each prompt and rubric, the frozen rollout policy samples a group of responses that an LLM judge grades against every criterion. CoCA linearly decomposes each response's group-relative advantage into signed criterion-level credit budgets, selects up to $k$ criteria with the largest absolute budgets, performs criterion-conditioned forward passes to measure token relevance via next-token distribution shifts, and sums the redistributed credits into token-level advantages for GRPO optimization without any auxiliary distillation loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt + Rubric<br/>Sample G rollouts from frozen policy"] --> B["LLM Judge Evaluation<br/>Binary criterion satisfaction matrix"]
    B --> C["Credit Grounding<br/>Group-relative signed criterion budgets"]
    C --> D["Top-K Criterion Selection<br/>Pick up to k largest |A_ij| criteria"]
    D -->|Selected criteria| E["Criterion-Conditioned Credit Resolution<br/>Compute JSD shift & Softmax weights"]
    D -->|Unselected criteria| F["Keep uniform weight 1"]
    E --> G["Token-Level Advantage Aggregation<br/>Sum resolved criterion credits"]
    F --> G
    G --> H["GRPO Policy Update<br/>Replace scalar advantage A_i"]
```

### Key Designs

**1. Credit Grounding: Lossless decomposition of response advantages into signed criterion budgets**

Standard rubric-based RL collapses multidimensional evaluations into a single scalar reward before computing group-relative advantages, discarding which specific criteria drove a response up or down. Adopting Dr. GRPO's variance-unnormalized centering, CoCA exploits linearity to decompose the response-level advantage $A_i$ exactly into weighted criterion-level deviations from the rollout group mean:

$$A_{ij} = \frac{s_j (z_{ij} - \bar{z}_j)}{\sum_{\ell: s_\ell > 0} s_\ell}, \qquad A_i = \sum_{j=1}^M A_{ij}$$

where $s_j$ is the signed point value of criterion $j$ (supporting negative pitfall penalties), $z_{ij} \in \{0,1\}$ indicates whether rollout $i$ satisfies criterion $j$, and $\bar{z}_j$ is the group mean score on criterion $j$. Each criterion thus receives an outcome-grounded credit budget with an explicit sign—positive when outperforming the group average and negative when underperforming. Even when opposing criteria cancel out to yield $A_i = 0$, their individual budgets $A_{ij}$ remain nonzero and preserve actionable learning signals.

**2. Top-K Criterion Selection: Focusing conditioned forward passes on the most salient strengths and weaknesses**

Because each prompt carries an average of 7.5 rubric criteria, running a separate criterion-conditioned forward pass for every criterion on every rollout would incur substantial overhead. CoCA restricts nonuniform credit resolution to the set $\mathcal{S}_i$ containing up to $k$ criteria with the largest nonzero credit magnitudes $|A_{ij}|$ (default $k=2$), while keeping uniform token weights (all ones) for unselected criteria. This focuses computation on the response's most pronounced strengths and weaknesses relative to the group, requiring at most $k$ extra forward passes per rollout and keeping credit assignment to just 3.7% of total per-step runtime.

**3. Criterion-Conditioned Credit Resolution: Allocating signed budgets via unsigned JSD relevance cues**

To identify which tokens in a rollout are responsible for a selected criterion $c_j$, CoCA appends $c_j$ as privileged context to the final user message (selecting a positive-requirement or pitfall-avoidance prompt template based on the sign of the original point value $s_j$, independent of the sign of $A_{ij}$) and compares the frozen rollout policy's next-token distributions with and without criterion conditioning. Rather than imitating the conditioned distribution as in OPSD, CoCA measures the symmetric, bounded Jensen-Shannon divergence (JSD) with gradients detached and converts it into positive, mean-one token weights:

$$d_{ij,t} = \operatorname{sg}\!\left[D_{\mathrm{JS}}\!\left(\pi_{\theta_{\mathrm{old}}}(\cdot \mid h_{i,t}) \,\|\, \pi_{\theta_{\mathrm{old}}}(\cdot \mid h_{i,t}(c_j))\right)\right], \qquad \bm{\omega}_{ij} = T_i \operatorname{softmax}(\beta \mathbf{d}_{ij})$$

Using JSD avoids the unbounded extreme scores of asymmetric KL divergences and captures full-vocabulary semantic sensitivity rather than only the directional shift of the sampled token. Multiplying $A_{ij}$ by $\bm{\omega}_{ij}$ strictly preserves both the sign and the mean credit budget of criterion $j$. Theoretically (Proposition 3), whenever relevant tokens exhibit a positive mean JSD gap over irrelevant tokens—verified empirically on 98.8% of 1,000 annotated criterion-response pairs—a moderate concentration parameter $\beta$ guarantees strictly less off-target credit than uniform allocation.

**4. Token-Level Advantage Aggregation: Combining criterion-specific profiles directly into GRPO**

CoCA forms the final token-level advantage by summing the resolved criterion credits across all criteria, which simplifies to adding zero-mean redistribution terms for the selected Top-K criteria onto the baseline response advantage:

$$\widehat{A}_{i,t} = A_i + \sum_{j \in \mathcal{S}_i} A_{ij}\bigl([\bm{\omega}_{ij}]_t - 1\bigr)$$

Because each criterion maintains its own signed budget and distinct token-relevance profile, tokens satisfying one criterion can receive positive credit while tokens violating another criterion in the very same response receive negative credit—even when $A_i = 0$. CoCA plugs $\widehat{A}_{i,t}$ directly into the GRPO objective without any auxiliary teacher-matching loss, eliminating gradient conflicts between imitation and reward optimization.

### Loss & Training
CoCA optimizes the standard Dr. GRPO clipped surrogate objective with the scalar advantage $A_i$ replaced by the fixed token-level advantage $\widehat{A}_{i,t}$:

$$\mathcal{L}_{\mathrm{CoCA}} = -\mathbb{E}_{x \sim \mathcal{D},\, \{y_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\bigl(\rho_{i,t}\widehat{A}_{i,t},\, \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\widehat{A}_{i,t}\bigr)\right]$$

Training omits within-group standard deviation normalization, KL penalty, and entropy regularization ($\text{use\_kl\_loss}=\text{False}$, $\text{entropy\_coeff}=0$). Using Qwen3-8B on `verl` across 8×A100 GPUs, policies are trained for 400 steps with AdamW, constant learning rate $10^{-6}$, weight decay 0.01, batch size 64 prompts, $G=8$ rollouts per prompt, clip ratio $\epsilon=0.2$, $k=2$, and $\beta=5$ for medicine or $\beta=3$ for science, with `gpt-oss-120b` as the default rubric judge.

## Key Experimental Results

### Main Results
Evaluated on seven in-domain and out-of-domain medical and scientific benchmarks (%) using Qwen3-8B as the base model and `gpt-oss-120b` as the judge:

| Method | RaR-Med | HealthBench | LLMEval-Med | MedQA | RaR-Sci | ResearchQA | GPQA-D | Avg. | vs. RaR |
|--------|---------|-------------|-------------|-------|---------|------------|--------|------|---------|
| Initial | 54.2 | 41.9 | 51.1 | 72.0 | 67.6 | 50.7 | 49.7 | 55.3 | -5.0 |
| RaR (standard GRPO) | 65.0 | 47.5 | 55.4 | 73.8 | 72.4 | 56.6 | 51.6 | 60.3 | 0.0 |
| OPSD | 44.7 | 30.6 | 48.8 | 69.0 | 65.5 | 47.5 | 46.6 | 50.4 | -9.9 |
| RaR+OPSD | 61.8 | 42.1 | 53.4 | 72.1 | 67.9 | 50.6 | 48.8 | 56.7 | -3.6 |
| RuscaRL | 58.4 | 45.3 | 55.6 | 73.8 | 67.9 | 53.1 | 44.4 | 56.9 | -3.4 |
| POW3R | 66.7 | 49.3 | 55.3 | 72.4 | 72.9 | 58.8 | 52.0 | 61.1 | +0.8 |
| CoRT | 67.1 | 48.0 | 55.7 | 75.9 | 72.6 | 58.1 | 47.7 | 60.7 | +0.4 |
| HeRL | 67.5 | 49.8 | 56.7 | 73.3 | 72.7 | 58.4 | 51.6 | 61.4 | +1.1 |
| **CoCA (Ours)** | **69.8** | **54.3** | **61.8** | **77.6** | **74.2** | **59.6** | **54.4** | **64.5** | **+4.2** |

CoCA maintains consistent gains across additional base models—Qwen3-4B (58.0% vs. 53.9% for RaR) and Olmo3-7B-Instruct-SFT (41.5% vs. 40.2% for RaR)—and under rescoring with `DeepSeek-V4.1-Flash` as an alternative judge (64.8% vs. 61.4% for RaR).

### Ablation Study
Ablation of credit allocation mechanisms, relevance measures, and criterion selection strategies across the seven benchmarks (%):

| Dimension | Config | RaR-Med | HealthBench | RaR-Sci | GPQA-D | 7-Bench Avg. | vs. Full |
|-----------|--------|---------|-------------|---------|--------|--------------|----------|
| Full model | CoCA (JSD + Top-$\|A_{ij}\|$) | 69.8 | 54.3 | 74.2 | 54.4 | 64.5 | 0.0 |
| Allocation | Uniform (equivalent to RaR) | 65.0 | 47.5 | 72.4 | 51.6 | 60.3 | -4.2 |
| Allocation | Shared (averaged weights across criteria) | 67.7 | 50.1 | 72.7 | 52.0 | 61.7 | -2.8 |
| Allocation | Shuffled (random token permutation) | 50.7 | 39.4 | 65.2 | 43.8 | 53.1 | -11.4 |
| Relevance | Reverse KL | 66.7 | 49.7 | 72.9 | 52.4 | 61.7 | -2.8 |
| Relevance | Forward KL | 60.8 | 48.8 | 70.3 | 49.1 | 59.2 | -5.3 |
| Relevance | Log-ratio (sampled token log-prob shift) | 53.4 | 41.4 | 66.9 | 46.3 | 54.2 | -10.3 |
| Selection | Top-$\|s_j\|$ (by raw point value) | 69.4 | 52.3 | 74.0 | 52.2 | 63.2 | -1.3 |
| Selection | Random ($k=2$ random criteria) | 67.3 | 49.6 | 73.4 | 51.3 | 61.4 | -3.1 |

### Key Findings
- **Accurate criterion-specific localization drives the gains**: Randomly permuting token weights (Shuffled) preserves the exact distribution of aggregated token advantages yet drops average performance by 11.4%, proving that alignment with relevant tokens is essential. Averaging weights across criteria (Shared) still loses 2.8%, confirming the need for distinct per-criterion allocation profiles.
- **Higher correction with lower regression**: At the criterion level, CoCA raises the correction rate of initially unmet criteria over RaR from 36.7% to 46.3% in medicine and from 26.5% to 32.0% in science, while cutting the regression rate of already satisfied criteria from 10.8% to 8.6% and from 9.5% to 7.6%, respectively. By contrast, RaR+OPSD worsens both metrics relative to RaR.
- **Bounded symmetric JSD and moderate concentration work best**: JSD outperforms unbounded asymmetric Forward KL (-5.3%) and Reverse KL (-2.8%), as well as signed log-probability ratio (-10.3%). Even $k=1$ captures most of the benefit over uniform allocation, while expanding beyond $k=2$ to all criteria adds only 0.3%-0.5%; moderate $\beta$ (5 in medicine, 3 in science) balances signal concentration against covering full multi-token spans.
- **Net wall-clock training speedup**: CoCA adds only 3.8% per-step overhead over RaR (348.94s vs. 336.16s, with credit assignment taking 3.7% while rollout generation and judge scoring dominate at 85.7%). In wall-clock time on medicine validation, CoCA surpasses RaR's best 35.02-hour checkpoint in just 12.12 hours—a 2.89× speedup.
- **Gains are not length hacking and preserve exploration**: While CoCA generates longer responses in medicine, its science responses become shorter than RaR's in the second half of training yet continue achieving higher reward. CoCA also exhibits slower policy entropy decay and lower cross-seed variance than RaR (0.17% vs. 0.24% across three seeds).

## Highlights & Insights
- **Reframing privileged rubrics from imitation targets to unsigned relevance probes**: Instead of forcing the student to match a rubric-conditioned self-teacher—which can conflict with true reward—CoCA extracts only the unsigned magnitude of distribution shift (JSD) to locate relevant tokens while grounding update signs and budgets strictly in observed group-relative outcomes.
- **Simple, conservation-preserving drop-in design**: Normalizing relevance scores via $T_i \operatorname{softmax}(\beta \mathbf{d}_{ij})$ guarantees exact budget and sign preservation without training separate attribution models or process reward models, making CoCA a lightweight drop-in replacement for GRPO advantage estimation.
- **Broad transferability to multidimensional RL post-training**: Any setting with decomposable criteria—such as multi-constraint instruction following, multi-dimensional code quality and safety checks, or scholarly writing evaluation—can directly adopt this "group-relative budget decomposition + conditioned JSD localization" pattern.

## Limitations & Future Work
- **Dependence on the base policy's criterion sensitivity**: Because relevance relies on the frozen policy's own distribution shift under criterion conditioning, weaker base models that struggle to interpret complex criteria may yield noisier localization cues (consistent with the smaller +1.3% gain over RaR on Olmo3-7B compared to +4.2% on Qwen3-8B).
- **Domain-dependent concentration hyperparameter $\beta$**: The optimal $\beta$ differs between medicine (5) and science (3) due to variations in criterion span lengths and JSD ranges; automating $\beta$ using the theoretical upper bound $8\Delta_{ij}/b_{ij}^2$ from Proposition 3 is a natural next step.
- **Scope beyond single-turn QA and judge cost**: Evaluation focuses on medical and scientific QA rather than multi-turn agentic trajectories or creative generation, and LLM-judge evaluation still accounts for the majority of training wall-clock time.

## Related Work & Insights
- **vs RaR (standard rubric-based RL)**: RaR collapses criterion evaluations into a single scalar advantage broadcast uniformly to all tokens, suffering from criterion cancellation and misdirected updates; CoCA preserves signed criterion budgets and resolves them to relevant tokens, gaining +4.2% on average.
- **vs OPSD / RaR+OPSD (rubric-conditioned self-distillation)**: OPSD matches a rubric-conditioned self-teacher via reverse KL, yielding dense but ungrounded updates that degrade reward across all benchmarks; CoCA uses the same privileged rubric context solely as a JSD relevance cue, avoiding distillation-reward misalignment.
- **vs CoRT (counterfactual rubric replay)**: CoRT computes token weights via counterfactual likelihood contrasts but applies them to a single aggregate response-level advantage, forcing all tokens in a response to share one sign; CoCA resolves each criterion's signed budget independently and outperforms CoRT by +3.8% on average.
- **vs POW3R / HeRL (criterion reweighting / hindsight exploration)**: POW3R adapts criterion weights from group variance and HeRL uses unmet criteria from failed rollouts to guide exploration, yet both retain coarse response-level token advantages; CoCA addresses token-level credit assignment directly and outperforms both across all seven benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly decouples outcome-grounded credit determination from privileged JSD-based token localization, backed by sharp theoretical analysis of both rubric-RL collapse and OPSD reward degradation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across seven benchmarks, seven strong baselines, three base models, two judges, ablations, human-verified localization analysis, runtime profiling, and multi-seed variance checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative linking problem diagnosis, three theoretical propositions, method design, and empirical diagnostics with clarity and precision.
- Value: ⭐⭐⭐⭐⭐ Minimal implementation complexity and 3.8% step overhead for a +4.2% average gain and 2.89× wall-clock speedup, offering high practical value for open-ended LLM post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Calibrating LLM Explanations to Human Decisions with Reinforcement Learning](calibrating_llm_explanations_to_human_decisions_with_reinforcement_learning.md)
- [\[ICML 2026\] TruthRL: Incentivizing Truthful LLMs via Reinforcement Learning](../../ICML2026/llm_alignment/truthrl_incentivizing_truthful_llms_via_reinforcement_learning.md)
- [\[NeurIPS 2025\] DeepVideo-R1: Video Reinforcement Fine-Tuning via Difficulty-aware Regressive GRPO](../../NeurIPS2025/llm_alignment/deepvideor1_video_reinforcement_finetuning_via_difficultyawa.md)
- [\[NeurIPS 2025\] Strategyproof Reinforcement Learning from Human Feedback](../../NeurIPS2025/llm_alignment/strategyproof_reinforcement_learning_from_human_feedback.md)
- [\[ACL 2026\] Too Correct to Learn: Reinforcement Learning on Saturated Reasoning Data](../../ACL2026/llm_alignment/too_correct_to_learn_reinforcement_learning_on_saturated_reasoning_data.md)

</div>

<!-- RELATED:END -->
