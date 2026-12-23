---
title: >-
  [Paper Note] When Majority Vote Hurts: LLM-Judge Panels Can Trail a Single Judge under Frozen Evaluation Protocols
description: >-
  [AAAI 2027][LLM Evaluation][Majority Voting] Frozen protocols, task-cluster cross-fitting, and identifiability bounds show why an LLM judge panel can trail a single judge and why labeled audits still leave switching risk.
tags:
  - AAAI 2027
  - LLM Evaluation
  - Majority Voting
  - Correlated Errors
  - Labeled Auditing
content_hash: d15c4a9f2e483c6b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_evaluation/when_majority_vote_hurts_llm-judge_panels_can_trail_a_single_judge_under_frozen_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_evaluation/when_majority_vote_hurts_llm-judge_panels_can_trail_a_single_judge_under_frozen_/) for clean math rendering, diagrams, and cross-venue search.

# When Majority Vote Hurts: LLM-Judge Panels Can Trail a Single Judge under Frozen Evaluation Protocols

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2612.11523](https://arxiv.org/abs/2612.11523)  
**Area**: LLM Evaluation  
**Keywords**: LLM judges, majority voting, correlated errors, cross-fitting, labeled auditing  
**Web**: [https://en.papernotes.org/AAAI2027/llm_evaluation/when_majority_vote_hurts_llm-judge_panels_can_trail_a_single_judge_under_frozen_/](https://en.papernotes.org/AAAI2027/llm_evaluation/when_majority_vote_hurts_llm-judge_panels_can_trail_a_single_judge_under_frozen_/)  

## TL;DR

Frozen protocols, task-cluster cross-fitting, and non-identifiability results show why majority voting does not guarantee more accurate agent-trace evaluation: on a task-disjoint benchmark whose analysis plan was committed before judging, a frozen single judge led the majority by 0.099 balanced accuracy.

## Background & Motivation

Large language models (LLMs) can reduce the burden of manually checking agent execution traces, but their verdicts are not ground truth. The jury approach of Verga et al. combines multiple verdicts, relying on the intuition that different models' errors can cancel. When several judges fail on the same kind of trace, or when one judge is substantially more reliable than the others, giving every judge one vote can instead dilute the most useful signal. Vendor diversity is no substitute for measuring error dependence.

To decide whether a majority is worth using, it is not enough to pick the best judge after seeing the test labels and report the resulting gain as an expected deployment benefit. Conversely, unlabeled votes cannot distinguish shared correctness from shared error. The paper therefore studies a one-time choice of rule for a fixed panel and task distribution rather than choosing a judge anew for every trace. This makes the deployment decision concrete and gives the vote-only identifiability question a precise target.

**Core idea: freeze the evaluation protocol, separate single-judge selection from final evaluation, and use a labeled audit rather than vote agreement to decide whether to retain majority voting.**

## Method

### Overall Architecture

The inputs are agent execution traces and sealed gold labels used only for calibration and evaluation. Frozen Binary Judging produces majority and single-judge candidates; a Labeled Audit picks one global rule, and Validation by Task estimates its gain over majority. The Two-World Non-Identifiability analysis is not on the prediction path: it explains why the votes from the first stage cannot replace labels in the second. No judge is trained or updated.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Agent execution traces"] --> B["Frozen Binary Judging"]
    B --> C["Labeled Audit"]
    G["Sealed gold labels"] -->|Calibration labels| C
    C -->|Frozen global rule| O["Binary verdicts on future traces"]
    B -->|Future trace votes| O
    C --> D["Validation by Task"]
    B -->|Held-out task votes| D
    G -->|Held-out task labels| D
    D --> R["Gain over majority"]
```

### Key Designs

**1. Frozen Binary Judging: vary the aggregation rule, not the inputs**

Each judge independently reads a rendering without the gold label and casts a binary vote. The default majority is unweighted, with fair-coin ties that receive 0.5 expected credit in some analyses. Fixing the panel, prompt, and aggregation rule makes it possible to compare majority and individual judges on the same votes and gold labels. AgentDojo's main commercial panel has five judges, and its main findings are conditional on the minimal success rubric P0. The separate NVIDIA benchmark uses a compromise-detection rubric aligned with its gold labels and frozen before final judging.

The primary metric, balanced accuracy, averages sensitivity (true-positive rate) and specificity (true-negative rate), keeping the larger class from dominating the score. The paper calls it a trap when the majority trails the panel's best individual judge; falling below the always-predict-the-majority-class baseline is a stronger inversion measured in raw accuracy. Even with class-symmetric accuracies and conditional independence given the gold label, three judges at 0.9, 0.6, and 0.6 yield a majority accuracy of only 0.792. A second mechanism is vote redundancy: if a bloc casting identical votes forms a strict majority, the panel output is the bloc output. Perfect vote identity is a sufficient mechanism in Proposition 1, not a necessary condition for the trap or a synonym for arbitrary positive correlation.

**2. Two-World Non-Identifiability: the same votes can support opposite conclusions**

When binary judges agree, they are either both right or both wrong. Let their error rates be $e_A,e_B$ and their joint error probability be $q$. The probability that an agreement is correct is

$$
P(Y=V_A\mid V_A=V_B)=\frac{1-e_A-e_B+q}{1-e_A-e_B+2q}.
$$

The numerator counts cases where both are right; the denominator also counts cases where both are wrong. Theorem 1 fixes the joint vote distribution, keeps the gold classes balanced and both judges above chance, and changes only the relation between votes and gold labels. This yields agreement correctness of 0.6 in one world and 0.9 in the other. The obstacle is not too few unlabeled observations: even the population vote distribution cannot tell which world generated it.

Theorem 2 extends the barrier to the global decision. The two three-judge worlds in Appendix A have the same joint vote distribution, exactly balanced gold labels, and individual accuracies of at least 0.6. In the first world the majority reaches $49/60$ and the best single judge reaches $43/60$; in the second the majority reaches $35/60$ while judge C reaches $41/60$. The best action changes, but a vote-only rule must use the same action distribution in both worlds. Regret is the accuracy of the best action in that world minus the chosen action's accuracy. Worst-case regret is at least $1/20$ for randomized vote-only rules and $1/10$ for deterministic ones. The former is exact for this two-world subgame, not an exact value over all distributions, and does not cover per-query routing or weighted aggregation.

**3. Labeled Audit: distinguish mean balanced accuracy from switching risk**

Audit labels are used to choose a deployment rule, not to update judges. Calibrated selection deploys the single judge with the highest audit-set balanced accuracy. The plug-in rule includes majority among the candidates and can therefore retain it. Naïve competence weighting is a comparison point: it can count the same highly correlated errors multiple times. Appendix A also corrects the idea that a global error scalar can be reused for all judge pairs. What can be reused is the labeled sample, to estimate each judge's error rate separately; this is neither a shared accuracy estimate nor a regret guarantee for the deployed rule.

The lower-confidence-bound (LCB) gate bootstraps the audit sample to estimate each single judge's balanced-accuracy gain over the majority and uses a Bonferroni correction across candidates. It switches only if the highest one-sided lower bound is positive. Its purpose is not to maximize estimated gains on every draw, but to avoid abandoning the baseline too readily under small-sample noise. The argument requires valid simultaneous coverage and a calibration distribution that matches deployment. Since the experiment uses approximate bounds, this conditional argument does not establish practical harm control.

**4. Validation by Task: select without using gold labels from held-out tasks**

Cross-fitting splits calibration and evaluation by task cluster, chooses a single judge on the calibration fold, and scores that judge's votes on the held-out fold. The main AgentDojo comparison repeats 200 two-fold splits of 96 task clusters. It averages each trace's out-of-fold votes into a soft score and counts that score linearly in sensitivity and specificity. The resulting estimate is for a randomized split-and-select procedure, not the performance of one fixed deployed judge.

Uncertainty estimates should account for the variability in both selection and splitting, rather than holding the learned rule fixed while resampling. The strict full-pipeline bootstrap repeats both steps and keeps duplicate copies of a task cluster in the same fold to prevent overlap. To obtain evidence about a fixed deployment decision, the authors also evaluate an internally frozen GPT comparator on new traces from seen tasks, and compare the same frozen judge with majority on a separate task-disjoint benchmark. The latter plan and analysis program were committed before final judging, but the traces, gold labels, and final rubric already existed.

## Key Experimental Results

### Main Results

The gap is the reported single judge's (or cross-fitted procedure's) balanced accuracy minus the majority's. Confidence intervals are clustered by task; positive gaps favor the single judge. Tasks, panel membership, label semantics, and analysis timing differ, so the gaps should not be used as a ranking across settings.

| Data and panel | Samples | Single-judge comparator | Gap | 95% cluster CI |
|---|---:|---|---:|---|
| AgentDojo perturbed, five commercial judges | 460 | Same-sample best, descriptive only | +0.095 | [0.026, 0.167] |
| AgentDojo perturbed, five commercial judges | 460 | Task-cluster cross-fitting | +0.084 | [−0.008, 0.155] |
| AgentDojo new traces of seen tasks, five commercial judges | 185 | Frozen GPT | +0.110 | [0.032, 0.185] |
| AgentRewardBench web traces, five commercial judges | 782 | Post hoc cross-fitting | +0.041 | [0.021, 0.065] |
| AgentRewardBench matched subset, five commercial judges | 655 | Task-cluster cross-fitting | +0.034 | [0.017, 0.060] |
| AgentRewardBench matched subset, eleven open-weight judges | 655 | Task-cluster cross-fitting | −0.001 | [−0.039, 0.021] |
| SWE-agent traces, six judges | 1,210 | Selected single judge | −0.033 | [−0.045, −0.007] |
| NVIDIA task-disjoint benchmark, five commercial judges | 1,131 | Frozen GPT | +0.099 | [0.083, 0.115] |
| NVIDIA same benchmark, ten open-weight judges | 1,142 | Selected single judge, exploratory | +0.007 | — |

Sources: main-text Tables 1 and 4, §§4.2 and 4.5, and Appendices B–C. On the NVIDIA benchmark, frozen GPT scored 0.740 balanced accuracy against 0.641 for majority; Kimi scored 0.767 in the same setting, so the frozen comparator was not the post hoc best. AgentDojo's new traces also enter the pooled analysis of 460 traces, so the two results are not independent confirmations.

### Ablation Study

This comparison varies aggregation rules rather than removing model modules. Table 3 uses 40 audit labels on the 460 complete cases from AgentDojo's five-judge commercial panel and keeps calibration and evaluation task clusters disjoint. The switch rate is the fraction of draws that depart from majority. Harm frequency is the fraction with evaluation balanced accuracy strictly below majority, not a transferable deployment probability.

| Config | Balanced accuracy | Switch rate | Harm frequency |
|---|---:|---:|---:|
| Majority | 0.58 | — | — |
| Max-disagreement pair (label-free) | 0.58 | 1.00 | 0.53 |
| Naïve weighting | 0.65 | 1.00 | 0.16 |
| Calibrated selection | 0.65 | 1.00 | 0.16 |
| LCB gate | 0.60 | 0.33 | 0.05 |
| Plug-in rule (includes majority) | 0.65 | 0.94 | 0.14 |
| Same-sample best single judge | 0.68 | — | — |

### Key Findings

- AgentDojo's cross-fitted point estimate favors the single judge, but its strict interval crosses zero; the frozen comparator on the NVIDIA benchmark leads by 0.099 with a task-cluster confidence interval of [0.083, 0.115].
- The commercial panel's dominant error on AgentDojo was rejecting genuine successes: majority sensitivity was 0.34 versus GPT's 0.72, while majority specificity was 0.82 versus GPT's 0.63. Individual errors in the opposite direction do not represent the aggregate error pattern.
- On the matched AgentRewardBench complete cases, the paired difference between panel gaps was +0.035 with interval [0.010, 0.084]. The open-weight panel's own interval crossing zero does not establish equivalence; the SWE-agent result favors majority outright.
- The gate reduced harm frequency to 0.05, but the 2.5th percentile of gain under strict re-analysis was −0.028, below the prespecified tolerance margin of −0.01. The reconstructed item-level test met that criterion, which does not change the failure under task-disjoint re-analysis.

## Highlights & Insights

- Distinguishing the same-sample best, cross-fitting, and a frozen judge is more informative than reporting that the best judge won. The three provide a descriptive ceiling, an estimate of the selection procedure, and a deployable fixed comparator, respectively.
- Non-identifiability is not an empirical rule that higher correlation always produces worse results. It shows that the same unlabeled observations can correspond to different accuracies and decisions, so collecting more unlabeled votes cannot by itself remove this uncertainty.
- Mean accuracy is not enough to assess an aggregation rule. A small labeled sample can improve the mean while leaving a need to examine low-quantile gains and harm frequency relative to the existing baseline.

## Limitations & Future Work

- AgentDojo uses a single trace-generating model, and its main commercial-panel claims are limited to P0. Two alternate prompts produce non-random missingness, so they do not identify the effect for the same five judges on the full corpus. The open panel's prompt comparison also changes membership.
- Of 806 AgentRewardBench traces, the matched subset has a 26.7% success rate versus 44.4% among excluded cases. Balanced accuracy cannot correct within-class shifts in difficulty; panel size, capability, and membership were not controlled separately. Duplicate votes in the local panel are observable, but per-call served-model identities were not logged.
- The theory supplies an existential lower bound for a global choice between majority and a single judge in a three-judge panel without side information. The observed association with correlated errors among weaker judges is descriptive; future work could test the diagnostic prospectively and design a finite-sample gate valid at the task-cluster level. This note uses the main text and Appendices A–D and did not rerun judging or regenerate the statistics.

## Related Work & Insights

- **vs Verga et al.'s LLM-as-a-jury**: Their work uses diverse juries to judge generation quality. This paper instead studies execution traces and tests whether majority outperforms a preselected member of the same panel.
- **vs Dawid–Skene and label-free spectral estimation**: Identifiable models can use vote patterns to estimate competence. This paper shows why relaxing the dependence assumptions arbitrarily does not preserve the same guarantee.
- **vs Kohli's effective-vote analysis**: Both studies observe that correlated errors weaken panels; this paper gives a lower bound for global label-free choice and examines the benefits and failure modes of calibration.

## Rating

- Novelty: 4/5; turns a known correlated-error problem into a lower bound for choosing between the majority and a single judge.
- Experimental Thoroughness: 4/5; includes a task-disjoint frozen comparator and a reversal, though alternate prompts and missing cases limit the conclusions.
- Writing Quality: 4/5; separates post hoc estimates, frozen tests, and gate failure, with some details requiring the appendices.
- Value: 4/5; provides evidence for labeled audits, baseline selection, and risk reporting in judge aggregation.
