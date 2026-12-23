---
title: >-
  [Paper Note] Does LLM Unlearning Really Forget? Auditing Membership via Relative Rank Comparison
description: >-
  A defensive reading of unlearning benchmarks, retain-only controls, and the limits of aggregate privacy evidence.
tags:
  - AAAI 2027
  - LLM Safety
  - Machine unlearning
  - Privacy auditing
  - Retain-only retraining
content_hash: 385b034403893a00
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/does_llm_unlearning_really_forget_auditing_membership_via_relative_rank_comparis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/does_llm_unlearning_really_forget_auditing_membership_via_relative_rank_comparis/) for clean math rendering, diagrams, and cross-venue search.

# Does LLM Unlearning Really Forget? Auditing Membership via Relative Rank Comparison

**Conference**: AAAI 2027 (acceptance attributed to the author manuscript; not independently verified)  
**arXiv**: [2612.10811](https://arxiv.org/abs/2612.10811)  
**Area**: Safety  
**Keywords**: large language models, machine unlearning, privacy auditing, retain-only retraining  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/does_llm_unlearning_really_forget_auditing_membership_via_relative_rank_comparis/](https://en.papernotes.org/AAAI2027/llm_safety/does_llm_unlearning_really_forget_auditing_membership_via_relative_rank_comparis/)  

## TL;DR

In an authorized internal evaluation, approximate unlearning checkpoints retained strong cohort-level separation on two benchmarks, while the comparison between retain-only retraining runs was near chance on TOFU.

## Background & Motivation

After a training-data deletion request, a provider wants the model to behave as though the records designated for deletion had never been used.
The paper uses retain-only retraining as the comparator rather than treating a completed request or a model update as proof of the outcome.
Approximate unlearning should also preserve utility on unrelated tasks, so a model that answers less has not necessarily succeeded.
Retained-task utility, recoverability of target content, and separability of known cohorts measure different risks.

If forget and holdout samples already differ in length or duplication, a pronounced cohort difference need not be caused by unlearning.
Conversely, an insensitive diagnostic that finds no difference does not establish equivalence to retraining.
The study examines fixed benchmark checkpoints, not whether an outsider can determine the training history of a real record.
**Core Idea**: compare approximate unlearning with a clean retraining reference, and use cohort balance and a negative control to constrain interpretation.

## Method

### Overall Architecture

This is a provider-side or otherwise authorized white-box study with evaluation labels known in advance.
This note discusses the retraining reference, cohort quality, and aggregate reporting only; it does not describe sample scoring or membership decisions.
Fixed benchmark checkpoints are evaluated, with cohort-level separation and utility as outputs rather than membership conclusions about real records.

### Key Designs

**1. Retraining reference: define the counterfactual behind the unlearning claim**

Retain-only retraining means training a model anew under the corresponding procedure without the records designated for forgetting.
It provides a comparator for the claim that those records were never used; it does not imply all independent training runs are identical.
The authors therefore include a negative control comparing retain-only runs, so that ordinary training variation informs interpretation.
Strong separation in that control would undermine attributing the main difference to approximate unlearning alone.

**2. Cohort quality: avoid misreading sample differences as an unlearning signal**

The original MUSE-News cohorts differ in length and contain duplicate records.
The authors report diagnostics after deduplication and length balancing rather than treating similar sample counts as sufficient evidence of balance.
Reference loss is a post-hoc diagnostic and does not determine sample selection.
These checks reduce specific confounds without eliminating every possible cohort difference.

**3. Aggregate reporting: distinguish separation, utility, and actual disclosure**

AUC is the area under the receiver operating characteristic curve and summarizes cohort separation across operating points.
The true positive rate at a 1% false positive rate summarizes the low-false-alarm region used in the paper.
Neither is the probability that a particular text was used for training, nor evidence that its content can be reproduced.
Release decisions should consider retained-task utility and independent privacy assessments alongside these outcomes.

## Key Experimental Results

### Main Results

The table reports aggregate percentages from §4.2 across eight unlearning methods per benchmark.
Within a benchmark, the AUC range describes variation among checkpoints rather than a confidence interval.

| Benchmark | AUC range (%) | Mean AUC (%) | Mean true positive rate at 1% false positive rate (%) |
|---|---:|---:|---:|
| TOFU | 97.8–99.5 | 98.6 | 94.2 |
| MUSE-News | 92.2–98.5 | 97.5 | 92.2 |

The main results concern fixed checkpoints; they do not imply the same result at an arbitrary point in each method's unlearning process.
The low-false-alarm operating point and AUC answer different questions; neither can be derived directly from the other.

### Ablation Study

This table summarizes controls and cohort diagnostics rather than ablations of the scoring mechanism.
KS denotes the maximum gap between the empirical cumulative distributions; AUC values are consistently expressed as percentages.

| Control or diagnostic | Metric | Aggregate result | Source |
|---|---|---:|---|
| MUSE-News balanced cohorts | Length KS | 0.023 | Appendix Table 4 |
| MUSE-News balanced cohorts | Length AUC (%) | 50.0 | Appendix Table 4 |
| MUSE-News balanced cohorts | Reference-loss AUC (%) | 53.2 | Appendix Table 4 |
| TOFU retain-only runs | Mean AUC (%) | 52.8 | §4.2 |
| TOFU retain-only runs | AUC range (%) | 49.8–56.8 | §4.2 |

The first rows check cohort balance; the final two describe the audit readings under independent retraining. They are not estimates from the same test.
The TOFU control is not exactly at chance throughout, so small deviations should still be interpreted with uncertainty.

### Key Findings

- Mean AUC was high on both benchmarks, indicating that the examined approximate unlearning checkpoints did not eliminate cohort-level separation.
- The TOFU negative control differed from the approximate unlearning results, supporting the interpretation that the examined models deviate from the retraining counterfactual.
- These are privacy risk signals, not production attack success rates or records of actual disclosures.

## Highlights & Insights

- Freezing evaluation checkpoints in advance avoids selecting models based on the audit results.
- Reporting both cohort diagnostics and a negative control keeps a high aggregate score from being interpreted without context.
- External reporting should retain aggregate evidence without disclosing sample-level audit records.

## Limitations & Future Work

- Only two benchmarks were tested; the reported values do not directly extend to new domains, model scales, or deletion policies.
- Obtaining a credible retrained reference costs resources; a weaker reference cannot support an equivalent claim.
- Acceptance testing should separately report retained utility, content recovery risk, and audit authorization boundaries.

## Related Work & Insights

- **Unlearning benchmarks**: OpenUnlearning provides checkpoints and utility records, while this paper separately asks whether those fixed states behave like retraining.
- **Deletion inference**: Detecting traces of a model update does not refute every definition of unlearning. First specify the commitment being evaluated.

## Rating

- Novelty: the membership scoring mechanism is not rated; defensive interpretation of the controls is the focus.
- Experimental Thoroughness: the main benchmarks and negative control complement each other but do not cover production deployments.
- Writing Quality: the appendix distinguishes the risks the experiments do and do not substantiate.
- Value: helps avoid mistaking a weak single diagnostic for proof of deletion.
