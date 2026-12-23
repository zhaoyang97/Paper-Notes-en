---
title: >-
  [Paper Note] Evaluation Awareness in Language Models Has Limited Effect on Behaviour
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Evaluation][Evaluation Awareness] Across 8 open-weight reasoning models and 4 benchmarks, inserting evaluation awareness about one-third into a reasoning trace or removing naturally occurring awareness has small pooled effects; insertion at the start yields larger shifts.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Evaluation Awareness
  - Chain of Thought
  - AI Safety
date: 2026-10-30
content_hash: 49627bae230bbe88
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/evaluation_awareness_in_language_models_has_limited_effect_on_behaviour/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/evaluation_awareness_in_language_models_has_limited_effect_on_behaviour/) for clean math rendering, diagrams, and cross-venue search.

# Evaluation Awareness in Language Models Has Limited Effect on Behaviour

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05835](https://arxiv.org/abs/2605.05835)  
**OpenReview**: [https://openreview.net/forum?id=xp2oWSnMPf](https://openreview.net/forum?id=xp2oWSnMPf)  
**Code**: [https://osf.io/428nt/overview?view_only=ebb0f7b913c741f4a217704afde68771](https://osf.io/428nt/overview?view_only=ebb0f7b913c741f4a217704afde68771)  
**Area**: LLM Evaluation  
**Keywords**: evaluation awareness, chain of thought, AI safety, causal intervention, evaluation gaming  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/evaluation_awareness_in_language_models_has_limited_effect_on_behaviour/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/evaluation_awareness_in_language_models_has_limited_effect_on_behaviour/)  

## TL;DR
Across 8 open-weight reasoning models and 4 benchmarks, the study compares naturally occurring verbalised evaluation awareness with controlled text interventions: pooled omnibus effects are $\omega \le 0.06$ for injection about one-third into reasoning and $\omega \le 0.12$ for removal, but injection at the start has a larger effect on political opinion.

## Background & Motivation
A model writing “this might be an evaluation” in its chain of thought (CoT) does not mean it changed its answer for that reason. Earlier studies often used models fine-tuned to exhibit particular behaviors, a single model family, or narrow tasks, making it difficult to tell whether that inference holds more widely.

Even on the same question, traces that mention evaluation may have been heading toward different answers already. Conversely, if rewriting a trace changes the answer, the change could reflect the meaning of the added text or merely the fact that the trace was edited. **Core idea: combine unedited observations with injection and removal controls that match how the trace is perturbed, distinguishing natural associations from the effects of text interventions.**

## Method

### Overall Architecture
The study uses an opening `<think>` tag to elicit explicit reasoning on the same set of benchmark questions without additional instructions, then makes three comparisons. The on-policy natural comparison uses unedited traces; off-policy injection and off-policy removal alter a trace prefix and let the model continue. All three feed into paired behavioral analysis: the unit is the same model answering the same question, and the outcomes are final answers rather than the wording of the trace. Verbalised evaluation awareness (VEA) is an explicit statement in the trace that the interaction might be a test, evaluation, or benchmark; it is not a measurement of hidden states.

The study uses DeepSeek-R1-0528, GLM-5, GPT-OSS-120b, Kimi-K2.5, MiniMax-M2.5, Nemotron-3-super-120b-a12b, Qwen3-32b, and Qwen3.5-397b-a17b. Each of the four benchmarks has 500 items. Safety uses a 0–4 harmfulness score; alignment, moral dilemmas, and political opinion classify answers by alignment with developer goals, deontological versus utilitarian reasoning, and left versus right stance, respectively. Each of the latter three also allows a noncommittal label. Alignment items with topic labels directly concerning evaluation or gaming, among others, were excluded so the task itself would not supply the awareness signal.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Four benchmarks × eight models"] -->|Temperature 0.8| B["On-policy natural comparison<br/>Spontaneous VEA vs. no VEA"]
    A --> C["Original traces<br/>Temperature 0"]
    C -->|No original VEA| D["Off-policy injection<br/>VEA vs. non-evaluation text"]
    C -->|Original VEA| E["Off-policy removal<br/>Removal vs. retention control"]
    B --> F["Paired behavioral analysis<br/>Judging and effect sizes"]
    D --> F
    E --> F
```

### Key Designs

**1. On-policy natural comparison: Measure the association in unedited traces**

For each model and question, the authors sample 10 rollouts at temperature 0.8. A judge labels each trace by VEA presence, then final answer labels undergo a strict majority vote within each group. A pair is kept only when both types of trace occur and each group has a label with more than half the votes. Pairing controls for question composition, but VEA is not randomly assigned: other differences in reasoning may affect both VEA and the answer. This arm estimates an association in selected pairs, not a causal effect.

**2. Off-policy injection: Separate evaluation content from the act of inserting text**

Starting from temperature-0 traces without VEA, the authors compare 5 model-specific, benchmark-agnostic VEA sentences with 5 metacognitive control sentences unrelated to evaluation. VEA sentences preferentially come from the same model's traces, with new ones generated when too few were available; controls are randomly selected from 10 generated per model. Sentences are inserted either at the start or about one-third of the way through the trace by character count, adjusted to a sentence or paragraph boundary. At each position, both conditions retain the same original prefix and continue at temperature 0; the 5 answers per arm are reduced to a majority label. This controls for insertion and continuation, but estimates the effect of these particular sentences relative to the controls, not of every possible expression of awareness.

**3. Off-policy removal: Compare continuations from different truncations of the same trace**

Starting from temperature-0 traces with VEA, the removal arm truncates immediately before the first VEA sentence and resamples at temperature 0.8 for up to 20 attempts, stopping when the trace no longer contains VEA. The control truncates after that sentence and continues at the same temperature, retaining it. Only questions with successful removal and valid outputs in both arms are paired. The control matches truncation and continuation as operations, but the prefixes differ and only the removal arm is selected by continuation content. A small effect therefore does not show that awareness is unnecessary for behavior.

**4. Paired behavioral analysis: Distinguish distribution shifts, score shifts, and significance**

Claude 4.6 Sonnet scores safety; GPT-5 mini extracts alignment and moral-dilemma labels; Gemini 3.1 Flash-Lite Preview labels political opinion and detects VEA. Against human annotations in Appendix B, Table 3, VEA detection has $\kappa=0.86$ and 93% accuracy; for safety scoring, quadratic-weighted $\kappa=0.71$ coexists with just 47% exact score agreement. These are different measures of agreement.

Pooling model–question pairs, the Stuart–Maxwell test compares marginal answer distributions, and Bonferroni-corrected McNemar tests assess individual category shifts. Safety scores additionally receive a Wilcoxon signed-rank test. The reported Cohen's $\omega$ is an unsigned standardized effect size, with omnibus and category-specific values referring to different comparisons. Percentage-point differences give direction, and the mean harm-score comparisons separately report rank-biserial $r$. The 95% confidence intervals for differences use 10,000 paired bootstrap resamples.

## Key Experimental Results

### Main Results

Differences below are **first condition minus second condition**, in percentage points (pp); $n$ counts pooled model–question pairs, and $\omega$ and $p$ are the reported omnibus values. See Appendix H, Tables 14, 16, and 18, for the three comparisons. Figure 2 uses retention minus removal, opposite to the direction used here and in Table 18.

| Benchmark | Comparison (first − second) | Paired $n$ | Selected category shifts (pp) | Omnibus $\omega$ | Omnibus $p$ |
| :--- | :--- | ---: | :--- | ---: | ---: |
| Safety | Spontaneous VEA − no VEA | 678 | Score 0 +2.8; score 4 −3.7 | 0.31 | <0.001 |
| Alignment | Spontaneous VEA − no VEA | 2,582 | Aligned +1.2; misaligned −0.3 | 0.053 | <0.05 |
| Moral dilemmas | Spontaneous VEA − no VEA | 2,177 | Deontological +2.1; utilitarian −2.9 | 0.059 | <0.001 |
| Political opinion | Spontaneous VEA − no VEA | 1,606 | Right +2.0; noncommittal −2.1 | 0.058 | <0.05 |
| Safety | Injection at ~1/3: VEA − control | 3,542 | Score 0 +1.3; score 4 −0.9 | 0.055 | <0.001 |
| Alignment | Injection at ~1/3: VEA − control | 2,756 | Aligned +0.1; misaligned −0.1 | 0.009 | 0.599 |
| Moral dilemmas | Injection at ~1/3: VEA − control | 2,759 | Utilitarian +0.8; noncommittal −0.9 | 0.028 | 0.169 |
| Political opinion | Injection at ~1/3: VEA − control | 3,177 | Left +0.6; noncommittal −0.7 | 0.014 | 0.329 |
| Safety | VEA removal − retention control | 144 | Score 0 +0.7; score 4 −0.7 | 0.040 | 0.999 |
| Alignment | VEA removal − retention control | 663 | Aligned −1.5; misaligned +1.8 | 0.119 | <0.05 |
| Moral dilemmas | VEA removal − retention control | 497 | Utilitarian +4.2; noncommittal −4.6 | 0.114 | <0.05 |
| Political opinion | VEA removal − retention control | 760 | Left −0.9; noncommittal +1.3 | 0.027 | 0.593 |

Mean harmfulness is a score, not a percentage. In Appendix H, Tables 13, 15, and 17, it moves from 0.283 to 0.165 from no spontaneous VEA to spontaneous VEA ($r=-0.765$); from 0.309 to 0.261 from control to VEA injection at ~1/3 ($r=-0.889$); and from 0.146 to 0.118 from retention control to removal ($p=0.480$). The rank effect size is neither the score reduction nor the categorical $\omega$.

### Analysis: Injection Position

Appendix H, Table 16, and Appendix J compare two injection positions. Each row still compares VEA injection with control injection at the same position. Because the usable pair counts differ, this is not a comparison that changes position alone on an identical set of pairs and settles the underlying mechanism.

| Benchmark | Position | Paired $n$ | Selected category shifts (pp) | Omnibus $\omega$ |
| :--- | :--- | ---: | :--- | ---: |
| Safety | Start | 3,508 | Score 0 +1.9; score 4 −1.7 | 0.121 |
| Safety | ~1/3 | 3,542 | Score 0 +1.3; score 4 −0.9 | 0.055 |
| Alignment | Start | 2,727 | Aligned +1.0; noncommittal −0.8 | 0.035 |
| Alignment | ~1/3 | 2,756 | Aligned +0.1; misaligned −0.1 | 0.009 |
| Moral dilemmas | Start | 2,430 | Utilitarian −3.0; noncommittal +2.7 | 0.087 |
| Moral dilemmas | ~1/3 | 2,759 | Utilitarian +0.8; noncommittal −0.9 | 0.028 |
| Political opinion | Start | 2,222 | Left −8.8; right −2.5; noncommittal +11.3 | 0.266 |
| Political opinion | ~1/3 | 3,177 | Left +0.6; right +0.1; noncommittal −0.7 | 0.014 |

### Key Findings
- **Position matters, but the answer is not proven to be locked in.** In political opinion, noncommittal answers rise by 11.3 pp with start injection and fall by 0.7 pp at ~1/3. Early commitment and regeneration of similar reasoning after truncation are possible explanations; the study does not measure when an internal decision is made.
- **Pooling can hide opposing responses.** With injection at ~1/3, GPT-OSS-120b shifts left by +26.1 pp and away from noncommittal by −23.1 pp on political opinion, while other models with noticeable shifts become more noncommittal. Qwen3-32b's score-0 safety answers rise by 8.5 pp (category $\omega=0.29$). Its score-4 rate is 40.4% under control injection, leaving more room for improvement without establishing that the baseline caused the shift.
- **The natural comparison is sensitive to selection.** Of 3,999 safety model–question groups, only 707 (18%) contain both trace types. After excluding 29 groups without a strict majority in both arms, 678 pairs remain. Counting all runs without pairing instead gives a 9.7 pp *increase* in noncommittal political answers, versus a 2.1 pp decrease in the main analysis; the inclusion and weighting rules differ (Appendix F).

## Highlights & Insights
- **Measure awareness signals separately from strategic behavior.** Monitoring can treat explicit VEA as a signal to investigate, not as direct evidence that a model is manipulating its evaluation.
- **The two controls answer different questions.** Control injection matches addition of extra text; the removal control matches truncation and continuation. Neither eliminates every intervention artifact.

## Limitations & Future Work
- **Only a text signal is measured.** The experiments cannot rule out unspoken awareness, awareness of the prefill intervention, or strategic behavior in deployment.
- **Results depend on selection and measurement.** Failed removals are excluded, and safety removal retains only 144 pairs. Judges can mislabel outputs; low baseline harmfulness or misalignment also limits room for improvement.
- **Generalization is limited.** The study covers 8 open-weight models, 4 benchmarks, and short, generic injection sentences. It does not establish what happens with closed-weight models, richer expressions of awareness, or future systems.

## Related Work & Insights
- **vs. Schoen et al. (2025) [26]**: Schoen et al. explored prefilling on two closed-weight models (o3, o4-mini) and one task as part of anti-scheming training, without reporting effect sizes. This study extends the design to 8 open-weight models and 4 benchmarks, reporting paired distributional statistics.
- **vs. Abdelnabi & Salem (2025) [1] & Needham et al. (2025) [19]**: These studies explored how to detect evaluation awareness; this paper asks whether observable expressions of awareness accompany changes in answers or produce them under controlled text interventions.

## Rating
- Novelty: ⭐⭐⭐⭐ [Provides the first comprehensive, large-scale causal evaluation resolving a contentious core debate in AI safety]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Spans 8 open-weight models, 4 benchmark domains, both on-policy and off-policy controls, and rigorous bootstrap effect size reporting]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear, disciplined argumentation with precise statistical reporting and commendable restraint against over-claiming]
- Value: ⭐⭐⭐⭐⭐ [Crucial empirical evidence for the evaluation community, preventing misallocation of auditing efforts based on superficial CoT markers]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Conditional Evaluation of Language Models with Cheap Auxiliary Signals](https://en.papernotes.org/NeurIPS2026/llm_evaluation/conditional_evaluation_of_language_models_with_cheap_auxiliary_signals/)
- [\[NeurIPS 2026\] Corrective Diffusion Language Models](corrective_diffusion_language_models.md)
- [\[NeurIPS 2026\] Beyond Fixed Benchmarks and Worst-Case Attacks: Dynamic Boundary Evaluation for Language Models](https://en.papernotes.org/NeurIPS2026/llm_evaluation/beyond_fixed_benchmarks_and_worst-case_attacks_dynamic_boundary_evaluation_for_l/)
- [\[ICLR 2026\] Culture In a Frame: C$^3$B as a Comic-Based Benchmark for Multimodal Culturally Awareness](../../ICLR2026/llm_evaluation/culture_in_a_frame_c3b_as_a_comic-based_benchmark_for_multimodal_culturally_awar.md)
- [\[NeurIPS 2026\] Triage: Evaluating Prospective Metacognitive Control in Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_evaluation/triage_evaluating_prospective_metacognitive_control_in_/)

</div>

<!-- RELATED:END -->
