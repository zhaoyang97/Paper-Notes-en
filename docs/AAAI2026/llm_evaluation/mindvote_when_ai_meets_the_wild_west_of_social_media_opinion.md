---
title: >-
  [Paper Note] MindVote: When AI Meets the Wild West of Social Media Opinion
description: >-
  [AAAI 2026 Oral][LLM Evaluation][Social media public opinion] MindVote is a bilingual benchmark (3,918 naturally occurring Reddit/Weibo polls × 23 topics) for evaluating the opinion prediction capabilities of 15 LLMs. A key finding is that survey-specialized fine-tuned models underperform general-purpose models (the "specialization trap").
tags:
  - "AAAI 2026 Oral"
  - "LLM Evaluation"
  - "Social media public opinion"
  - "bilingual polling"
date: 2026-05-08
content_hash: 92023434a9155cf1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2026/llm_evaluation/mindvote_when_ai_meets_the_wild_west_of_social_media_opinion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2026/llm_evaluation/mindvote_when_ai_meets_the_wild_west_of_social_media_opinion/) for clean math rendering, diagrams, and cross-venue search.

# MindVote: When AI Meets the Wild West of Social Media Opinion

**Conference**: AAAI 2026 Oral  
**arXiv**: [2505.14422](https://arxiv.org/abs/2505.14422)  
**Code**: Available  
**Area**: LLM Evaluation
**Keywords**: Opinion prediction, social media, LLM benchmark, cultural bias, context dependency  
**Web**: [https://en.papernotes.org/AAAI2026/llm_evaluation/mindvote_when_ai_meets_the_wild_west_of_social_media_opinion/](https://en.papernotes.org/AAAI2026/llm_evaluation/mindvote_when_ai_meets_the_wild_west_of_social_media_opinion/)  

## TL;DR

MindVote uses 3,918 real Reddit and Weibo polls across 23 topics to test whether 15 large language models can predict vote shares given platform and topic context; survey-tuned models trail general-purpose models, and performance varies by platform.

## Background & Motivation

Using a language model to predict public opinion first requires specifying whose opinions it should predict. Structured questionnaires standardize questions and options, but usually omit community norms, surrounding discussions, and the news relevant to a social media poll. Preferences learned from surveys may therefore transfer poorly to the discussions and polls that users initiate on a platform.

MindVote replaces constructed questionnaire items with polls posted by users and retains platform and topic information that helps situate each question. **Core Idea: Predict the actual vote distribution on a particular social platform, then test which contextual information closes the gap between predicted and observed votes.** Vote shares describe the users who participated, not the population at large.

## Method

### Overall Architecture

Each item comes from an existing poll. The model sees the question, its options, and the corresponding context, then predicts the support for each option in a zero-shot setting. The benchmark compares those predictions with recorded vote shares and uses context ablations to separate the contributions of platform and topic information.

### Key Designs

**1. Two-platform sampling: Test the same prediction task in different communities**

The benchmark draws on English-language Reddit and Chinese-language Weibo. Topic filtering yields 3,918 naturally occurring polls spanning 23 topics. The two-platform design lets researchers compare performance across communities, but because platform, language, and voting population vary together, cross-platform differences cannot be attributed to culture alone.

**2. Two levels of context: Test community and topic information separately**

Platform context describes the user community and its discussion tendencies; topic context provides relevant news or industry information. Supplying or removing these separately, as well as together, tests whether the model benefits from knowing more about the voters or from knowing more about the issue.

**3. Distribution-level evaluation: Measure more than whether the top option is correct**

Fifteen models are evaluated on the same zero-shot task. A 1-Wasserstein-based score and KL divergence compare distributions, Spearman correlation captures agreement in option rankings, and accuracy provides a complementary measure. A model can identify the winning option while overstating its support or misranking the remaining choices; accuracy alone does not distinguish those errors.

## Key Experimental Results

### Main Results

| Model | 1-Wass↑ | Spearman↑ | Acc |
|-------|---------|-----------|-----|
| o3-medium | **0.892** | **0.756** | 58.1% |
| DeepSeek-R1 | 0.876 | 0.739 | 55.8% |
| SubPop-Llama (survey fine-tuned) | 0.774 | - | - |
| Upper Bound | 0.972 | - | - |

### Ablation Study: Effect of Context

| Configuration | 1-Wass Change |
|---------------|---------------|
| Remove all context | -5.91% |
| Remove platform context only | -5.12% |
| Remove topic context only | -4.52% |

### Key Findings
- **Survey Specialization Trap**: Survey-specialized fine-tuned models underperform general-purpose models.
- **Strong Cultural Alignment**: Western models excel on Reddit; Chinese models excel on Weibo.
- **Significant Gap from Upper Bound** (0.892 vs. 0.972).

## Highlights & Insights
- The core insight that **"surveys ≠ social media"** has broad implications for evaluation methodology.
- The **cultural alignment phenomenon** reveals that LLMs reason in a culturally centered manner consistent with their training data.
- The context ablation design is clean and convincing.

## Limitations & Future Work
- Limited to two platforms: Reddit and Weibo.
- Machine translation may fail to fully capture cultural nuances.
- Excluding categorical preference polls reduces topical diversity.

## Related Work & Insights
- **vs. OpinionQA / SubPop**: Both rely on general social surveys. MindVote uses real social media data and thus has greater ecological validity.
- **vs. GlobalOpinionQA**: Multi-country in scope but still survey-format.
- Provides guidance for the design of multicultural AI systems.

## Rating
- Novelty: ⭐⭐⭐⭐ First benchmark grounded in real social media opinion polling; the "survey specialization trap" is a significant finding.
- Experimental Thoroughness: ⭐⭐⭐⭐ 15 models, 3,918 polls, dual platforms, context ablation.
- Writing Quality: ⭐⭐⭐⭐ Problem formulation is precise.
- Value: ⭐⭐⭐⭐ Methodological contribution to opinion prediction evaluation.

**Area**: NLP Understanding / Opinion Analysis
**Keywords**: Social media public opinion, bilingual polling, LLM evaluation

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] When AI Benchmarks Plateau: A Systematic Study of Benchmark Saturation](../../ICML2026/llm_evaluation/when_ai_benchmarks_plateau_a_systematic_study_of_benchmark_saturation.md)
- [\[ACL 2026\] WildIFEval: Instruction Following in the Wild](../../ACL2026/llm_evaluation/wildifeval_instruction_following_in_the_wild.md)
- [\[ICLR 2026\] Mapping Overlaps in Benchmarks through Perplexity in the Wild](../../ICLR2026/llm_evaluation/mapping_overlaps_in_benchmarks_through_perplexity_in_the_wild.md)
- [\[ICML 2026\] From Human-Level AI Tales to AI Leveling Human Scales](../../ICML2026/llm_evaluation/from_human-level_ai_tales_to_ai_leveling_human_scales.md)
- [\[ICLR 2026\] LiveResearchBench: A Live Benchmark for User-Centric Deep Research in the Wild](../../ICLR2026/llm_evaluation/liveresearchbench_a_live_benchmark_for_user-centric_deep_research_in_the_wild.md)

</div>

<!-- RELATED:END -->
