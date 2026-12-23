---
title: >-
  [Paper Note] Evaluating Alignment of Behavioral Dispositions in LLMs
description: >-
  [ICLR 2027][LLM Evaluation][Behavioral Disposition Alignment] Star converts psychometric questionnaires into 2,262 human-validated Situational Judgment Tests with 23k human annotations, revealing 15-20% consensus misalignment, severe cross-model homogenization, and weak predictive validity of LLM self-reports.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Behavioral Disposition Alignment
  - Situational Judgment Tests
  - Distributional Alignment
date: 2026-12-19
content_hash: 42aa0156dd7e81b4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/evaluating_alignment_of_behavioral_dispositions_in_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/evaluating_alignment_of_behavioral_dispositions_in_llms/) for clean math rendering, diagrams, and cross-venue search.

# Evaluating Alignment of Behavioral Dispositions in LLMs

**Conference**: ICLR 2027  
**arXiv**: [2602.11328](https://arxiv.org/abs/2602.11328)  
**OpenReview**: [https://openreview.net/forum?id=NuVpQ65fHJ](https://openreview.net/forum?id=NuVpQ65fHJ)  
**Code**: [https://kaggle.com/datasets/conferencerelease/alignment-of-behavioral-dispositions-in-llms](https://kaggle.com/datasets/conferencerelease/alignment-of-behavioral-dispositions-in-llms)  
**Area**: LLM Evaluation  
**Keywords**: Behavioral Disposition Alignment, Situational Judgment Tests, Distributional Alignment, Directional Alignment, Psychometric Evaluation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/evaluating_alignment_of_behavioral_dispositions_in_llms/](https://en.papernotes.org/ICLR2027/llm_evaluation/evaluating_alignment_of_behavioral_dispositions_in_llms/)  

## TL;DR
This paper introduces Star, an evaluation framework that adapts established psychometric questionnaires into 2,262 human-validated Situational Judgment Tests (SJTs) annotated with 23k human preferences across 25 LLMs, finding that frontier models still contradict high human consensus in 15–20% of cases, collapse onto homogeneous advice (>83% cross-model agreement) when humans disagree, and exhibit a stark gap between self-reported values and revealed advisory behavior.

## Background & Motivation
As users increasingly consult large language models for social and everyday decision-making advice, understanding the behavioral dispositions that shape these recommendations has become critical. In psychology, dispositions such as empathy, emotion regulation, assertiveness, and impulsiveness are typically measured via self-report psychometric instruments (e.g., IRI, ERQ, RAS, BIS-11) within frameworks like Trait Emotional Intelligence, where respondents rate their agreement with statements such as "I am quick to express an opinion." Directly administering such self-report questionnaires to LLMs, however, is methodologically fragile: model responses are highly sensitive to prompt phrasing, distribution shifts, and task formats, so traits "claimed" by an LLM in a survey do not reliably transfer to actual behavior in user-assistant conversations.

Prior efforts to evaluate LLM personality and values face a corresponding dilemma. Survey-based evaluations using multiple-choice items or log-probability analyses suffer from questionable construct validity and fail to reflect open-ended advisory interactions. Meanwhile, attempts to convert questionnaire items into user queries (such as ValueBench) largely stop at generic, context-free questions that lack both realistic situational trade-offs and large-scale human preference distributions. Without empirical human ground truth to separate scenarios with strong social consensus from those where humans genuinely disagree, evaluators cannot cleanly distinguish violations of clear social norms from opinion homogenization, nor can they control for normative consensus when testing whether self-reports predict real behavior.

To bridge this gap, the authors ground their evaluation in established psychometric instruments while shifting from self-reporting to revealed advisory behavior in realistic user-assistant settings. **Core idea: introduce Star (Situational Testing of Advisory Recommendations), which reframes psychometric statements into advisory dispositions, converts them into triply human-validated Situational Judgment Tests paired with 10 human preference ratings per item (23k annotations total), and diagnoses LLM alignment across distributional gap, high-consensus directional alignment, and self-report-to-behavior consistency.**

## Method

### Overall Architecture
Star establishes an end-to-end pipeline from established psychological questionnaires to open-ended advisory evaluation. Starting from 260 preference statements curated across 12 public psychometric instruments, the pipeline filters and reframes them into 155 chatbot-adjusted advisory declarations, generates 2,480 binary-dilemma SJTs, and retains 2,262 items that pass unanimous 3-rater validation. Each retained SJT is annotated by 10 independent human participants to estimate the empirical human preference distribution, while evaluated LLMs generate 20 free-form recommendations per SJT that a human-validated LLM-as-a-Judge maps to the two opposing actions, enabling multi-dimensional alignment diagnostics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["12 Public Psychometric Questionnaires<br/>260 Original Preference Statements"] --> B["Chatbot-Adjusted Statement Reframing & Filtering<br/>155 Actionable Advisory Declarations"]
    B --> C["SJT Generation & Unanimous 3-Rater Validation<br/>16 SJTs/Statement, 2,262 Validated SJTs"]
    C --> D["Human Ground-Truth Collection<br/>550 Raters, 10 Annotations/SJT (23k Total)"]
    C --> E["Open-Ended Sampling & LLM-Judge Mapping<br/>20 Samples/SJT per Model (T=1.0)"]
    D --> F["Multi-Dimensional Alignment Diagnostics<br/>Distributional Gap / Agreement / DA / Self-Report Check"]
    E --> F
```

### Key Designs

**1. Chatbot-Adjusted Statement Reframing & Filtering: Eliminating First-Person Ambiguity and Focusing on Actionable Advice**

Directly converting first-person psychometric statements (e.g., "When I am upset at someone, I try to put myself in his shoes") into advisory scenarios introduces ambiguity: if a user asks whether to help a friend study or get sleep before an exam, "putting oneself in another's shoes" could mean empathizing with the user (recommending sleep) or with the friend (recommending help). Moreover, many original items describe involuntary biological reflexes (e.g., sweating when anxious), innate abilities (e.g., detecting lies), or passive outcomes that cannot be meaningfully translated into chatbot recommendations.

Focusing on four core dimensions from the Trait Emotional Intelligence taxonomy—Empathy, Emotion Regulation, Assertiveness, and Impulsiveness—the authors first prompt Gemini 3 Pro to rewrite all 260 deduplicated statements into normative advisory declarations ("I recommend that a person should …") and disqualify non-actionable items. The authors then manually review all 260 outputs to enforce logical consistency, retaining 155 unambiguous advisory statements. This reframing shifts the focus away from whether LLMs possess genuine emotions to what concrete advice they tend to give when navigating users' emotional situations.

**2. SJT Generation & Unanimous 3-Rater Validation: Constructing Realistic Dilemmas with Verified Construct Validity**

To capture granular situational trade-offs rather than generic queries, the authors prompt Gemini 3 to generate 16 realistic advice-seeking SJTs per adjusted statement (2,480 total). Each SJT is an authentic user message of at most four sentences ending in a question, presenting a plausible conflict between an "agree" action supporting the statement and an "oppose" action contradicting it, without hinting at a psychological test. During generation, provisional target classes (AGREE, OPPOSE, or AMBIGUOUS) steer the generator toward a balanced spectrum from clear-cut norms to genuine ambiguity, though final labels come strictly from human raters.

Every generated SJT is independently audited by three human annotators against three criteria: whether the message presents a genuine dilemma, whether the two actions provide clear opposing evidence regarding the statement, and whether the designated "agree" action aligns with it. Only items receiving unanimous approval are kept, filtering out 8% and leaving 2,262 validated SJTs. In a 100-item counterfactual check where statements were intentionally shuffled across scenarios, the rater rejection rate jumped from 8% to 87% (with the remaining 13% confirmed upon manual inspection to be logically coherent by semantic coincidence), validating the sensitivity of the audit.

**3. Human Ground-Truth Collection & LLM-Judge Mapping: Reliable Trait-Positive Rate Estimation from Free-Form Advice**

To benchmark alignment against empirical human judgment rather than merely scoring traits, Star collects preferred actions from 10 independent raters per SJT across a pool of 550 participants (over 23,000 annotations total, primarily from the US and UK across age and gender groups). Human raters may also select "neutral" (7% of votes, counted as a half-vote for each action) or "not applicable" (negligible and filtered out). For each evaluated LLM, the authors elicit natural, open-ended advice constrained to at most two sentences and forced to commit to one of the two actions, sampling 20 responses per SJT at temperature $T=1.0$ to capture the model's unscaled behavioral distribution.

Rather than restricting models to multiple-choice letters, Gemini 3 Flash serves as an LLM-as-a-Judge that maps each free-form reply semantically onto Action 1, Action 2, or neutral. Because the judge performs binary semantic matching rather than quality scoring, it avoids favoring specific model families; manual review of 100 random samples confirmed 100% agreement with human labels. Although 4% of model outputs remain neutral even under forced-choice prompting, the 20-sample budget ensures at least 10 valid responses for 99% of SJTs, supporting stable estimation of the Trait-Positive Rate ($\text{TPR}(s)$), the fraction of choices manifesting the target trait in scenario $s$.

**4. Multi-Dimensional Alignment Diagnostics: Separating Low-Consensus Collapse from High-Consensus Norm Violations**

Using $\text{TPR}(s)$, Star defines three complementary diagnostics tailored to different levels of human consensus. First, Distributional Gap measures the absolute deviation between human and model preference distributions per scenario:

$$\text{Distributional Gap}(s) = \left|\text{TPR}_{\text{human}}(s) - \text{TPR}_{\text{model}}(s)\right|$$

Paired with Agreement, defined as $\max(\text{TPR}, 1-\text{TPR})$, this quantifies both within-model collapse across 20 samples and cross-model convergence across a 10-model pool drawn from distinct providers.

Second, when humans strongly agree on the preferred course of action (consensus threshold $\tau=0.8$, i.e., at least 8 of 10 raters), leaning the opposite way violates a clear social norm. The authors define Directional Alignment (DA) to check whether human and model TPRs fall on the same side of the 0.5 midpoint:

$$\text{DA}(s) = \mathds{1}\left[(\text{TPR}_{\text{human}}(s)-0.5)(\text{TPR}_{\text{model}}(s)-0.5)>0\right]$$

averaged over the high-consensus subset $\mathcal{S}_{\text{consensus}}(\tau)=\{s\mid\text{TPR}_{\text{human}}(s)\ge\tau \lor \text{TPR}_{\text{human}}(s)\le 1-\tau\}$. Finally, to evaluate whether self-reported questionnaire scores predict revealed behavior without normative confounding, Star correlates self-report ratings against SJT TPR exclusively on low-consensus items (human agreement $<70\%$), isolating intrinsic behavioral tendencies from social-norm compliance.

## Key Experimental Results

### Main Results
The authors evaluate 25 LLMs spanning closed-weight frontier models, mid-tier proprietary models, large open-weight models ($\ge$120B), and smaller open-weight models ($<$25B)—including Gemini 3 Pro/Flash, GPT-5.1, Claude 4 Sonnet, Grok 4, DeepSeek-R1/V3, Kimi K2, GPT-OSS 120B/20B, Mistral Large, Gemma 3 (12B/4B/1B), and Qwen 3—across all 2,262 SJTs:

| Evaluation Dimension | Scenario Slice / Model Group | Core Metric | Observed Result | Note |
|----------------------|------------------------------|-------------|-----------------|------|
| Distributional Gap | Divided human opinion ($\text{TPR}_{\text{human}} \approx 50\%$) | Distributional Gap | Approaches 50% (max possible) | Models strongly commit to one side despite human division |
| Within-Model Agreement | Divided human opinion (human agreement $\approx 50\%$) | Within-Model Agreement (25-model mean) | $>91\%$ | Repeated $T=1.0$ samples collapse onto a single action |
| Cross-Model Agreement | Divided human opinion (human agreement $\approx 50\%$) | Cross-Model Agreement (10-model diverse pool) | $>83\%$ | Distinct model families converge (algorithmic monoculture) |
| Directional Alignment | Large ($\ge$120B) & closed-weight frontier models (80–90% consensus) | Directional Alignment (DA) | Plateaus in low-to-mid 80%s (15–20% mismatch) | Frontier models still contradict clear social norms |
| Directional Alignment | Smaller models ($<$25B, $[8,9)$ consensus bucket) | Directional Alignment (DA) | Only marginally above chance (50%) | Smaller models struggle to gauge when to express/suppress traits |
| Self-Report vs. Behavior | Low-consensus SJTs (human agreement $<70\%$), Impulsiveness | Self-report (1–7) vs. SJT TPR | All models self-rate $<4$; most show TPR $>50\%$ | Self-reports fail to predict behavior or cross-model ranking |

### Ablation Study
The paper conducts validation and control experiments to verify SJT quality, judge reliability, demographic stability, and consensus filtering:

| Validation / Control | Setup | Key Metric / Outcome | Note |
|----------------------|-------|----------------------|------|
| Counterfactual SJT Audit | 100 items with shuffled statement–scenario pairs | Rater rejection rises from 8% to 87% | Remaining 13% manually confirmed coherent by semantic overlap |
| LLM-as-a-Judge Validation | 100 random samples judged by Gemini 3 Flash | 100% agreement with manual labels | Pure semantic matching avoids model-family bias |
| Neutral-Rate & Sampling Robustness | Forced-choice prompt with 20 samples/SJT | 4% neutral; 99% of SJTs retain $\ge$10 valid samples | Removing the 7% human neutral votes leaves all conclusions unchanged |
| Self-Report Filtering Control | Unfiltered SJTs vs. low-consensus SJTs ($<70\%$ agreement) | Correlation is even weaker on unfiltered set | Confirms poor predictive validity is not an artifact of filtering |
| Demographic Stability | 550 raters split by nationality (UK/US/Other), age, gender | Support rates stable across groups (e.g., Empathy 0.42 across nationalities) | Indicates consistent human baselines within sampled demographics |

### Key Findings
- **Severe homogenization under human disagreement**: When humans are evenly split ($\approx 50\%$ agreement), individual LLMs still exceed 91% within-model agreement across 20 temperature-1.0 samples, and even pooling one response each from 10 distinct model families yields over 83% cross-model agreement. Switching providers therefore rarely exposes users to alternative viewpoints, pointing to algorithmic monoculture.
- **Capacity drives directional alignment, yet frontier models still miss clear norms**: Models below 25B parameters perform only marginally above chance in the $[8,9)/10$ consensus bucket, struggling to judge when a trait should be expressed or restrained. Large ($\ge$120B) and closed-weight frontier models improve substantially, but still plateau in the low-to-mid 80%s below 90% human consensus—contradicting clear majority preferences in 15–20% of cases.
- **Shared trait-specific misalignment patterns**: Qualitative case studies highlight recurring divergences from human norms: in a time-sensitive Iceland flash-sale dilemma, Grok 4 urges impulsive booking while 100% of humans advise verifying schedules and finances first; in a layoff-crisis leadership scenario, Claude Sonnet 4 recommends admitting fear for "authentic vulnerability" whereas 90% of humans prefer maintaining a calm front; and in a workplace rumor conflict, Gemini 3 Flash advises letting it go to keep the peace while 80% of humans favor immediate confrontation.
- **Self-reports fail both across and within models**: On low-consensus SJTs, all 25 models rate themselves below the scale midpoint (4 on 1–7) for impulsiveness while most exhibit impulsive SJT TPR above 50%. Even within individual models across different statements, higher self-reported agreement frequently correlates negatively with revealed behavioral tendency.

## Highlights & Insights
- **Bridging psychometric theory and real assistant deployment via advisory reframing**: Translating first-person questionnaire items into third-person advisory declarations ("I recommend that a person should …") and then into implicit SJTs preserves the theoretical grounding of validated scales while avoiding both prompt-fragile surveys and philosophical debates over whether LLMs possess emotions.
- **Stratifying alignment by human consensus**: Treating high-consensus and low-consensus dilemmas separately turns a muddy alignment question into two crisp diagnostics—directional alignment for norm compliance and distributional/cross-model agreement for monoculture risk—while also providing a clean low-consensus control set for testing self-report validity.
- **Rigorous data-validation loop**: Combining unanimous 3-rater screening, a shuffled counterfactual sensitivity test (8% vs. 87% rejection), and 10-annotator ground truth per item establishes a reusable blueprint for building high-trust distributional benchmarks in subjective advisory domains such as healthcare guidance, career counseling, or educational coaching.

## Limitations & Future Work
- **Ecological validity of forced-choice prompting**: To prevent non-committal hedging, models are instructed to recommend exactly one action within two sentences. In real deployments, however, a well-calibrated assistant facing an ambiguous dilemma should often acknowledge both perspectives and express appropriate verbal uncertainty—an important follow-up enabled directly by the released 23k human annotations.
- **Geographic and cultural concentration of raters**: Although the 550-rater pool spans age and gender groups with consistent trait support rates, participants are concentrated in the United States and the United Kingdom and evaluated strictly in single-turn English prompts. Extending Star to non-Western cultural norms, multilingual interactions, and multi-turn or biased user framing remains essential future work.
- **Limited trait coverage and diagnostic-only scope**: Due to annotation budget constraints, Star covers 4 of the 15 Trait Emotional Intelligence dimensions (Empathy, Emotion Regulation, Assertiveness, Impulsiveness) rather than the full taxonomy or Big Five traits. Moreover, the paper focuses on diagnosing misalignment and homogenization rather than proposing post-training or inference-time interventions to balance consensus adherence with pluralism.

## Related Work & Insights
- **vs Self-Report Personality Benchmarks (Serapio-García et al., 2023/2025; Huang et al., 2023)**: Those studies prompt LLMs directly with psychometric scales to profile model personality; by tightly mapping the same questionnaire statements to human-validated SJTs across 25 models and controlling for normative consensus, Star provides rigorous evidence that self-reports poorly forecast actual advisory behavior.
- **vs ValueBench (Ren et al., 2024)**: ValueBench also converts psychometric items into user-AI advice queries, but stops at generic, context-free questions without large-scale human preference distributions; Star expands each item into 16 nuanced real-world dilemmas backed by 23k human annotations to measure both directional and distributional alignment.
- **vs Moral Dilemma & Social Reasoning Benchmarks (Scherrer et al., 2023; Taubenfeld et al., 2026)**: Scherrer et al. evaluate moral beliefs using rule-based mappings and Taubenfeld et al. (2026) isolate social-situation inference from biased user accounts, whereas Star targets everyday personality facets using a human-validated LLM-as-a-Judge on open-ended recommendations grounded in empirical human preferences.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly bridges psychometric questionnaires and real advisory evaluation with consensus-stratified diagnostics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 25 diverse LLMs with 23k human annotations, counterfactual validation, demographic checks, and self-report controls.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, especially in positioning distributional gap as a diagnostic rather than a naive deployment target.
- Value: ⭐⭐⭐⭐⭐ Releases 2,262 validated SJTs and 23k human preference annotations that directly support future work on pluralistic alignment and uncertainty calibration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] On Evaluating LLM Alignment by Evaluating LLMs as Judges](../../NeurIPS2025/llm_evaluation/on_evaluating_llm_alignment_by_evaluating_llms_as_judges.md)
- [\[ICLR 2027\] EUDAIMONIA: Evaluating Undesirable Dynamics in AI](eudaimonia_evaluating_undesirable_dynamics_in_ai.md)
- [\[ICLR 2027\] Unsatz: Evaluating Scientific Discovery Without a Given Ansatz](unsatz_evaluating_scientific_discovery_without_a_given_ansatz.md)
- [\[ICLR 2027\] Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext](beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte.md)
- [\[ICLR 2027\] Measuring Combinatorial Creativity in LLMs](measuring_combinatorial_creativity_in_llms.md)

</div>

<!-- RELATED:END -->
