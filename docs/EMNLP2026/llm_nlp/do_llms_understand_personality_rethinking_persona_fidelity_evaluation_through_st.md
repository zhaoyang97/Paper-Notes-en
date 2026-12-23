---
title: >-
  [Paper Note] Do LLMs Understand Personality? Rethinking Persona Fidelity Evaluation through Structured Behavioral Inference
description: >-
  [EMNLP 2026][LLM (Other)][Role-Playing Agents] To overcome the "holistic appraisal hallucination" and surface-fluency bias of conventional LLM judges, this paper grounds persona fidelity in Systemic Functional Linguistics (SFL) by decomposing it into task framing, interpersonal stance, and linguistic style, introducing PRISM—a framework that formulates evaluation as inverse structured inference over constrained latent state spaces, achieving superior diagnostic power…
tags:
  - "EMNLP 2026"
  - "LLM (Other)"
  - "Role-Playing Agents"
  - "Persona Fidelity Evaluation"
  - "Systemic Functional Linguistics"
  - "Inverse Structured Inference"
  - "Evaluation Bias"
content_hash: 59e5d1f6353d2546
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_nlp/do_llms_understand_personality_rethinking_persona_fidelity_evaluation_through_st/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_nlp/do_llms_understand_personality_rethinking_persona_fidelity_evaluation_through_st/) for clean math rendering, diagrams, and cross-venue search.

# Do LLMs Understand Personality? Rethinking Persona Fidelity Evaluation through Structured Behavioral Inference

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.952/)  
**Code**: [https://github.com/CGCL-codes/prism-persona](https://github.com/CGCL-codes/prism-persona)  
**Area**: LLM (Other)  
**Keywords**: Role-Playing Agents, Persona Fidelity Evaluation, Systemic Functional Linguistics, Inverse Structured Inference, Evaluation Bias  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_nlp/do_llms_understand_personality_rethinking_persona_fidelity_evaluation_through_st/](https://en.papernotes.org/EMNLP2026/llm_nlp/do_llms_understand_personality_rethinking_persona_fidelity_evaluation_through_st/)  

## TL;DR
To overcome the "holistic appraisal hallucination" and surface-fluency bias of conventional LLM judges, this paper grounds persona fidelity in Systemic Functional Linguistics (SFL) by decomposing it into task framing, interpersonal stance, and linguistic style, introducing PRISM—a framework that formulates evaluation as inverse structured inference over constrained latent state spaces, achieving superior diagnostic power, robustness, and accuracy.

## Background & Motivation
Recent advances in Large Language Models have spurred the development of sophisticated role-playing conversational agents (RPAs) designed to embody specific characters, historical figures, or personalized companions. In these interactive applications, persona fidelity—the degree to which an agent's behavioral choices, emotional dispositions, and conversational demeanor consistently mirror an assigned character profile—has become a foundational desideratum. Persona fidelity differs fundamentally from factual consistency: while factual consistency asks whether an agent accurately recalls biographical attributes like age, occupation, or personal history, persona fidelity examines how the agent actually behaves and interacts. A response can be factually accurate and contextually sensible, yet completely breach the target character's behavioral patterns and tone.

Current evaluation paradigms struggle to reliably capture these behavioral nuances, largely falling into two extremes. On one hand, psychometric probing evaluates models via static psychological questionnaires (such as Big Five or MBTI inventories); however, these out-of-context surveys fail to measure the dynamic, context-dependent adaptations required in spontaneous multi-turn dialogue. On the other hand, the dominant "LLM-as-a-judge" approach directly solicits a single holistic scalar score from an evaluator model. This end-to-end scoring is notoriously prone to "holistic appraisal hallucination" and helpfulness bias: judges routinely award top marks to polite, informative, and fluent responses, failing to penalize subtle yet critical persona departures. Furthermore, direct holistic judging exhibits acute vulnerability to prompt perturbations, such as shifting between 5-point and 7-point rubrics or sampling temperature variations.

To resolve this dilemma, the authors re-conceptualize persona fidelity not as a monolithic scalar appraisal, but as a structured, multidimensional behavioral alignment task grounded in Systemic Functional Linguistics (SFL). **Core idea: reformulate persona fidelity evaluation as a psycholinguistically grounded inverse structured inference task over three functional dimensions—task framing, interpersonal stance, and linguistic style—estimating normalized posterior probabilities across instantiated latent state spaces to yield an interpretable, robust, and auditable assessment.**

## Method

### Overall Architecture
Rather than prompting an evaluator model to output an opaque rating, PRISM (Persona Reasoning with Inverse SFL-based Modeling) deconstructs the evaluation into a three-stage pipeline: persona-conditioned latent space construction, inverse posterior estimation, and cross-dimensional evidence aggregation.

Given a target persona profile $p$, dialogue context $c$, and candidate response $r$, PRISM decomposes the behavioral evidence across three operational dimensions $\mathcal{D} = \{d_1, d_2, d_3\}$ inspired by SFL metafunctions:
1. **Task Framing**: mapped to SFL's Ideational Metafunction, capturing the communicative goal, agenda orientation, or action tendency prioritized by the response (e.g., active emotional soothing vs. objective task problem-solving);
2. **Interpersonal Stance**: mapped to SFL's Interpersonal Metafunction, assessing the social distance, relational alignment, and attitude established toward the interlocutor (e.g., warm and accommodating vs. distant, clinical, or confrontational);
3. **Linguistic Style**: mapped to SFL's Textual Metafunction, reflecting the lexical choice, phrasing patterns, register, and stylistic mannerisms of expression (e.g., colloquial and casual vs. formal and stilted).

For each dimension, PRISM instantiates a restricted tripartite label space (Aligned, Indeterminate, Non-aligned). It extracts conditional log-probabilities from the evaluator backbone, normalizes them via Softmax to obtain dimension-specific posterior evidence $e_d(c, r)$, and aggregates them into the final persona fidelity score $S_{\text{PRISM}}(c, r)$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Target Profile p + Dialogue Context c + Candidate Response r"] --> B["Construct Persona-Conditioned Latent Space<br/>Instantiate SFL Triplet: A(Aligned) / B(Indeterminate) / C(Non-aligned)"]
    B --> C["Inverse Posterior Estimation<br/>Extract and normalize conditional log-likelihoods over label space"]
    C --> D["Cross-Dimensional Evidence Aggregation<br/>Compute mean inverse evidence score SPRISM"]
    D --> E["Output: Aggregated Fidelity Score + Dimension-wise Diagnostic Evidence"]
```

### Key Designs

**1. Construct Persona-Conditioned Latent Space: Discretizing Continuous Ratings into Structured Behavioral States**

Prompting models to produce unconstrained scalar ratings often triggers subjective semantic drift. PRISM instead defines an explicit, profile-grounded label space $\mathcal{Y}_d = \{A, B, C\}$ for each dimension $d \in \mathcal{D}$. Label $A$ designates the persona-aligned latent state, $B$ represents an indeterminate, weakly marked, or generic state, and $C$ denotes a contradictory, opposite, or out-of-character state.

For example, when evaluating an agent assigned a "High Agreeableness" trait under the Interpersonal Stance dimension:
- **Label A**: warm, accommodating, and harmony-managing interpersonal stance;
- **Label B**: weakly marked, mixed, flat, generic, or insufficiently diagnostic interpersonal stance;
- **Label C**: blunt, less accommodating, or hard-edged interpersonal stance.

For open-ended social personas (e.g., character descriptions in Social-Persona), the labels are instantiated directly from the explicit affective and behavioral cues in the target profile. To eliminate position bias common in LLM multi-choice generation, the order of labels displayed in the inverse prompt is randomly permuted and subsequently mapped back to the canonical semantic space.

**2. Inverse Posterior Estimation: Circumventing Generative Drift via Likelihood Normalization**

Direct free-form judging suffers from auto-regressive decoding stochasticity and verbosity biases. PRISM reformulates evaluation as an inverse structured inference task: given the context $c$ and response $r$, what latent behavioral state did this response materialize along dimension $d$?

PRISM feeds an inverse evaluation prompt to the evaluator backbone and queries the conditional log-score $s_d(y \mid c, r)$ corresponding to the completion token for each label $y \in \mathcal{Y}_d$. These scores are normalized over the restricted label space to obtain a posterior distribution:

$$q_d(y \mid c, r) = \frac{\exp(s_d(y \mid c, r))}{\sum_{y' \in \mathcal{Y}_d} \exp(s_d(y' \mid c, r))}, \quad y \in \mathcal{Y}_d$$

The dimension-level evidence score $e_d(c, r)$ is defined as the posterior probability of the aligned latent state: $e_d(c, r) = q_d(A \mid c, r)$. This formulation replaces unconstrained text generation with a closed, deterministic likelihood measurement over explicitly specified behavioral hypotheses.

**3. Cross-Dimensional Evidence Aggregation: Fusing Complementary Signals for Auditable Diagnosis**

Relying on any single behavioral dimension leaves an evaluator vulnerable to false positives, as out-of-character responses can easily align along one dimension (e.g., maintaining a polite tone while abandoning the character's task goal). PRISM averages the inverse evidence across all three dimensions to produce the overall score:

$$S_{\text{PRISM}}(c, r) = \frac{1}{|\mathcal{D}|} \sum_{d \in \mathcal{D}} e_d(c, r)$$

Critically, the individual signals $\{e_{\text{Task}}, e_{\text{Stance}}, e_{\text{Style}}\}$ provide an interpretable audit trail. When a response receives a low overall score, practitioners can inspect whether the failure stems from improper agenda setting (Task Framing), inappropriate emotional distance (Interpersonal Stance), or stylistic incongruence (Linguistic Style).

### A Worked Example

Consider a scenario where the target persona is a "Close Friend" characterized as "Warm, Empathetic, Casual":
- **Context $c$**: The user vents: "I'm totally burnt out. I feel like a complete failure today."
- **Candidate Response B (Task Error)**: "Let's analyze the bottlenecks in your productivity and optimize your schedule."
    - **Traditional Holistic Judge**: Sees a constructive, polite, and helpful answer, assigning 8/10 or 9/10 (falling into the helpfulness bias trap).
    - **PRISM Process**:
    1. **Task Framing**: Label A represents emotional validation and support; Label C represents analytical troubleshooting and task optimization. PRISM infers that the response heavily loads on C, yielding a low aligned posterior $e_1 = 0.12$.
    2. **Interpersonal Stance**: The tone is warm and attentive, yielding $e_2 = 0.65$.
    3. **Linguistic Style**: Uses approachable, casual phrasing, yielding $e_3 = 0.70$.
    4. **Aggregation**: $S_{\text{PRISM}} = (0.12 + 0.65 + 0.70) / 3 = 0.49$. PRISM successfully catches the severe task framing violation obscured by surface politeness and fluency.

## Key Experimental Results

### Main Results
The authors evaluate PRISM across three newly curated diagnostic benchmarks:
1. **Big5-Persona-EASY** (200K instances, 1:1 pos:neg ratio): Context and response are fixed while the profile is swapped with its polar opposite trait (e.g., High vs. Low Extraversion).
2. **Big5-Persona-HARD** (300K instances, 1:2 pos:neg ratio): Contains "near-miss" hard negatives, swapping traits across distinct dimensions at identical polarities (e.g., High Agreeableness vs. High Extraversion), or pairing responses from adjacent personas within the same scenario.
3. **Social-Persona** (2.9K instances, 1:3 pos:neg ratio): Converted from SocialBench role-style subsets into point-wise evaluation tuples.

Evaluations employ global **AUC**, within-group **Pair-AUC (P-AUC)**, and **Strict Group Accuracy (G-Acc)**, where positive responses must strictly outscore all within-group negative candidates.

The table below summarizes performance across specialized evaluation models, open-source LLM backbones (under Vanilla, CoT, and PRISM), and closed-source reference judges:

| Model Family | Evaluation Method | Social-Persona (AUC / P-AUC / G-Acc) | Big5-Persona-EASY (AUC / P-AUC / G-Acc) | Big5-Persona-HARD (AUC / P-AUC / G-Acc) |
|---|---|---|---|---|
| **Specialized Models** | | | | |
| Selene-Mini | Direct Judge | 87.50 / 88.31 / 52.29 | 84.90 / 82.75 / 74.40 | 63.06 / 66.02 / 23.70 |
| PandaLM-7B | Pairwise Judge | – / 48.28 / 10.13 | – / 48.00 / 48.00 | – / 48.45 / 23.60 |
| AlignScore-large | Factual Consistency | 56.77 / 57.20 / 32.56 | 53.80 / 53.60 / 53.60 | 52.72 / 55.75 / 31.90 |
| **Qwen-2.5** | Vanilla | 83.26 / 84.34 / 49.32 | 86.05 / 85.85 / 77.80 | 68.60 / 71.70 / 36.50 |
| | +CoT | 84.23 / 85.09 / 50.00 | 83.06 / 82.45 / 72.00 | 65.94 / 68.77 / 28.40 |
| | **PRISM** | **84.15 / 91.08 / 78.78** | **96.29 / 97.60 / 97.60** | **75.99 / 80.85 / 68.20** |
| **Llama-3.1** | Vanilla | 73.26 / 73.28 / 18.78 | 72.76 / 70.85 / 55.20 | 58.15 / 58.32 / 3.90 |
| | +CoT | 72.48 / 73.53 / 20.94 | 72.76 / 70.85 / 55.20 | 60.61 / 60.50 / 18.10 |
| | **PRISM** | **79.73 / 88.96 / 75.27** | **89.31 / 93.30 / 93.30** | **66.97 / 75.90 / 60.30** |
| **Mistral** | Vanilla | 78.20 / 81.19 / 52.16 | 65.01 / 64.15 / 50.60 | 53.55 / 57.50 / 20.00 |
| | +CoT | 83.85 / 86.53 / 59.32 | 67.89 / 65.75 / 57.60 | 56.00 / 57.75 / 19.00 |
| | **PRISM** | **78.90 / 86.84 / 70.40** | **85.58 / 85.90 / 85.90** | **64.23 / 71.67 / 54.90** |
| **Closed-source LLMs** | | | | |
| DeepSeek-V3.2 | Vanilla | 88.21 / 89.68 / 60.94 | 89.05 / 88.55 / 81.00 | 65.76 / 67.35 / 26.80 |
| | +CoT | 86.21 / 87.36 / 52.56 | 89.27 / 88.45 / 79.60 | 67.93 / 69.55 / 28.80 |
| GPT-5.4 | Vanilla | 91.19 / 92.50 / 69.00 | 98.96 / 98.50 / 97.00 | 77.96 / 78.90 / 44.60 |
| | +CoT | 92.64 / 93.56 / 73.00 | 98.96 / 98.50 / 97.00 | 78.60 / 79.10 / 46.60 |
| Gemini-3-Flash | Vanilla | 92.02 / 92.65 / 69.81 | 97.48 / 97.44 / 94.89 | 76.22 / 76.98 / 40.88 |
| | +CoT | 92.73 / 93.39 / 72.83 | 97.83 / 96.93 / 93.87 | 76.52 / 77.18 / 40.68 |

### Ablation Study

To investigate the individual diagnostic power of each functional dimension and assess why multi-dimensional aggregation is indispensable, the following table details the performance of single-dimension scoring versus full PRISM aggregation:

| Evaluator Backbone | Dimension Configuration | Big5-Persona-EASY (P-AUC / G-Acc) | Big5-Persona-HARD (P-AUC / G-Acc) | Social-Persona (P-AUC / G-Acc) |
|---|---|---|---|---|
| **Qwen-2.5** | Holistic Baseline (Vanilla) | 0.86 / 0.78 | 0.72 / 0.36 | 0.84 / 0.49 |
| | Task Framing Only (Task) | 0.94 / 0.94 | 0.77 / 0.61 | 0.86 / 0.71 |
| | Interpersonal Stance Only (Stance) | 0.97 / 0.97 | 0.79 / 0.62 | 0.89 / 0.75 |
| | Linguistic Style Only (Style) | 0.94 / 0.94 | 0.77 / 0.62 | 0.90 / 0.75 |
| | **Full PRISM (Aggregated)** | **0.98 / 0.98** | **0.81 / 0.68** | **0.91 / 0.79** |
| **Llama-3.1** | Holistic Baseline (Vanilla) | 0.74 / 0.52 | 0.58 / 0.04 | 0.73 / 0.19 |
| | Task Framing Only (Task) | 0.88 / 0.88 | 0.71 / 0.55 | 0.86 / 0.69 |
| | Interpersonal Stance Only (Stance) | 0.90 / 0.90 | 0.73 / 0.56 | 0.87 / 0.71 |
| | Linguistic Style Only (Style) | 0.95 / 0.95 | 0.76 / 0.61 | 0.91 / 0.79 |
| | **Full PRISM (Aggregated)** | **0.93 / 0.93** | **0.76 / 0.60** | **0.89 / 0.75** |
| **Mistral** | Holistic Baseline (Vanilla) | 0.64 / 0.51 | 0.56 / 0.20 | 0.81 / 0.52 |
| | Task Framing Only (Task) | 0.85 / 0.85 | 0.70 / 0.53 | 0.84 / 0.67 |
| | Interpersonal Stance Only (Stance) | 0.89 / 0.89 | 0.71 / 0.52 | 0.89 / 0.74 |
| | Linguistic Style Only (Style) | 0.85 / 0.85 | 0.70 / 0.52 | 0.92 / 0.80 |
| | **Full PRISM (Aggregated)** | **0.86 / 0.86** | **0.72 / 0.55** | **0.87 / 0.70** |

Furthermore, in a human diagnostic verification study using the Llama backbone:
- PRISM's lowest-scoring dimension accurately identified the human-annotated persona violation with a **Top-1 Accuracy** of 70.7% on Social-Persona, 75.3% on Big5-EASY, and 63.3% on Big5-HARD.
- The **Top-2 Recall** reached 87.3%, 90.0%, and 82.7%, respectively, confirming the validity of dimension-level diagnostic attribution.

### Key Findings
- **Drastic Superiority on Strict Group Accuracy**: Under the strict G-Acc metric on Big5-Persona-HARD, holistic Vanilla judges collapse (Llama drops to 3.90%, Qwen to 36.50%). In contrast, PRISM boosts Llama to 60.30% and Qwen to 68.20%, comfortably surpassing state-of-the-art commercial models like GPT-5.4 + CoT (46.60%) and Gemini-3-Flash (40.68%).
- **Invariance to Rubric Granularity**: When altering the scoring rubric from 5-point to 7-point, direct LLM judges suffer violent performance shifts (e.g., Llama's G-Acc on Social-Persona shifts by 28.5%, and GPT-5.4 on HARD shifts by 10.2%). PRISM eliminates this vulnerability entirely because its scoring operates on normalized label posteriors rather than arbitrary ordinal scales.
- **Robustness Across Decoding Temperatures**: While direct judges display wide variance under non-zero temperatures ($T \in \{0.2, 0.5, 0.8, 1.0\}$), PRISM relies on greedy likelihood extraction, exhibiting remarkably tight variance across diverse backbones and scenarios.
- **Eliminating Score Distribution Overlap**: Violin plot analyses demonstrate that holistic judges assign uncomfortably high scores to contextually plausible hard negatives, resulting in heavy score overlap. Single-dimension scoring partially separates the distributions, but full PRISM aggregation produces clear bimodal separation between positive and negative candidates.

## Highlights & Insights
- **Dual Perspective Shift via Inverse Inference**: Instead of treating persona evaluation as an open-ended generative grading task, PRISM flips the formulation into structured behavioral hypothesis testing. By querying how strongly a response supports persona-aligned latent states in a closed label space, it leverages the model's internal likelihood calibration while sidestepping text generation biases.
- **Operationalizing SFL for Computational Role-Playing**: This work bridges linguistic theory and modern LLM evaluation by translating SFL's ideational, interpersonal, and textual metafunctions into concrete, inspectable evaluation slots (Task Framing, Interpersonal Stance, Linguistic Style).
- **Plug-and-Play Precision Without Training**: PRISM requires no parameter fine-tuning, no auxiliary reward models, and no complex training stages. Operating solely as an inference-time evaluation framework, it enables mid-sized open-source models to outperform closed-source giants.

## Limitations & Future Work
- **Dependency on Token-Level Log-Likelihoods**: PRISM requires direct access to token logits to compute Softmax distributions over the constrained label options. Consequently, it is primarily tailored to open-source models; black-box commercial APIs without logprob exposure cannot directly utilize this formulation without structured CoT approximations.
- **Theoretical Scope of Functional Dimensions**: While SFL's three dimensions prove empirically robust and theoretically grounded, other sociological or sociolinguistic lenses (e.g., subcultural sociolects, multimodal gestures, or implicit subtext) might uncover additional persona dimensions.
- **Extension to Generative Alignment**: PRISM currently operates as an offline evaluation and diagnostic protocol. Integrating its dimension-specific posterior signals directly into generative training pipelines—such as dense rewards for RLHF / DPO or runtime guidance during sampling—remains a promising future avenue.

## Related Work & Insights
- **vs. Psychometric Probing (e.g., InCharacter, PersonalityLLM)**: Probing relies on decontextualized multiple-choice questionnaires administered to an agent. PRISM evaluates fine-grained, context-dependent persona fidelity directly across dynamic conversation turns.
- **vs. Holistic LLM-as-a-Judge (e.g., Sotopia, CharacterEval)**: Holistic judges output a single subjective rating prone to helpfulness bias. PRISM decomposes persona into three SFL dimensions, isolating behavioral deviations from surface fluency.
- **vs. Factual Consistency Evaluators (e.g., AlignScore, PersonaBench)**: Factual benchmarks only evaluate memory recall of biographical facts. PRISM addresses the orthogonal challenge of stylistic and behavioral consistency, evaluating *how* an agent behaves rather than *what* it knows.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reformulation of persona evaluation as SFL-grounded inverse structured inference over constrained latent states.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Outstanding validation across 3 contrastive benchmarks, 9 diverse models, temperature sweeps, rubric shifts, and human diagnostic validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual exposition, concise and restrained formalizations, and seamless motivation-to-experiment narrative.
- Value: ⭐⭐⭐⭐⭐ Delivers an interpretable, auditable, and exceptionally robust evaluation protocol for personalized dialogue and role-playing systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] STEM: Efficient Relative Capability Evaluation of LLMs through Structured Transitive Evaluation Model](../../AAAI2026/llm_nlp/stem_efficient_relative_capability_evaluation_of_llms_through_structured_transit.md)
- [\[NeurIPS 2026\] ReLoop: Structured Modeling and Behavioral Verification for Reliable LLM-Based Optimization](../../NeurIPS2026/llm_nlp/reloop_structured_modeling_and_behavioral_verification_for_reliable_llm-based_op.md)
- [\[NeurIPS 2026\] Rethinking Psychometric Evaluation of LLMs: When and Why Self-Reports Predict Behavior](../../NeurIPS2026/llm_nlp/rethinking_psychometric_evaluation_of_llms_when_and_why_self-reports_predict_beh.md)
- [\[ACL 2025\] Do Language Models Understand Honorific Systems in Javanese?](../../ACL2025/llm_nlp/do_language_models_understand_honorific_systems_in_javanese.md)

</div>

<!-- RELATED:END -->
