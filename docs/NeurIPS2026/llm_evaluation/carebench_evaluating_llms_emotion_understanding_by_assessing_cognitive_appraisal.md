---
title: >-
  [Paper Note] CAREBench: Evaluating LLMs' Emotion Understanding by Assessing
  Cognitive Appraisal Reasoning
description: >-
  [NeurIPS 2026][LLM Evaluation][Cognitive Appraisal] CAREBench establishes a
  process-level benchmark with dual-perspective inferential chain annotations
  for assessing LLMs' emotion understanding through cognitive appraisal theory.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Cognitive Appraisal
  - Emotion Understanding
  - Theory of Mind
date: 2026-10-29
content_hash: 0a27c7627cf3b0ce
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/carebench_evaluating_llms_emotion_understanding_by_assessing_cognitive_appraisal/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/carebench_evaluating_llms_emotion_understanding_by_assessing_cognitive_appraisal/) for clean math rendering, diagrams, and cross-venue search.

# CAREBench: Evaluating LLMs' Emotion Understanding by Assessing Cognitive Appraisal Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.17176](https://arxiv.org/abs/2605.17176)  
**OpenReview**: [https://openreview.net/forum?id=WwTZWhjAvk](https://openreview.net/forum?id=WwTZWhjAvk)  
**Code**: [https://github.com/ZhaoyueSun/CAREBench](https://github.com/ZhaoyueSun/CAREBench)  
**Area**: LLM Evaluation  
**Keywords**: cognitive appraisal theory, emotion understanding evaluation, process-level causal inference, theory of mind, subjective heterogeneity  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/carebench_evaluating_llms_emotion_understanding_by_assessing_cognitive_appraisal/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/carebench_evaluating_llms_emotion_understanding_by_assessing_cognitive_appraisal/)  

## TL;DR
CAREBench establishes the first benchmark grounded in cognitive appraisal theory that captures complete inferential chains—spanning situations, open-ended appraisal reasoning, multi-dimensional rating vectors, and multi-label emotions—from both first- and third-person perspectives, revealing that LLMs' strong downstream emotion label prediction masks severe deficits in appraisal reasoning and subjective heterogeneity modeling.

## Background & Motivation
Emotion understanding represents a fundamental prerequisite for large language models deployed across affective computing, human-AI interaction, and mental health counseling. For decades, the dominant evaluation paradigm has reduced emotion recognition to discrete categorical label prediction (e.g., Ekman's six basic emotions) or continuous valence-arousal mapping. This oversimplified framing overlooks the nuanced, multi-faceted nature of human emotional experiences and completely sidesteps the cognitive mechanisms underlying how emotions are elicited. To overcome these limitations, recent studies have embraced cognitive appraisal theory, which posits that emotions arise not directly from external events, but from an individual's subjective cognitive evaluation of situations along key dimensions such as goal relevance, coping potential, and accountability. However, existing appraisal-grounded benchmarks exhibit three critical bottlenecks: they treat scalar Likert ratings as the sole proxy for cognitive appraisal while omitting the open-ended mental-state reasoning that leads to those ratings; they rely heavily on single-label assignments that fail to capture co-occurring, mixed emotions; and they are predominantly limited to third-person observer perspectives without paired first-person experiencer ground truth.

This paradigm gap leaves an extensive diagnostic blind spot: high downstream prediction accuracy may merely reflect superficial statistical shortcuts and lexical co-occurrences rather than genuine cognitive appraisal. Without explicit verbalizations of beliefs, desires, and intentions, it remains impossible to verify whether a model truly grasps the experiencer's mental state. Furthermore, the absence of aligned dual-perspective data precludes systematic analysis of observer biases and inter-individual subjective heterogeneity. While prior efforts like Crowd-Envent introduced dual perspectives, their scenarios are extremely brief (averaging ~20 words) and lack intermediate reasoning texts, providing insufficient depth to examine process-level affective cognition.

This paper tackles these challenges by shifting the evaluation paradigm from output-level matching to process-level causal tracing, explicitly constructing the full inferential chain: situation narrative $\rightarrow$ appraisal reasoning $\rightarrow$ appraisal ratings $\rightarrow$ emotional response. **Core idea: introduce CAREBench, a dual-perspective benchmark grounded in real-world human emotional narratives with complete inferential chains, and establish a process-level framework spanning step-by-step inference, reasoning injection gains, structured counterfactual appraisal interventions, and distributional subjectivity modeling to rigorously diagnose LLMs' affective cognitive capabilities.**

## Method

### Overall Architecture
CAREBench operationalizes process models of appraisal theory by decomposing emotion generation into four explicitly linked sequential nodes: the situational micro-narrative $s$, open-ended core appraisal reasoning text $r$, a 22-dimensional hierarchical appraisal rating vector $\mathbf{a} \in \mathbb{R}^{22}$, and multi-label emotion output $e = (e_i^\pm, e_l^\pm)$ covering both intensity and co-occurring categorical labels. The dataset was collected across two phases using a micro-narrative elicitation framework guided by GPT-4o to preserve authentic participant voice while minimizing cognitive burden. Phase 1 collected 1,000 real-life emotional stories and self-annotations from first-person experiencers along with demographic and Big Five personality profiles. Phase 2 collected back-to-back independent third-person annotations from 5 independent observers per story on a 500-narrative subset (yielding 2,500 complete third-person records). Building upon this data foundation, the evaluation framework addresses four progressively structured research questions (RQ1–RQ4).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Situational Micro-Narrative Collection<br/>1,000 Real-life Stories via GPT-4o Guidance"] --> B["Two-Phase Three-Layer Annotation<br/>1st-Person Experiencer + 5 Observers/Story"]
    B --> C["Step-by-Step Inferential Evaluation<br/>RQ1: s→r, s→a, s→e Zero-Shot Inference & Alignment"]
    B --> D["Intermediate Reasoning Injection Gains<br/>RQ2: s+r, s+a, s+r+a, s+r_pred Ablations"]
    B --> E["Counterfactual Appraisal Interventions<br/>RQ3: Cross-Perspective Polarity Flip r^(1)→r^(3) Sensitivity"]
    B --> F["Subjective Heterogeneity Modeling<br/>RQ4: Persona & Core Appraisal Sampling vs Human Distributions"]
```

### Key Designs

**1. Two-Phase Three-Layer Annotation: Explicitly Deconstructing the Emotion Inferential Chain**

Prior benchmarks conflate cognitive appraisal with scalar ratings, omitting the intermediate mentalizing process. CAREBench addresses this gap by collecting three sequential annotation layers anchored in the Component Process Model. The first layer captures open-ended appraisal reasoning texts $r$ across five core appraisal dimensions (relevance, certainty, congruence, control, and accountability), requiring annotators to explicitly articulate their inferences regarding goals, causal attributions, and coping potential before scoring. The second layer expands these 5 core dimensions into 22 granular sub-dimensions rated on a 5-point Likert scale $\mathbf{a} \in \mathbb{R}^{22}$ (covering bodily/social/identity motives, urgency, predictability, vicarious control, fairness, etc.). The third layer collects 7-point Likert ratings for positive and negative emotional intensity $e_i^\pm$, alongside multi-label selections from two 10-category predefined positive and negative emotion sets $e_l^\pm$. Following rigorous quality checks—including typing anomaly detection, attention check items, and bot screening—Phase 1 secured 1,000 verified first-person self-reports, and Phase 2 gathered 2,500 independent third-person observer records across 500 narratives, establishing an ecologically valid dual-perspective corpus.

**2. Step-by-Step Inferential Evaluation & Intermediate Process Injection: Diagnosing Cognitive Dissociation**

To reveal whether models rely on superficial lexical shortcuts rather than structured cognitive mediation, the framework combines isolated step-by-step evaluation (RQ1) with intermediate representation injection (RQ2). In RQ1, models operate in a zero-shot setting across three separate tasks: inferring core reasoning texts ($s \rightarrow r$, evaluated via BLEU, ROUGE-L, BERTScore, and human consistency evaluation), predicting appraisal vectors ($s \rightarrow \mathbf{a}$, evaluated via normalized RMSE), and recognizing emotional outcomes ($s \rightarrow e$, evaluated via intensity RMSE and multi-label Example/Micro/Macro-F1). In RQ2, the framework measures how downstream prediction shifts when providing intermediate cognitive context across four augmented conditions: baseline narrative $s$, narrative with gold first-person reasoning $s+r$, narrative with gold appraisal ratings $s+\mathbf{a}$, both combined $s+r+\mathbf{a}$, and narrative with self-generated reasoning $s+\hat{r}$. Tracking the performance delta $\Delta P(\mathbf{a})$ and $\Delta P(e)$ reveals whether models effectively utilize cognitive appraisal as an inferential scaffold.

**3. Counterfactual Appraisal Interventions: Probing Structural and Directional Causal Sensitivity**

High downstream performance on benchmarks can be achieved through spurious correlational heuristics. To verify whether LLMs genuinely internalize the causal structure connecting appraisals to emotions, RQ3 introduces a controlled intervention setup. For each appraisal dimension, the framework identifies controversial narrative samples where first-person ratings $a^{(1)}$ and third-person observer ratings $a^{(3)}$ fall on opposite sides of the scale midpoint. Holding the situational narrative $s$ constant, the input reasoning text is substituted from the experiencer's view to the observer's view ($r^{(1)} \rightarrow r^{(3)}$). Model responsiveness is tracked along two pathways: on the $r \rightarrow \mathbf{a}$ pathway, computing the Pearson correlation between the model-predicted rating shift $\Delta \hat{\mathbf{a}} = f(s, r^{(3)}) - f(s, r^{(1)})$ and the true human rating displacement $\Delta \mathbf{a} = \mathbf{a}^{(3)} - \mathbf{a}^{(1)}$; and on the $r \rightarrow e$ pathway, correlating intensity shifts $\Delta \hat{e}_i^\pm$ with $\Delta e_i^\pm$, and categorical occurrence probability shifts $\Delta \hat{p}_l$ with $\Delta p_l$. Aligning model shifts with psychological theory (such as goal congruence driving valence polarity shifts) verifies directional sensitivity to appraisal structures.

**4. Subjective Heterogeneity Modeling: Capturing Inter-Observer Distributional Disagreement**

Human emotional appraisal is inherently heterogeneous: different observers interpret the exact same circumstance through distinct personal lenses. RQ4 evaluates whether LLMs can approximate the empirical distribution $\mathcal{D}^{(3)}$ of human observer appraisal ratings. LLM prediction distributions $\hat{\mathcal{D}}_c$ are generated under three sampling conditions: repeated random sampling ($c_{\text{base}}$ at temperature $T=0.7$), persona-conditioned sampling using biographical profiles derived from demographic attributes and BFI-10 personality traits ($c_{\text{persona}}$), and core appraisal reasoning-conditioned sampling ($c_{\text{reason}}$). Distributional fit is measured using mean absolute error ($\mu\text{-MAE}$), variance absolute error ($\sigma\text{-MAE}$), and Wasserstein distance. Furthermore, the framework assesses whether models can identify which appraisal dimensions elicit greater disagreement by calculating the Spearman rank correlation $\rho$ between model variance $\text{Var}(\hat{\mathcal{D}}_c)$ and human variance $\text{Var}(\mathcal{D}^{(3)})$, alongside top-$k$ disagreement identification accuracy ($\text{Precision}@k$).

## Key Experimental Results

### Main Results
The benchmark systematically evaluates six language models spanning three categories: frontier proprietary models (Claude-Sonnet-4.6, GPT-5.2), open-source general-purpose models (Llama 3.1-8B-Instruct, Qwen 3.5-9B), and specialized domain-tuned models (PsyLLM-8B, EmoLLaMa-chat-13B). First-person annotations serve as ground truth, and aggregated third-person human observer performance serves as the human baseline.

| Model / Evaluator | Appraisal ROUGE-L | Appraisal RMSE ↓ | Pos. Emotion Intensity RMSE ↓ | Pos. Emotion Example-F1 ↑ | Pos. Emotion Macro-F1 ↑ | Neg. Emotion Intensity RMSE ↓ | Neg. Emotion Example-F1 ↑ | Neg. Emotion Macro-F1 ↑ |
|---|---|---|---|---|---|---|---|---|
| Third-Person Human | 0.163 | 0.389 | 0.259 | 0.615 | 0.470 | 0.324 | 0.564 | 0.449 |
| Claude-Sonnet-4.6 | 0.157 | 0.357 | 0.213 | 0.490 | 0.499 | 0.237 | **0.639** | **0.513** |
| GPT-5.2 | 0.156 | 0.365 | **0.210** | **0.556** | 0.475 | 0.251 | 0.630 | 0.500 |
| Qwen 3.5-9B | 0.144 | 0.430 | 0.222 | 0.513 | 0.466 | 0.251 | 0.617 | 0.511 |
| Llama 3.1-8B-Instruct | 0.139 | 0.395 | 0.246 | 0.450 | 0.403 | 0.251 | 0.601 | 0.458 |
| PsyLLM (Qwen-8B tuned) | 0.138 | **0.349** | 0.239 | 0.441 | 0.394 | 0.284 | 0.593 | 0.464 |
| EmoLLaMa-chat-13B | **0.175** | 0.443 | 0.254 | 0.224 | 0.322 | 0.274 | 0.532 | 0.345 |

### Intermediate Reasoning Injection & Subjectivity Modeling Ablation
To examine the functional role of intermediate cognitive representations in decision-making and the capacity to reproduce human subjective variance, the table below compiles performance shifts under augmented inputs (RQ2, represented by Claude and GPT-5.2) and distribution fitting results (RQ4, represented by Qwen 3.5-9B).

| Experimental Condition / Input Setting | Appraisal RMSE $\Delta$ | Neg. Intensity RMSE $\Delta$ | Neg. Example-F1 $\Delta$ | Mean MAE ↓ | Variance MAE ↓ | Wasserstein ↓ | Disagreement Spearman $\rho$ ↑ | Disagreement P@5 ↑ |
|---|---|---|---|---|---|---|---|---|
| Claude: + 1st-Person Reasoning ($s+r$) | -0.019 (p<.05) | -0.011 (p<.05) | -0.009 | — | — | — | — | — |
| Claude: + 1st-Person Ratings ($s+\mathbf{a}$) | -0.047 (p<.05) | -0.024 (p<.05) | +0.029 (p<.05) | — | — | — | — | — |
| Claude: + Model Predicted Reasoning ($s+\hat{r}$) | +0.017 (p<.05) | +0.048 (p<.05) | -0.055 (p<.05) | — | — | — | — | — |
| GPT-5.2: + 1st-Person Reasoning ($s+r$) | -0.022 (p<.05) | -0.015 (p<.05) | -0.003 | — | — | — | — | — |
| GPT-5.2: + Model Predicted Reasoning ($s+\hat{r}$) | +0.011 (p<.05) | +0.047 (p<.05) | -0.103 (p<.05) | — | — | — | — | — |
| Qwen: Repeated Sampling ($c_{\text{base}}$) | — | — | — | 0.936 | 0.816 | 0.992 | +0.204 | 0.275 |
| Qwen: Persona Injection ($c_{\text{persona}}$) | — | — | — | 0.874 | 0.772 | 0.935 | +0.223 | 0.278 |
| Qwen: Core Appraisal Injection ($c_{\text{reason}}$) | — | — | — | 0.758 | 0.875 | 0.852 | +0.271 | 0.298 |
| Qwen: Persona + Core Appraisal ($c_{\text{both}}$) | — | — | — | **0.729** | 0.806 | **0.813** | **+0.282** | 0.295 |

### Key Findings
- **Downstream Parity Masks Upstream Cognitive Deficits**: On coarse appraisal rating regression and negative emotion label recognition, frontier models match or exceed human third-person observers (e.g., Claude achieving a negative emotion Example-F1 of 0.639 vs. human 0.564). However, models falter in generating qualitative core appraisal reasoning and show severe degradation on positive emotion recognition (Example-F1 lagging human observers by 6 to 16 percentage points), failing systematically on categories requiring complex social inference such as hopeful, grateful, and inspiration.
- **Model-Generated Reasoning Injects Cascading Noise**: While injecting gold human reasoning $r$ significantly improves downstream appraisal and intensity predictions, injecting self-generated reasoning $\hat{r}$ sharply degrades performance across nearly all models (e.g., negative Example-F1 plunging by 0.103 on GPT-5.2). Qualitative inspection indicates that models introduce melodramatic, emotionally exaggerated language into self-generated inferences, amplifying noise rather than clarifying cognitive attributions.
- **Dissociation Across Chain Steps in Domain-Tuned Models**: Specialized models exhibit clear inferential dissociation. While PsyLLM (tuned on mental health counseling) excels at rating regression (RMSE 0.349), it fails to transfer this advantage to downstream emotion classification. Conversely, EmoLLaMa scores highest on text overlap metrics for reasoning, but in counterfactual intervention tests (RQ3) it demonstrates near-zero sensitivity to appraisal perturbations, exposing that fine-tuning fitted surface lexical patterns rather than causal appraisal logic.
- **Failure to Internalize Subjective Heterogeneity Mechanisms**: In subjective distribution modeling (RQ4), relying on temperature sampling or prompt-based persona injection yields disagreement rank correlations barely above chance (Spearman $\rho < 0.28$, P@1 at 0.03–0.08). Models fail to discern which appraisal dimensions are prone to human divergence, demonstrating that current LLMs have not internalized the social-cognitive mechanisms underlying human perceptual variation.

## Highlights & Insights
- **From Terminal Classification to Full-Process Affective Mind Modeling**: CAREBench shifts affective computing away from treating emotions as isolated classification labels, formalizing a complete causal chain from situation construal to mental-state reasoning, appraisal scoring, and mixed emotional responses.
- **Counterfactual Intervention Unmasks Heuristic Shortcuts**: By substituting cross-perspective reasoning texts for controversial narratives (RQ3), the framework decouples associative heuristic guessing from genuine appraisal sensitivity, establishing an empirical paradigm for causal affective diagnosis.
- **Micro-Narrative Scaffolding for Ecological Data Engineering**: Employing structured AI-assisted micro-narrative interviews successfully elicited high-quality, authentic personal emotional narratives while preserving genuine individual voices and mitigating human reporting fatigue.

## Limitations & Future Work
- **Cultural and Linguistic Homogeneity**: Participants were recruited exclusively from native English speakers residing in the UK and US, embedding the dataset within Western cultural and linguistic norms; cross-cultural generalization remains to be verified.
- **Sample Distribution Skew and Observer Scale Constraints**: Natural recall led to negative narratives outnumbering positive ones by 1.6-to-1. Furthermore, high annotation costs limited third-person multi-annotator coverage to 500 narratives, constraining the statistical resolution for modeling extreme distributional tails.
- **Future Directions**: Future research should leverage mechanistic interpretability techniques to probe how appraisal representations are linearly or geometrically encoded within model residual streams, and apply complete inferential chains to cognitive reappraisal systems for personalized mental health interventions.

## Related Work & Insights
- **vs. Crowd-Envent (Troiano et al., 2023)**: Crowd-Envent provided dual-perspective appraisal ratings on short snippets (~20 words), but omitted open-ended reasoning texts entirely. CAREBench provides rich narratives (~168 tokens) and captures explicit natural language reasoning chains.
- **vs. CAPE (Liu et al., 2025) & CoRE (Bhattacharyya et al., 2026)**: These benchmarks rely heavily on synthetic LLM-generated scenarios, sacrificing psychological ecological validity. CAREBench is grounded entirely in authentic human emotional experiences.
- **vs. PEACE-Reviews (Yeo & Jaidka, 2023)**: PEACE-Reviews analyzed post-purchase reviews from third-person perspectives only, lacking first-person ground truth. CAREBench establishes paired first- and third-person annotations across the entire cognitive pipeline.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering process-level emotion evaluation benchmark incorporating explicit open-ended appraisal reasoning and dual perspectives.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous four-stage evaluation covering six representative LLMs, process ablations, counterfactual interventions, and distributional modeling.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, robust theoretical grounding in psychological science, and highly disciplined empirical reporting.
- Value: ⭐⭐⭐⭐⭐ Delivers vital empirical insights and diagnostic methodologies for building cognitively faithful affective AI and mental health support systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] CuLEmo: Cultural Lenses on Emotion - Benchmarking LLMs for Cross-Cultural Emotion Understanding](../../ACL2025/llm_evaluation/culemo_cultural_lenses_on_emotion_-_benchmarking_llms_for_cross-cultural_emotion.md)
- [\[NeurIPS 2026\] OmniToM: Benchmarking Theory of Mind in LLMs via Explicit Belief Modeling](omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling.md)
- [\[NeurIPS 2026\] BBOWP-Bench: Evaluating LLMs on Black-Box Optimization Word Problems](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bbowp-bench_evaluating_llms_on_black-box_optimization_word_problems/)
- [\[NeurIPS 2026\] Toward Skill-Native LLMs: Skill Entropy for Benchmarking and Training Long-Horizon Reasoning](https://en.papernotes.org/NeurIPS2026/llm_evaluation/toward_skill-native_llms_skill_entropy_for_benchmarking_and_training_long-horizo/)
- [\[NeurIPS 2026\] EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies](ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie.md)

</div>

<!-- RELATED:END -->
