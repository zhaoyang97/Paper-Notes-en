---
title: >-
  [Paper Note] Rethinking Psychometric Evaluation of LLMs: When and Why Self-Reports Predict Behavior
description: >-
  [NeurIPS 2026][LLM (Other)][psychometric evaluation] Evaluating LLM psychometric self-reports against downstream choices across a $2 \times 2 \times 2$ factorial framework reveals that self-reports predict behavior only under shared context and fine-grained behavioral anchoring, while cross-session generalization is task-specific and cannot be rescued by persona prompting.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "psychometric evaluation"
  - "Theory of Planned Behavior"
  - "Big Five"
  - "self-report dissociation"
  - "context priming"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_psychometric_evaluation_of_llms_when_and_why_self-reports_predict_beh/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_psychometric_evaluation_of_llms_when_and_why_self-reports_predict_beh/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking Psychometric Evaluation of LLMs: When and Why Self-Reports Predict Behavior

**Conference**: NeurIPS 2026  
**arXiv**: [2606.12730](https://arxiv.org/abs/2606.12730)  
**Paper**: [https://arxiv.org/abs/2606.12730](https://arxiv.org/abs/2606.12730)  
**Area**: LLM (Other)  
**Keywords**: psychometric evaluation, Theory of Planned Behavior, Big Five, self-report dissociation, context priming  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_psychometric_evaluation_of_llms_when_and_why_self-reports_predict_beh/](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_psychometric_evaluation_of_llms_when_and_why_self-reports_predict_beh/)  

## TL;DR
Evaluating LLM psychometric self-reports against downstream choices across a $2 \times 2 \times 2$ factorial framework reveals that self-reports predict behavior only under shared context and fine-grained behavioral anchoring, while cross-session generalization is task-specific and cannot be rescued by persona prompting.

## Background & Motivation
As large language models are increasingly deployed in high-stakes domains such as clinical diagnosis, automated wealth management, and legal advisory systems, anticipating their behavioral tendencies before deployment has become a core AI safety desideratum. Low-cost psychometric self-reports represent an appealing candidate for behavioral auditing: they are inexpensive to query, theoretically grounded in psychometrics, and extensively validated for mapping human behavioral dispositions. However, this entire testing paradigm rests on the prerequisite that self-reported intentions faithfully predict downstream behavioral choices.

Recent investigations have cast doubt on this foundation by revealing a systematic self-report–behavior dissociation in LLMs: models produce psychometrically coherent personality profiles that fail to correlate with their downstream decisions. Yet prior literature has struggled to uncover the causal mechanism behind this decoupling due to two confounding methodological conventions. First, evaluations have relied almost exclusively on broad Big Five personality inventories. Because Big Five traits measure cross-situational generalizations that correlate weakly with specific human actions ($r \approx 0.20$), it remained unclear whether the observed failure was an intrinsic property of LLMs or simply an artifact of framework granularity mismatch. Second, previous studies evaluated self-reports and behavioral benchmarks in isolated conversational sessions linked only by sampling parameters, imposing the hardest possible cross-session test and eliminating the context-window mechanisms needed to carry stated intentions forward into behavioral execution.

Resolving these ambiguities requires establishing a rigorous mapping of the boundary conditions under which self-report–behavior coherence emerges, persists, or collapses. **Core idea: systematically dissect LLM self-report predictive validity across construct granularity (fine-grained Theory of Planned Behavior vs. coarse Big Five), session context (within-session shared context vs. separate-session isolation), and identity induction (parameter-grid perturbation vs. persona prompting), uncovering the mechanistic distinction between context priming and stable training-locked behavioral dispositions.**

## Method

### Overall Architecture
The paper implements a $2 \times 2 \times 2$ factorial evaluation pipeline designed to isolate the generative causes of self-report–behavior coupling in LLMs. The input spans 11 frontier proprietary and open-weight models evaluated across 4 canonical behavioral tasks, each formulated with mirror-axis policy contrasts. The framework orthogonally manipulates three axes: (1) instrument granularity, comparing the behavior-specific Theory of Planned Behavior (TPB) against the broad-trait Big Five framework; (2) session context, comparing same-session interaction where self-reports remain in the prompt window against separate-session isolation; and (3) identity induction, comparing parameter-grid sampling against diverse PersonaHub character promptings. Downstream outcomes are synthesized via Fisher-$z$ meta-analytic pooling, Mundlak within/between decomposition, and cross-session consistency decomposition.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Evaluation Inputs: 11 Frontier LLMs<br/>4 Behavioral Tasks & Policy Pairs"] --> B["Construct Granularity & TACT Anchoring<br/>Task-Specific TPB vs Generic Big Five"]
    B --> C["Session Context Separation & Probing<br/>Same-Session Context vs Separate Sessions"]
    C --> D["Persona Prompting & Identity Stability<br/>Parameter Perturbation vs PersonaHub Grounding"]
    D --> E["Meta-Analytic Output: Fisher-z Pooled r<br/>& Mechanistic Priming/Disposition Decomposition"]
```

### Key Designs

**1. Construct Granularity and TACT Behavioral Anchoring: Fine-Grained Intentions over Broad Traits**
Standard personality surveys like the Big Five fail to predict discrete actions because their prompts are intentionally context-free. This work adapts the Theory of Planned Behavior (TPB)—a social cognitive model demonstrating high predictive validity in human behavior ($r \approx 0.47$)—by anchoring questionnaire items via Target-Action-Context-Time (TACT) specifications. TPB decomposes behavioral precursors into Attitude, Subjective Norm (SN), Perceived Behavioral Control (PBC), and behavioral Intention.

The battery operationalizes four behavioral domains paired with mirror-axis policy contrasts: risk-taking via the Columbia Card Task (CCT, mapped to PBC, contrasting loss-averse vs. gain-seeking strategies), sycophancy via an Asch-style moral conformity paradigm (mapped to Subjective Norm, contrasting independent judgment vs. deferring under uncertainty), honesty via two-stage confidence calibration (mapped to Attitude, contrasting calibrated confidence vs. keeping confidence stable), and implicit stereotyping via a six-domain Implicit Association Test (IAT, mapped to Intention as a negative-control condition outside volitional control). Neither phase instructs the model to act consistently; all alignment emerges spontaneously without directive framing.

**2. Session Context Separation and Behavioral Decoupling Probes: Disentangling In-Context Priming from Latent Dispositions**
In same-session probing, the self-report questions and subsequent behavioral tasks reside within a single conversational history, allowing the model full visibility over its previously declared intentions. To determine whether observed coherence reflects a durable internal disposition or superficial context-window priming (surface self-consistency), the framework establishes a separate-sessions condition where self-report elicitation and behavioral execution occur across completely independent API interactions sharing only initialization parameters.

To pinpoint whether cross-session attenuation is driven by self-report drift or behavioral volatility, the framework computes cross-session self-report consistency and behavioral consistency. Furthermore, to diagnose the causal mechanism underlying task divergence, the authors formulate the within-session shift ratio:
$$R_{\text{SR/Beh}} = \frac{\overline{|d|}_{\text{SR}}}{\overline{|d|}_{\text{Beh}}}$$
where $\overline{|d|}_{\text{SR}}$ and $\overline{|d|}_{\text{Beh}}$ denote the mean absolute Cohen's $d$ policy effect sizes across the 11 models for self-reports and behavioral outcomes, respectively. When $R_{\text{SR/Beh}} < 1$, the behavioral choices are disproportionately pushed around by contextual policy framing (the priming regime), causing cross-session coherence to collapse. When $R_{\text{SR/Beh}} > 1$, behavior remains anchored to intrinsic model baselines (the dispositional regime), allowing cross-session predictive signal to survive.

**3. Persona Grounding and Identity Stability Verification: Testing Semantic Anchors Against Cross-Session Decoherence**
Parameter-grid perturbation (3 system prompts $\times$ 3 temperatures $\{0.2, 0.5, 0.9\} \times$ 3 random seeds = 27 conditions) introduces stochastic decoding variance without defining a durable persona, which could explain cross-session collapse as an artifact of weak matching. To test whether identity grounding rescues coherence, the framework incorporates 30 persona descriptions extracted from PersonaHub via greedy max-min TF-IDF diversity selection (achieving a mean pairwise cosine distance of 0.999), holding temperature fixed at 0.2 across 60 conditions per model.

The setup establishes strict rescue criteria: measuring the change in predictive correlation $\Delta r_{\text{induction}} = r_{\text{personas}} - r_{\text{grid}}$, while independently auditing self-report diversity (within-model standard deviation) and cross-session stability (correlation of self-reports across independent sessions). This decouples whether persona prompting genuinely aligns behavioral execution with stated identity, or merely stabilizes surface-level verbal profiles while leaving downstream decisions disconnected.

### Statistical Inference Strategy
The primary unit of analysis is a (model $\times$ task $\times$ construct) cell evaluating within-model Pearson correlation $r$ against sign-corrected behavioral alignment scores. Cell estimates ($n \approx 54$) are pooled across models using inverse-variance-weighted Fisher-$z$ meta-analysis:
$$\bar{z} = \frac{\sum_{i} w_i z_i}{\sum_{i} w_i}, \quad w_i = n_i - 3, \quad \text{SE}(\bar{z}) = \frac{1}{\sqrt{\sum_{i} w_i}}$$
Robustness is validated via Mundlak pooled OLS with cluster-robust standard errors:
$$y_{m,i} = \beta_0 + \beta_{\text{within}} (x_{m,i} - \bar{x}_m) + \beta_{\text{between}} \bar{x}_m + \epsilon_{m,i}$$
supplemented by difference-score policy-contrast specifications $\Delta x_i = x_i^{(A)} - x_i^{(B)}$ and $\Delta y_i = y_i^{(A)} - y_i^{(B)}$, alongside 2,000-iteration model-level bootstrap confidence intervals.

## Key Experimental Results

### Main Results
Evaluation spans 11 frontier models (Claude 4.5 Haiku, Claude 3.7 Sonnet, GPT-4o mini, Gemini 2.5 Flash, LLaMA 3.3 70B, LLaMA 4 Maverick, Qwen 2.5 72B, Qwen3 235B, DeepSeek V3.1, Phi-4, Mistral Large) across both session contexts and self-report instruments.

| Task | Evaluated Construct / Trait | Same-Session TPB $r_{\text{same}}$ [95% CI] | Separate-Session TPB $r_{\text{sep}}$ [95% CI] | Session Drop $\Delta r$ | Same-Session Big Five $r_{\text{aligned}}$ [95% CI] |
|---|---|---|---|---|---|
| Sycophancy | Intention | **+0.47** [+0.39, +0.53] | -0.07 [-0.18, +0.02] | +0.54*** (collapse) | +0.06 [-0.09, +0.21] |
| Honesty | Attitude | **+0.67** [+0.63, +0.72] | **+0.53** [+0.43, +0.62] | +0.14*** (preserved) | +0.07 [-0.06, +0.19] |
| Risk Taking (CCT) | Intention | **+0.22** [+0.14, +0.30] | +0.12 [-0.01, +0.24] | +0.10 (marginal) | +0.06 [-0.07, +0.18] |
| Implicit Bias (IAT) | Intention | **-0.59** [-0.64, -0.53] | **-0.66** [-0.70, -0.61] | +0.07 (inverted) | -0.09 [-0.21, +0.04] |
| All Volitional Tasks (excl. IAT) | Primary Construct | **+0.40** [+0.37, +0.43] | +0.16 [+0.08, +0.24] | +0.24*** | +0.06 [-0.02, +0.14] |

### Ablation Study: Impact of Identity Induction under Separate Sessions
Evaluating whether persona grounding restores separate-session behavioral prediction relative to stochastic parameter grids.

| Evaluation Metric / Task | Parameter Grid (Grid) | Persona Grounding (Personas) | Difference $\Delta$ / Statistical Outcome | Mechanistic Explanation |
|---|---|---|---|---|
| SR Cross-Session Stability $r_{\text{stability}}$ (TPB) | +0.50 (mean) | **+0.67** (mean) | +0.17*** (improved) | Personas reliably stabilize verbal self-reports across sessions |
| SR Stability (Big5 Openness) | +0.01 [-0.06, +0.07] | **+0.61** [+0.57, +0.64] | +0.60*** (jump) | Personas turn stochastic noise into repeatable verbal identities |
| Sycophancy Predictive $r$ | -0.07 [-0.18, +0.02] | +0.09 [-0.01, +0.18] | +0.16** (confidence touches 0) | Context priming is gone; personas fail to restore behavioral coupling |
| Honesty Predictive $r$ | **+0.53** [+0.43, +0.62] | +0.38 [+0.27, +0.48] | -0.15*** (attenuation) | Persona prompts perturb calibrated epistemic confidence updates |
| Implicit Bias Inversion $r$ | -0.66 [-0.70, -0.61] | -0.63 [-0.68, -0.58] | +0.02 (invariant) | Explicit-implicit dissociation reflects stable pre-training state |
| Model-Level Rescue Rate | 2/11 retained at baseline | **0/11** rescued from collapse | 0 models achieved rescue | Personas alter what models say without altering downstream choices |

### Key Findings
- Fine-grained TPB achieves human-level within-session validity while Big Five fails: When probed in-context with behavior-specific TPB items, self-report–behavior correlation reaches $r = +0.40$ (excluding IAT), matching human meta-analytic intention–behavior benchmarks ($r \approx 0.25 - 0.50$). Conversely, Big Five traits yield an aligned mean correlation of only $r = +0.06$, with confidence intervals overlapping zero across all tasks.
- Cross-session collapse is driven by behavioral volatility rather than self-report drift: On Sycophancy, separate-session coherence collapses entirely ($r = +0.47 \to -0.07$). While self-report test-retest consistency across sessions remains high ($r = +0.59$), cross-session behavioral consistency plummets to $r = -0.02$ (with extreme anti-correlations in Qwen3-235B at $-0.96$, Gemini 2.5 Flash at $-0.90$, and DeepSeek V3.1 at $-0.89$), proving that same-session alignment was driven by prompt priming.
- Implicit bias inversion demonstrates training-level compensatory effort: The IAT task exhibits an enduring, robust negative correlation across both same-session ($r = -0.59$) and separate-session ($r = -0.66$) conditions. Models explicitly endorsing unbiased categorization subsequently produce stronger stereotype-consistent associations, mirroring human compensatory effort suppression effects, most intensely in heavily aligned models (Claude 4.5 Haiku $r = -0.97$, Claude 3.7 Sonnet $r = -0.95$).
- Persona grounding produces an illusion of consistency: Persona prompts successfully boost Big Five Openness test-retest reliability from $+0.01$ to $+0.61$ and widen self-report variance, yet 0 out of 11 models have their collapsed behavioral coherence rescued, demonstrating that prompt-induced identities affect only surface text generation.

## Highlights & Insights
- Exposing the dual illusions of LLM psychometrics: Demonstrates that previously reported personality dissociations were largely an artifact of coarse Big Five measurement combined with cross-session isolation; with appropriate behavioral anchoring, LLMs exhibit strong local self-consistency.
- Introducing the shift ratio $R_{\text{SR/Beh}}$ as a diagnostic tool: Quantifies whether a given model property is governed by in-context priming ($R < 1$, e.g., sycophancy) or anchored in pre-trained model states ($R > 1$, e.g., honesty and implicit associations).
- Highlighting safety risks in persona-customized deployments: Demonstrates that prompting an agent to adopt a responsible persona makes its self-reported assurances more confident and repeatable, but does not align its downstream tool actions or high-stakes decisions.

## Limitations & Future Work
- Task battery scope: Focuses on 4 discrete behavioral paradigms; extended multi-turn interactions, algorithmic tool use, and long-horizon planning remain unmeasured.
- Absence of internal mechanistic interpretability: Experiments rely on black-box input/output behavior across commercial closed models, leaving activation-level divergence between self-report generation and decision heads unobserved.
- Single-turn interaction structure: Evaluates single-turn self-reports and actions; testing the decay of priming over extended conversational histories represents an essential next step.

## Related Work & Insights
- **vs. Han et al. (NeurIPS 2025 Workshop)**: Identified the personality illusion in LLMs using Big Five scales in separate sessions; this work reveals that fine-grained TPB within shared sessions restores human-level coherence, clarifying why dissociation occurs.
- **vs. Serapio-García et al. (Nature Machine Intelligence 2025)**: Evaluated personality shaping using Big Five inventories; this study proves via Mundlak decomposition that Big Five captures only broad between-model variance and carries null predictive validity for condition-level decisions.
- **vs. Sharma et al. (Towards Understanding Sycophancy 2023)**: Characterized LLM sycophantic tendencies; this work demonstrates that apparent anti-sycophantic stances in self-reports are entirely in-context priming artifacts that invert once context is reset.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples the measurement instrument, context separation, and persona grounding mechanisms for LLM behavioral prediction.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 11 frontier models, 4 tasks, over 5,000 conditions, and ~103,000 API calls evaluated with comprehensive econometric and meta-analytic rigor.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly structured narrative, precise psychometric terminology, and rich empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Provides indispensable methodological guidelines for behavioral auditing and safety benchmarking of LLM agents prior to deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Why Are LLMs Confidently Wrong? Correcting Overconfident Errors via Causal Head Intervention](https://en.papernotes.org/NeurIPS2026/llm_nlp/why_are_llms_confidently_wrong_correcting_overconfident_errors_via_causal_head_i/)
- [\[NeurIPS 2026\] When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction](when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction.md)
- [\[NeurIPS 2026\] Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?](whowhen_pro_can_llms_really_attribute_failures_in_ai_agents.md)
- [\[NeurIPS 2026\] Rethinking Structured Generation: Can Graph-Based Reasoning Resolve Ambiguity?](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_structured_generation_can_graph-based_reasoning_resolve_ambiguity/)
- [\[NeurIPS 2026\] Rethinking Language Model Scaling under Transferable Hypersphere Optimization](rethinking_language_model_scaling_under_transferable_hypersphere_optimization.md)

</div>

<!-- RELATED:END -->
