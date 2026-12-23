---
title: >-
  [Paper Note] Within-Model vs Between-Prompt Variability in Large Language Models for Creative Tasks
description: >-
  [NeurIPS 2026][LLM (Other)][Large Language Models] Evaluating 12 LLMs across 10 creativity prompts with 100 repeated samples each ($N=12{,}000$) reveals that output quality (originality) is co-governed by model choice and prompts, whereas output quantity (fluency) is overwhelmingly dictated by intrinsic model behavior and intra-model sampling noise, empirically disproving single-sample ($N=1$) benchmark reliability.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "Large Language Models"
  - "Prompt Engineering"
  - "Sampling Stochasticity"
  - "Divergent Thinking"
  - "Variance Decomposition"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/within-model_vs_between-prompt_variability_in_large_language_models_for_creative/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/within-model_vs_between-prompt_variability_in_large_language_models_for_creative/) for clean math rendering, diagrams, and cross-venue search.

# Within-Model vs Between-Prompt Variability in Large Language Models for Creative Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2601.21339](https://arxiv.org/abs/2601.21339)  
**OpenReview**: [https://openreview.net/forum?id=d535njwZHX](https://openreview.net/forum?id=d535njwZHX)  
**Area**: LLM Evaluation  
**Keywords**: Large Language Models, Prompt Engineering, Sampling Stochasticity, Divergent Thinking, Variance Decomposition  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/within-model_vs_between-prompt_variability_in_large_language_models_for_creative/](https://en.papernotes.org/NeurIPS2026/llm_nlp/within-model_vs_between-prompt_variability_in_large_language_models_for_creative/)  

## TL;DR
Evaluating 12 LLMs across 10 creativity prompts with 100 repeated samples each ($N=12{,}000$) reveals that output quality (originality) is co-governed by model choice and prompts, whereas output quantity (fluency) is overwhelmingly dictated by intrinsic model behavior and intra-model sampling noise, empirically disproving single-sample ($N=1$) benchmark reliability.

## Background & Motivation
Prompt engineering has long operated on the implicit premise that natural language instructions act as deterministic levers controlling large language model (LLM) behavior. Under this prompt-as-design paradigm, existing evaluation suites and prompt robustness benchmarks typically draw a single generation ($N=1$) under greedy decoding or temperature set to zero, interpreting the observed outcome as the model's definitive response under that prompt. However, autoregressive language models are fundamentally probabilistic engines parameterized as conditional distributions $p_\theta(y \mid x)$; even with nominal zero-temperature decoding, modern GPU parallel architectures and serving batching introduce non-negligible stochastic variability.

Treating single samples as representative of model capability commits what experimental psychology terms the "fixed-effect fallacy"—collapsing a random sampling factor and improperly absorbing its variance into systematic prompt or model effects. Consequently, empirical research has remained unable to distinguish whether observed performance gains reflect genuine prompt efficacy, architectural superiority, or mere unmeasured stochasticity through random sampling. In open-ended, divergent thinking tasks with high-entropy and multi-modal solution spaces, this variance conflation is especially acute.

To resolve this methodological blind spot, this paper reframes stochastic sampling not as unwanted noise to suppress, but as a critical random factor to explicitly quantify. **The core idea is to conduct large-scale repeated sampling across 12 diverse LLMs and 10 prompt strategies on the Alternate Uses Task (totaling 12,000 generations and 566,916 ideas), leveraging linear mixed-effects models to orthogonally decompose output variance across prompt strategy, model selection, and within-LLM sampling stochasticity.**

## Method

### Overall Architecture
The evaluation framework establishes an end-to-end, multi-dimensional variance partitioning pipeline for open-ended divergent thinking. Centered on the standardized Alternate Uses Task (AUT) using the common object "plastic bottle", the study constructs an orthogonal matrix of 10 prompting strategies spanning baseline instructions, strategic cognitive interventions, and surface-level perturbations. Across 12 frontier proprietary and open-weights LLMs queried under provider-default configurations, 100 independent generations per condition are collected ($N=12{,}000$). Outputs are scored via an automated semantic creativity evaluation engine, decomposed via linear mixed-effects models (LMM), and structurally audited for text formatting and verbosity bias.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Stimulus Input<br/>AUT Task: Alternative Uses for a Plastic Bottle"] --> B["Three Prompt Cohorts<br/>P1 Baseline + P2-P6 Strategic + P7-P10 Surface Tweaks"]
    B --> C["Large-Scale Repeated Sampling<br/>12 LLMs × 10 Prompts × 100 Samples (N=12,000)"]
    C --> D["Linear Mixed-Effects Variance Decomposition<br/>ICC Partition: Model / Prompt / Interaction / Within-LLM"]
    D --> E["Dual Mechanisms & Profiling<br/>Discriminative Elicitation / Structural Collapse / Verbosity Adjustment"]
    E --> F["Benchmark Implications & Sample Complexity"]
```

### Key Designs

**1. Three-Tier Prompt Matrix: Isolating Strategic Interventions from Surface Perturbations**
To disentangle substantive prompt guidance from superficial wording sensitivity, the authors construct a 10-prompt suite (P1–P10), with every prompt terminating in identical JSON array formatting instructions to ensure parser consistency. The suite spans three distinct tiers: a direct instruction baseline (P1); five cognitively motivated strategic prompts (P2 one-shot example, P3 cross-domain heuristic, P4 anticipatory avoidance of generic ideas, P5 zero-shot chain-of-thought, P6 creative persona assigning an elite creative identity); and four minor surface perturbations preserving task semantics (P7 phrasing variation, P8 formatting constraint banning titles and colons, P9 information reordering, P10 typographical and syntactic noise). This controlled taxonomy permits direct comparison between cognitive framing and syntactic manipulation.

**2. Linear Mixed-Effects Modeling: Orthogonally Isolating Intra-Model Sampling Stochasticity**
To overcome the fallacy of treating single generations as deterministic point estimates, creativity scores are formally modeled using a linear mixed-effects specification:
$$Y_{mpr} = \mu + \alpha_m + \beta_p + (\alpha\beta)_{mp} + \epsilon_{mpr}$$
where $\mu$ is the grand mean, $\alpha_m \sim \mathcal{N}(0, \sigma^2_{\text{model}})$ is the random intercept for LLMs, $\beta_p \sim \mathcal{N}(0, \sigma^2_{\text{prompt}})$ is the random intercept for prompts, $(\alpha\beta)_{mp}$ denotes the model-by-prompt interaction, and the residual $\epsilon_{mpr} \sim \mathcal{N}(0, \sigma^2_{\text{within}})$ captures within-LLM sampling stochasticity across repeated runs $r$. Parameters are estimated via Restricted Maximum Likelihood (REML). The proportion of total variance explained by each factor is calculated as the Intra-class Correlation Coefficient (ICC), accompanied by 95% confidence intervals derived from 1,000 stratified bootstrap iterations. Specific model-prompt affinities are isolated via interaction residuals $I_{mp} = \bar{Y}_{mp} - (\bar{Y}_{m\cdot} + \bar{Y}_{\cdot p} - \bar{Y}_{\cdot\cdot})$.

**3. Dual Behavioral Diagnostics: Discriminative Elicitation, Structural Collapse, and Verbosity Calibration**
To elucidate the qualitative mechanisms underlying the variance components, three diagnostic probes were applied to the generated corpora:
- **Discriminative Capability Elicitation**: The creative persona prompt (P6) acts as a capability stress test. By measuring standardized effect sizes (Cohen's $d$) relative to baseline performance, it determines whether high-tier models possess the capacity to interpret identity cues as behavioral mode shifts rather than superficial instructions.
- **Structural Collapse**: For the formatting constraint (P8), measuring compliance (99.99% colon-free) against uniqueness revealed that constraining syntax inadvertently shrank the semantic search space, generating over 100 verbatim duplicates and reducing unique ideas by 5.9 percentage points.
- **Verbosity Bias Calibration**: Addressing the tendency of automated scoring models to reward longer responses ($r = 0.35$ between character count and originality), raw scores were regressed against character lengths to derive length-adjusted originality metrics, verifying that frontier model performance reflects genuine semantic novelty rather than mere text elaboration.

## Key Experimental Results

### Main Results
Variance decomposition of originality (semantic novelty scored 1–5) and fluency (valid idea count per generation) reveals a stark divergence in variance allocation.

| Output Dimension | Model Choice (Model) | Prompt Strategy (Prompt) | Within-LLM Sampling Noise (Within-LLM) | Model×Prompt Interaction |
|---|---|---|---|---|
| **Originality** | 40.94% (CI: 40.25–41.60%) | 36.43% (CI: 35.82–37.14%) | 10.56% (CI: 9.96–10.94%) | 12.07% (CI: 11.69–12.65%) |
| **Fluency** | 51.25% (CI: 47.05–54.73%) | 4.22% (CI: 3.96–4.52%) | 33.70% (CI: 29.29–38.53%) | 10.83% |

Model-level behaviors across the evaluation suite demonstrate clear behavioral clustering:

| Model Name | Mean Originality | Rank Variance | Mean Fluency | Architectural Behavioral Profile |
|---|---|---|---|---|
| **Gemini 3 Pro** | **4.06** (±0.17) | **0.18** | 13.70 (±3.57) | Reasoning-Oriented: high quality, highly stable, low volume |
| **GPT 5.1** | 3.81 (±0.26) | 1.85 | 152.99 (±122.48) | High-Fluency: massive volume, broad distribution coverage |
| **Grok 4.1** | 3.72 (±0.33) | 8.32 | 22.84 (±7.16) | High-Ceiling Specialist: volatile, exceptional under P6 |
| **Claude Sonnet 4.5** | 3.70 (±0.27) | 1.42 | 43.70 (±20.73) | Balanced Frontier: strong across prompts, high persona lift |
| **Qwen 3 235B Thinking** | 3.64 (±0.21) | 0.95 | 30.05 (±54.77) | Reasoning Pruned: +3.4% originality, -38% fluency vs base |
| **Qwen 3 235B (Base)** | 3.52 (±0.18) | 2.10 | 48.30 (±62.75) | General Base: voluminous output, moderate mean originality |
| **Llama 3.3 70B** | 3.45 (±0.13) | 0.88 | 20.66 (±4.30) | Mid-Scale Open: low variance, limited prompt steerability |
| **Gemma 3 27B** | 3.42 (±0.20) | 3.45 | 31.43 (±8.66) | Persona-Responsive: dramatic activation under P6 ($d=2.11$) |

### Ablation Study
Evaluation of the 10 prompt strategies across models highlights differences in steerability and variance expansion:

| Prompt Strategy (Prompt) | Mean Originality | Between-Model Variance | Description & Key Phenomenon |
|---|---|---|---|
| **P1 Direct Baseline** | 3.49 (±0.20) | 0.037 | Minimal discriminative power between frontier models |
| **P2 One-Shot Example** | 3.48 (±0.20) | 0.038 | Anchoring effect; failed to elevate quality beyond baseline |
| **P3 Heuristic / Domain** | 3.88 (±0.22) | 0.065 | Cross-domain cues reliably stimulated unconventional uses |
| **P4 Anticipatory** | 3.81 (±0.22) | 0.052 | Preempting common ideas effectively pruned generic answers |
| **P5 Zero-Shot CoT** | 3.46 (±0.20) | 0.036 | Step-by-step thinking did not enhance divergent creativity |
| **P6 Creative Persona** | **3.89** (±0.34) | **0.112** | 3× variance expansion; selectively triggered top models |
| **P7 Phrasing Variation** | 3.63 (±0.21) | 0.041 | Minor wording shifts yielded modest quality variation |
| **P8 Formatting Constraint** | 3.51 (±0.16) | 0.028 | Syntactic constraints caused semantic mode collapse (-5.9% unique) |
| **P9 Information Order** | 3.59 (±0.17) | 0.032 | Reordering instructions had negligible effect |
| **P10 Random Errors** | 3.48 (±0.20) | 0.039 | Models exhibited high robustness against typo and noise injection |

### Key Findings
- **Decoupled Governance of Quality vs. Quantity**: Prompts act as powerful levers for output quality, explaining 36.43% of originality variance (comparable to model choice at 40.94%). In stark contrast, prompts exert almost no influence on idea volume (fluency, 4.22%), where model choice (51.25%) and within-LLM sampling noise (33.70%) overwhelmingly dominate.
- **Persona as a Discriminative Stress Test**: The creative persona prompt (P6) expanded between-model variance from 0.037 to 0.112. High-capacity architectures (Grok 4.1, Claude Sonnet 4.5, Gemma 3 27B) responded with massive effect sizes ($d > 2.0$), while smaller architectures (Llama 3.3 70B) saw minimal gains ($d = 0.48$), demonstrating that persona prompting assesses contextual role-play capacity rather than universal creativity enhancement.
- **Generalist Stability vs. Specialist Volatility**: Gemini 3 Pro maintained remarkable stability across prompts (rank variance 0.18, consistently 1st or 2nd). Conversely, Grok 4.1 exhibited high volatility (rank variance 8.32), yet produced 66 outlier responses in the top 1% (5.5× chance expectation), demonstrating that average scores can hide peak creative potential.
- **The Peril of Single-Sample ($N=1$) Evaluations**: With within-LLM stochasticity accounting for 10.56% of originality and 33.70% of fluency variance, single-sample benchmark evaluations carry a severe risk of conflating sampling noise with true model or prompt capabilities. Simply re-sampling under an identical prompt often shifts outputs as significantly as modifying the prompt.

## Highlights & Insights
- **From Engineering Artifact to Statistical Inquiry**: By formalizing sampling stochasticity as a random effect rather than an ignorable nuisance, the work provides a rigorous statistical framework for benchmarking generative language models.
- **Syntactic Constraints Cause Semantic Collapse**: Strict negative formatting rules (P8) inadvertently constricted the model's semantic exploration space, causing repetitive mode collapse and proving that structural constraints degrade open-ended divergence.
- **Empirical Guidance for Evaluation Sample Complexity**: For stable generalist models, modest sample sizes suffice for coarse ranking; for high-variance specialist models, robust evaluation of tail capabilities requires $N \ge 50$ repeated samples.

## Limitations & Future Work
- **Single Creative Stimulus Scope**: The evaluation focused exclusively on alternative uses for a plastic bottle within the AUT paradigm to achieve $N=12{,}000$ depth; future work should examine whether variance allocations transfer to low-entropy domains such as formal logic or code generation.
- **Confounded Model Factor**: Accessing commercial models via APIs conflates pure model architecture with post-training alignment, system prompts, provider-optimized default decoding settings, and infrastructure load.
- **Discrete Fluency Modeling**: Fluency was analyzed using Gaussian linear mixed models; adopting Generalized Linear Mixed Models (GLMM) with Poisson or Negative Binomial distributions would better reflect discrete count statistics.

## Related Work & Insights
- **vs. Automated Prompt Optimizers (INSTINCT, GEPA)**: Iterative prompt mutation algorithms typically optimize prompts based on single-shot feedback; given that 10–34% of variance stems from intra-model sampling noise, single-sample optimizers risk severely overfitting to sampling stochasticity.
- **vs. Inference-Time Ensembling (DIPPER)**: While DIPPER claims prompt perturbation is the only meaningful source of diversity, this study proves that intra-model sampling distributions possess substantial breadth that can be tapped without changing prompts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First large-scale, mathematically rigorous orthogonal variance decomposition of LLM creativity outputs, challenging fundamental assumptions of single-sample evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 12 frontier models, 10 prompting strategies, 12,000 total generations, and over 560k parsed ideas analyzed with linear mixed models and bootstrap verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual progression from psychological psychometrics to LLM probabilistic fundamentals, accompanied by dense, high-clarity empirical reporting.
- Value: ⭐⭐⭐⭐⭐ Establishes critical methodological standards for prompt engineering, reproducibility, and sample complexity in LLM benchmarking.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] The Expressivity Boundary of Probabilistic Circuits: A Comparison with Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/the_expressivity_boundary_of_probabilistic_circuits_a_comparison_with_large_lang/)
- [\[ICML 2026\] Creative Collision: Directorial Persona Steering and Competition in Large Language Models](../../ICML2026/llm_nlp/creative_collision_directorial_persona_steering_and_competition_in_large_languag.md)
- [\[NeurIPS 2026\] On the Importance of Gating: Memorization vs. In-Context Learning in State Space Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_importance_of_gating_memorization_vs_in_context_learning_in_state_sp/)
- [\[NeurIPS 2026\] Language Model Memory and Memory Models for Language](https://en.papernotes.org/NeurIPS2026/llm_nlp/language_model_memory_and_memory_models_for_language/)
- [\[ICLR 2026\] SPRIG: Improving Large Language Model Performance by System Prompt Optimization](../../ICLR2026/llm_nlp/sprig_improving_large_language_model_performance_by_system_prompt_optimization.md)

</div>

<!-- RELATED:END -->
