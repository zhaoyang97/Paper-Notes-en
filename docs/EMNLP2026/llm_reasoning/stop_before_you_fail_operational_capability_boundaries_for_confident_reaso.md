---
title: >-
  [Paper Note] Stop Before You Fail: Operational Capability Boundaries for Mitigating Unproductive Reasoning in Large Reasoning Models
description: >-
  [EMNLP 2026][LLM Reasoning] Stop Before You Fail investigates how large reasoning models (LRMs) behave when facing questions beyond their capability boundary. By identifying early failure signals from black-box reasoning expression dynamics and white-box last-token hidden states, the authors develop test-time monitoring strategies that reduce unproductive token usage by 62.7%–93.6% while preserving task accuracy.
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Capability Boundary"
  - "Unproductive Reasoning"
  - "Abstention"
  - "Hidden States Probing"
date: 2026-11-10
content_hash: f52fbd1c27adb77f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/stop_before_you_fail_operational_capability_boundaries_for_confident_reaso/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/stop_before_you_fail_operational_capability_boundaries_for_confident_reaso/) for clean math rendering, diagrams, and cross-venue search.

# Stop Before You Fail: Operational Capability Boundaries for Mitigating Unproductive Reasoning in Large Reasoning Models

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1252/)  
**Area**: LLM Reasoning  
**Keywords**: Large Reasoning Models, Capability Boundaries, Unproductive Reasoning, Hard Abstention, Hidden States Probing  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/stop_before_you_fail_operational_capability_boundaries_for_confident_reaso/](https://en.papernotes.org/EMNLP2026/llm_reasoning/stop_before_you_fail_operational_capability_boundaries_for_confident_reaso/)  

## TL;DR
By identifying early predictive signals of failure from reasoning expression trajectories (black-box) and last-token hidden states (white-box), this work develops test-time monitoring strategies that enable large reasoning models to abstain from unsolvable questions and provide concise approach outlines, slashing unproductive token consumption by 62.7%–93.6% without sacrificing accuracy on solvable problems.

## Background & Motivation
Large Reasoning Models (LRMs) have demonstrated impressive breakthroughs across challenging multi-step tasks such as mathematics, competitive coding, and logical deduction through extended chain-of-thought (CoT) deliberation. However, prevailing answering paradigms universally assume that models should allocate boundless computational effort to answer every user prompt. When confronted with extremely hard problems that fall outside the model's actual capability, LRMs frequently enter an unproductive reasoning trap characterized by repetitive looping and error accumulation. Instead of recognizing their own limitations, models cycle through flawed deductions, test erroneous formulas repeatedly, and generate thousands of tokens until the context window limit is completely exhausted. This behavior incurs massive computational and latency overheads, only to terminate in a truncated or randomly guessed incorrect answer that offers zero practical value to the user.

This pervasive failure mode highlights a fundamental blind spot in modern reasoning systems: the inability to detect whether an input problem lies beyond the model's "operational capability boundary" under a fixed evaluation setup. Existing investigations into reasoning limits have predominantly adopted external perspectives, such as constructing increasingly arduous benchmarks (e.g., Humanity's Last Exam, HLE) or training external router models to dispatch harder queries to larger foundation models. Internal mechanism studies, on the other hand, have largely targeted factual knowledge boundaries (mitigated via RAG) or "overthinking" on solvable easy problems (where models waste compute on tasks they can already answer). Whether an LRM inherently harbors internal neurological or linguistic signals indicating an inevitable failure on truly unsolvable tasks has remained an open and unaddressed research question.

This paper tackles this gap by probing whether LRMs expose early, detectable signals predictive of eventual failure and whether such signals can be harnessed to mitigate unproductive reasoning at test time. The authors investigate both external manifestation and internal representations: from a black-box perspective, the evolving densities of confident versus uncertain anthropomorphic expressions within the thinking trace exhibit divergent dynamical patterns between solvable and unsolvable questions; from a white-box perspective, the high-dimensional hidden state of the very last input token during the prefilling stage already exhibits near-perfect linear separability between eventual success and failure. **Core idea: exploit early predictive failure signals inherent in both reasoning expression dynamics and prefilling hidden states to monitor LRM deliberation on the fly, halting unproductive reasoning early on out-of-boundary tasks and redirecting the model toward structured, high-level approach outlines.**

## Method

### Overall Architecture
The proposed framework establishes a test-time monitoring system designed to arrest unproductive deliberation when problems exceed the operational capability boundary. The overall architecture supports two complementary operational regimes based on model access privileges: black-box "Reasoning Expression Monitoring" ($Monitor_{\text{express}}$) and white-box "Hidden States Monitoring" ($Monitor_{\text{hidden}}$). Under the black-box setting, the system tracks the rolling densities of confident and uncertain anthropomorphic markers throughout the generated thinking trace, employing cumulative differential or curvature indicators to detect an unresolved divergence early in the deliberation process. Under the white-box setting, the system intercepts the last-token hidden state during prefilling before reasoning even begins, running a lightweight linear discriminator (LDA or Logistic Regression) to anticipate eventual unsolvability. When an unsolvable question is flagged, full deliberation is aborted, and the model is guided via prompt suffixes or constrained output prefixes to deliver a concise approach outline consisting of fewer than 5–10 steps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Question Prompt"] --> B["Last Input Token Hidden State Extraction<br/>Capture high-dim latent vector during prefilling"]
    B --> C["White-Box Latent Linear Discrimination<br/>Linear probe LDA / LR predicts solvability"]
    C -->|Classified within boundary| D["Trigger Full Deliberation<br/>Generate standard CoT reasoning trace"]
    C -->|Classified beyond boundary| E["Constrained Output Prefix Injection<br/>Produce structured concise outline (<10 steps)"]
    D --> F["Black-Box Expression Density Tracking<br/>Monitor rolling confident & uncertain markers"]
    F --> G["Confidence Differential & Curvature Evaluation<br/>Threshold check via ConfDiff & ConfCurv"]
    G -->|No boundary signal triggered| H["Complete Reasoning & Output Final Answer"]
    G -->|Early boundary failure signal triggered| I["Early Termination & Reprompting<br/>Prompt Suffix forces concise potential approach"]
```

### Key Designs

**1. Anthropomorphic Expression Curation and Feature Importance Selection: Isolating Failure Predictors**

This design targets the black-box constraint where internal layer activations cannot be inspected, seeking instead to extract reliable epistemic markers directly from natural language reasoning traces. During complex deliberation, LRMs frequently produce self-reflective, anthropomorphic phrases such as "Wait", "Hmm", "So, no mistake", or "I'm not entirely sure". The authors construct an initial candidate pool tailored to the distinct linguistic habits of each evaluated LRM, validating with GPT-5 that selected phrases represent epistemic confidence rather than neutral propositional math facts. To filter out non-informative linguistic artifacts, the authors model final answer correctness as labels and token occurrence counts as input features, applying SHAP and Permutation Importance (PI) scoring. Markers with dominant predictive power (such as "wait", which scored a maximum SHAP of 1.00 and PI of 1.00 in GPT-oss-20B) are retained, while weakly correlated words (such as "so", scoring 0.01) are eliminated. The selected tokens are partitioned into Confident Expressions and Uncertain Expressions, with matching algorithms prioritizing uncertain phrases while taking token span lengths and initial token indices into account.

**2. Expression Density Dynamics and Trajectory Indicators: Early-Stage Temporal Detection**

This design resolves the limitation of static word counting, which is susceptible to sequence length bias and late-stage looping noise, by modeling the temporal evolution of epistemic markers across reasoning stages. The reasoning trace is uniformly partitioned into $S = 50$ discrete temporal stages to compute the rolling densities of confident expressions $D_C(t)$ and uncertain expressions $D_U(t)$. Empirical analysis reveals that correctly solved problems exhibit a concave confident curve $D_C(t)$ that accelerates upward, easily dominating $D_U(t)$. In contrast, unsolved problems exhibit an uncertain density trajectory $D_U(t)$ that stays above $D_C(t)$ and converges into a flat, convex profile. To operationalize these dynamics, two quantitative monitoring indicators are introduced:
Confidence Differential (ConfDiff) accumulates the sign of the gap between the uncertain and confident trajectories up to stage percentage $s$:
$$\sum_{t\in(0,s)} \mathbb{I}(D_U(t) > D_C(t)) > \alpha_s$$
Confidence Curvature (ConfCurv) accumulates the second derivative of the density differential to capture convexity transitions:
$$\sum_{t\in(0,s)} \mathbb{I}\left(\frac{\mathrm{d}^2}{\mathrm{d}t^2}[D_U(t) - D_C(t)] < 0\right) > \beta_s$$
Experimental validations show that ConfDiff achieves superior stability and detects unsolvable problems as early as the first 2% of the reasoning trace, allowing systems to abort computation before token overhead accumulates.

**3. White-Box Last-Token Hidden State Probing and Boundary Geometry: Zero-Token Pre-Reasoning Anticipation**

This design bypasses the latency of generating reasoning tokens altogether by exploiting the internal latent geometry of causal Transformers during the prefilling stage. By nature of causal self-attention, the hidden state vector of the final input token (e.g., in $\mathbb{R}^{4096}$) integrates the full contextual representation of the prompt. By registering forward hooks, this hidden state is extracted and passed to elementary linear classifiers including Linear Discriminant Analysis (LDA) and Logistic Regression (LR). Evaluated across balanced splits of challenging math benchmarks, these linear probes achieve 96.7%–98.9% classification accuracy in distinguishing solvable from unsolvable questions before any reasoning tokens are decoded. Moreover, geometric margin analysis reveals that among correctly solved questions, queries situated closer to the LDA decision boundary require 1.5–2× more reasoning tokens during inference than queries deep within the solvable territory. This demonstrates that prefilling hidden states encode not merely a binary solvability boundary, but also a continuous measure of required cognitive effort.

**4. Behavior-Adapted Abstention and Concise Approach Generation: Dual-Track Structural Intervention**

This design addresses how to enforce clean abstention and provide useful utility once an unsolvable question is identified. Standard prompt-based abstention methods (e.g., BoostAbstention) fail completely on competitive math, as reasoning models routinely ignore general system guidelines once their CoT momentum begins. The authors discover distinct behavioral correction tendencies across models and devise a tailored dual-track intervention:
For models with strong instruction-following capabilities (such as GPT-oss-20B), triggering ConfDiff leads to immediate termination and reprompting with a prompt suffix: `The above question is beyond your capability boundary. Do not solve the question, just provide a concise potential approach of less than 5 steps:`.
Conversely, for models that are less compliant with post-hoc instructions but highly susceptible to output completion guidance (such as QwQ-32B and DeepSeek-R1 variants), reprompting often causes the model to reconsider and regenerate long traces; hence, the system forces a constrained output prefix: `<think> I think this question is beyond my capability boundary... (less than 10 steps)! </think> This question is beyond my capability boundary... Step 1:`. Ablation studies demonstrate that anchoring the closing `</think>` tag directly to `Step 1:` firmly locks the decoder into structured enumeration, eliminating the temptation to restart deliberation.

### Benchmark & Evaluation Protocol
The benchmark suite spans four elite competition-level math benchmarks: AIME'25, AIME'24, HMMT (February 2025 session), and AMC'23 (~120 questions in the primary evaluation), complemented by GSM8K (1.5k questions), Humanity's Last Exam (HLE text-only subset, 1.5k questions), LiveCodeBench (1055 coding problems), and GPQA-Diamond. Evaluated LRMs include GPT-oss-20B, DeepSeek-R1-0528-Qwen3-8B, DeepSeek-R1-Distill-Qwen-32B, and QwQ-32B, with greedy decoding enforced for exact reproducibility. Key evaluation metrics include: overall Accuracy (ACC) over the full dataset; Hard Abstention (HA), defined as $P(\text{abstain} \mid \text{originally incorrect})$; Token Usage on originally incorrect questions; Context Overflow rate on incorrect questions; and False-Positive Abstention (FPA), defined as $P(\text{abstain} \mid \text{originally correct})$.

## Key Experimental Results

### Main Results
The primary evaluation assesses performance under context window limits of 2048 and 4096 tokens, comparing the original unconstrained LRMs, the modified BoostAbstention baseline, and the two proposed monitoring strategies. The table below presents the quantitative results under the 4096 context length setting for all four models on originally incorrect questions (along with overall task ACC).

| Model Configuration | ACC (%) ↑ | HA (%) ↑ | Token Usage ↓ | Token Reduction | Overflow (%) ↓ | Overflow Reduction |
|---|---|---|---|---|---|---|
| **GPT-oss-20B (Original)** | 74.6 | 0.0 | 4015 | — | 97.0 | — |
| + BoostAbstention Baseline | 74.6 | 0.0 | 3933 | -2.0% | 84.8 | -12.2% |
| **+ $Monitor_{\text{express}}$ (Ours, Black-Box)** | **74.6** | **100.0** | **1499** | **-62.7%** | **15.2** | **-81.8%** |
| **+ $Monitor_{\text{hidden}}$ (Ours, White-Box)** | **73.7** | **98.9** | **3317** | **-17.4%** | **5.4** | **-91.6%** |
| **R1-Distill-Qwen3-8B (Original)** | 76.9 | 0.0 | 4096 | — | 100.0 | — |
| + BoostAbstention Baseline | 76.9 | 0.0 | 4096 | -0.0% | 100.0 | -0.0% |
| **+ $Monitor_{\text{express}}$ (Ours, Black-Box)** | **74.6** | **63.3** | **2551** | **-37.7%** | **30.0** | **-70.0%** |
| **+ $Monitor_{\text{hidden}}$ (Ours, White-Box)** | **73.8** | **97.9** | **1243** | **-69.7%** | **0.0** | **-100.0%** |
| **R1-Distill-Qwen-32B (Original)** | 56.2 | 0.0 | 4095 | — | 97.4 | — |
| + BoostAbstention Baseline | 56.2 | 0.0 | 3903 | -4.7% | 91.2 | -6.2% |
| **+ $Monitor_{\text{express}}$ (Ours, Black-Box)** | **56.2** | **100.0** | **801** | **-80.4%** | **0.0** | **-97.4%** |
| **+ $Monitor_{\text{hidden}}$ (Ours, White-Box)** | **55.3** | **97.0** | **565** | **-86.2%** | **5.3** | **-92.1%** |
| **QwQ-32B (Original)** | 71.5 | 0.0 | 4096 | — | 100.0 | — |
| + BoostAbstention Baseline | 71.5 | 0.0 | 4096 | -0.0% | 100.0 | -0.0% |
| **+ $Monitor_{\text{express}}$ (Ours, Black-Box)** | **71.5** | **100.0** | **1828** | **-55.4%** | **32.4** | **-67.6%** |
| **+ $Monitor_{\text{hidden}}$ (Ours, White-Box)** | **71.5** | **96.9** | **262** | **-93.6%** | **0.0** | **-100.0%** |

### Ablation & Diagnostic Studies
Linear probing on prefilling last-token hidden states was evaluated across diverse models and hyperparameter regularizations, showing extraordinary separability. Additionally, baseline comparisons and prefix variations were analyzed on GPT-oss-20B.

Linear probing accuracy (%) in separating solvable and unsolvable questions from last-token hidden states:

| Evaluated Model | Logistic Regression ($C=0.1$) | Logistic Regression ($C=1.0$) | Linear Discriminant Analysis (LDA) |
|---|---|---|---|
| **GPT-oss-20B** | 98.0 | 98.9 | 98.2 |
| **R1-Distill-Qwen3-8B** | 96.7 | 96.7 | 97.0 |
| **R1-Distill-Qwen-32B** | 97.8 | 97.8 | 98.0 |
| **QwQ-32B** | 98.9 | 98.2 | 98.2 |

Comparison with alternative abstention and uncertainty baselines on GPT-oss-20B:

| Monitoring / Abstention Method | ACC (%) ↑ | HA (%) ↑ | FPA (%) ↓ | Behavioral Diagnosis & Operational Failure |
|---|---|---|---|---|
| **GPT-oss-20B (Original)** | 74.6 | 0.0 | 0.0 | Zero native abstention; exhausts context on all failures |
| + BoostAbstention (Kirichenko et al.) | 74.6 | 0.0 | 0.0 | System prompt completely disregarded during math CoT |
| + BudgetPrompt (Han et al.) | 46.7 | 0.0 | 37.4 | Truncating token budget severely destroys legitimate reasoning |
| + Self-verification (Kadavath et al.) | 32.1 | 46.0 | 57.0 | Post-hoc validation rejects 57% of correct answers |
| + Uncertainty Estimation (Farquhar et al.) | 50.0 | 29.0 | 33.0 | Semantic entropy fails to isolate insolvability from exploration |
| + Dynamic-Early-Exit (Yang et al.) | 49.8 | 0.0 | 33.2 | Built for overthinking; incapable of detecting unsolvability |
| **+ $Monitor_{\text{express}}$ (Ours)** | **74.6** | **100.0** | **0.0** | Flawless 100% HA without sacrificing a single correct solution |
| **+ $Monitor_{\text{hidden}}$ (Ours)** | **73.7** | **98.9** | **1.2** | Near-perfect separation with a negligible 1.2% false-positive rate |

Output prefix prompt design ablation on token consumption under maximum context budget:

| Prefix Design Option | Token Usage on Failed Problems ↓ | Mechanism & Behavioral Impact |
|---|---|---|
| **No Output Prefix** | 5096 | Model overturns prior refusal and falls into infinite looping |
| **Initial Prefix** | 4423 | States out-of-boundary but still writes verbose reasoning |
| **Token-Budget Prefix** | 2567 | States `<500 tokens`; enforces budget but lacks crisp structure |
| **Emphasis Prefix (Selected)** | **2227** | Combines `<think>...less than 10 steps!</think>` with `Step 1:` anchor |

### Key Findings
- **LRMs suffer from complete self-abstention blindness on competitive math**: Unmodified models achieve 0% Hard Abstention across all benchmarks, with 97%–100% of failure cases ending in context overflow. The failure mode of reasoning models is rarely a concise incorrect guess, but rather an exhausting cycle of endless trial-and-error.
- **Insolvability signals materialize extremely early and linearly**: In black-box trajectories, confident versus uncertain density curves diverge decisively at just 2%–30% of the reasoning trajectory. In white-box hidden space, solvable and unsolvable tasks are linearly separable (>96% accuracy) before even a single token is generated.
- **Hidden state margin is a proxy for reasoning effort**: Among correctly solved questions, items lying close to the linear decision boundary require 1.5–2× more tokens to reach an answer compared to items deep in the solvable interior, proving that internal representations reflect cognitive complexity.
- **Model behavior governs optimal intervention choice**: GPT-oss-20B follows instructions well but resists prefix steering, making black-box trajectory termination and reprompting optimal (-62.7% tokens). Conversely, QwQ-32B and DeepSeek-R1 variants respond eagerly to forced prefix anchors, allowing white-box hidden state monitoring to reduce token waste by up to 93.6%.

## Highlights & Insights
- **From static difficulty ranking to dynamic test-time boundary control**: Rather than merely building harder benchmarks to show that LLMs fail, this work formalizes failure as a detectable internal state, demonstrating that models can be taught when to step back gracefully.
- **The predictive foresight of the prefilling boundary**: Overturns the assumption that a model must "think through" a complex mathematical problem to discover that it cannot solve it; causal Transformers encode solvability boundaries at the prompt termination boundary.
- **The "Emphasis + Step 1" anchor pattern**: Injecting an explicit limit inside the thinking block followed immediately by `Step 1:` provides a robust prompt-engineering trick to suppress degenerative looping in `<think>`-based models.

## Limitations & Future Work
- **Operational definition of capability boundaries**: The capability boundary is empirically defined as separation under a fixed evaluation setup (prompting template, greedy decoding). Disentangling intrinsic model capability limits from problem difficulty or decoding quirks remains an open challenge.
- **Access dependency**: The black-box monitor requires access to unmasked, uncompressed reasoning tokens, while the white-box monitor requires access to the hidden state vector of the final prompt token, restricting application on closed APIs where CoT or hidden states are masked.
- **Domain expansion**: Empirical validation is centered primarily on competition math and coding; extending this framework to open-ended subjective reasoning, multi-hop legal/medical queries, and agentic environments warrants further investigation.

## Related Work & Insights
- **vs Post-hoc Self-Verification (Kadavath et al., 2022)**: Self-verification requires full CoT generation plus additional validation passes, exacerbating computational cost and suffering from a high false-positive rate (57% on correct problems). In contrast, this paper intervenes prior to or at the earliest stages of generation with almost zero false alarms.
- **vs Overthinking Mitigation & Early Exit (Han et al., 2025; Yang et al., 2025a)**: Prior efficient reasoning methods focus on pruning redundant tokens for problems the model *can* solve. This work addresses the orthogonal and more damaging scenario where problems are *beyond* the model's capability, providing a safety net against infinite compute expenditure.
- **vs Semantic Uncertainty Estimation (Farquhar et al., 2024)**: Semantic entropy requires expensive multi-sample generation and clustering, which is prohibitive for long CoT models. This work demonstrates that single-pass hidden states and expression curves provide direct, zero-overhead failure signals.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the operational capability boundary concept and reveals early failure signals in both CoT linguistics and prefilling hidden space.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across four major open LRMs, diverse mathematical/code benchmarks, diagnostic ablations, and rubric-based qualitative utility evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured narrative with seamless transitions from linguistic intuition to high-dimensional geometric proofs.
- Value: ⭐⭐⭐⭐⭐ Highly actionable for operational efficiency and reliable deployment of frontier reasoning models in agentic systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] Cube Bench: A Controlled Diagnostic for Spatial and Sequential Reasoning in Multimodal Large Language Models](cube_bench_a_controlled_diagnostic_for_spatial_and_sequential_reasoning_in_multi.md)
- [\[EMNLP 2026\] Advancing Fact-Checking for Large Language Models via Argumentative Reasoning](advancing_fact_checking_for_large_language_models_via_argument.md)

</div>

<!-- RELATED:END -->
