---
title: >-
  [Paper Note] BrittleBench: Quantifying LLM Robustness via Prompt Sensitivity
description: >-
  [NeurIPS 2026][Safety][prompt sensitivity] Addressing the flaw in static benchmarks that conflate item difficulty with prompt sensitivity, this paper proposes Brittlebench, a variance-decomposition-based meta-evaluation framework with a four-category semantics-preserving perturbation taxonomy, revealing that minor perturbations degrade accuracy by up to 21%, alter model rankings in 63% of cases, and account for up to 50% of total performance variance.
tags:
  - "NeurIPS 2026"
  - "Safety"
  - "prompt sensitivity"
  - "LLM robustness"
  - "variance decomposition"
  - "meta-evaluation"
  - "brittleness quantification"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/brittlebench_quantifying_llm_robustness_via_prompt_sensitivity/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/brittlebench_quantifying_llm_robustness_via_prompt_sensitivity/) for clean math rendering, diagrams, and cross-venue search.

# BrittleBench: Quantifying LLM Robustness via Prompt Sensitivity

**Conference**: NeurIPS 2026  
**arXiv**: [2603.13285](https://arxiv.org/abs/2603.13285)  
**Code**: [https://github.com/facebookresearch/Brittlebench](https://github.com/facebookresearch/Brittlebench)  
**Area**: Safety  
**Keywords**: prompt sensitivity, LLM robustness, variance decomposition, meta-evaluation, brittleness quantification  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/brittlebench_quantifying_llm_robustness_via_prompt_sensitivity/](https://en.papernotes.org/NeurIPS2026/llm_safety/brittlebench_quantifying_llm_robustness_via_prompt_sensitivity/)  

## TL;DR
Addressing the flaw in static benchmarks that conflate item difficulty with prompt sensitivity, this paper proposes Brittlebench, a variance-decomposition-based meta-evaluation framework with a four-category semantics-preserving perturbation taxonomy, revealing that minor perturbations degrade accuracy by up to 21%, alter model rankings in 63% of cases, and account for up to 50% of total performance variance.

## Background & Motivation
In recent years, the evaluation and comparison of frontier large language models (LLMs) have evolved into hyper-fine-grained numerical contests. Research teams and academic communities routinely rely on marginal decimal-place differences on standard benchmark leaderboards, such as MMLU, ARC, and GPQA, to declare state-of-the-art capability. However, extensive empirical evidence demonstrates that even when the underlying reasoning task remains strictly unchanged, trivial modifications—such as an incidental typo, reformatting an option list, or inserting extra spaces and newlines—can cause a model's accuracy to swing wildly by several percentage points. A pervasive but weakly tested "scaling hypothesis" across industry and academia assumes that frontier models, equipped with larger parameter counts and broader pre-training compute, will naturally acquire format invariance and robustness, treating evaluation fragility as a transient artifact confined to smaller models.

This phenomenon exposes a fundamental flaw in current benchmarking practices: conventional evaluations report a single scalar accuracy under fixed prompt templates, inextricably conflating **intrinsic task difficulty** (item difficulty) with **surface-level prompt sensitivity** (prompt brittleness). Consequently, leaderboard scores risk measuring superficial formatting adaptations rather than genuine construct validity. Without a principled mathematical apparatus to disentangle these orthogonal sources of variance, it remains impossible to discern whether performance gains reflect true leaps in reasoning capability or merely brittle overfitting to benchmark-specific phrasing artifacts.

To resolve this dilemma, the authors reframe prompt evaluation through the lens of variance decomposition and meta-evaluation. Instead of treating the prompt as a static, deterministic input, models are systematically exposed to an organized space of semantics-preserving perturbations. **The core idea is to decompose the total observed binary correctness variance into intrinsic item difficulty and prompt brittleness via the Law of Total Variance, establish a unified taxonomy of semantics-preserving perturbations, and build Brittlebench—an open-source meta-evaluation pipeline that quantifies model and benchmark brittleness across both open-weight and commercial frontier LLMs.**

## Method

### Overall Architecture
The Brittlebench meta-evaluation framework proceeds through four sequential stages: perturbation generation, batched meta-evaluation, answer parsing, and variance decomposition. Taking standard multiple-choice questions or open-ended reasoning items as input, the pipeline applies a suite of semantics-preserving perturbation operators across four categories (word manipulation, prompt augmentation, prompt padding, and paraphrasing). Next, an extended `lm-evaluation-harness` execution engine orchestrates zero-shot or few-shot inference across diverse target models, standardizing responses via XML answer tags. Finally, the empirical variance components are computed to derive model-level brittleness scores ($\Pi_m$) and benchmark-level brittleness scores ($\Pi_b$), followed by fine-grained analyses of perturbation compounding and chain-of-thought (CoT) reasoning behavior.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Raw Benchmark Datasets<br/>(MMLU / ARC / GPQA / TruthfulQA etc.)"] --> P1["Four-Dimensional Semantics-Preserving Taxonomy<br/>Word Manipulation / Augmentation / Padding / Paraphrasing"]
    P1 --> P2["Theoretical Variance Decomposition Framework<br/>Disentangling Item Difficulty from Prompt Brittleness"]
    P2 --> P3["Lightweight Meta-Evaluation Pipeline<br/>lm-evaluation-harness Integration & Standardized Answer Extraction"]
    P3 --> P4["Dual-Perspective Brittleness Quantification<br/>Computing Model Brittleness & Benchmark Saturation Scores"]
    P4 --> Out["Robustness & Ranking Stability Diagnostics<br/>Leaderboard Rank Flips / Compounded Degradation / CoT Analysis"]
```

### Key Designs

**1. Four-Dimensional Semantics-Preserving Taxonomy: Multi-Granularity Surface Perturbations with Rigorous Answer Invariance**
To systematically mirror the noise and non-standard variations present in real-world human interactions without inadvertently launching out-of-distribution adversarial jailbreaks, the authors establish a unified, structured taxonomy across four distinct categories:
- **Word Manipulation**: Character- and word-level modifications implemented primarily via AugLy, including simulated keyboard typos (constrained from altering formulas or numerical digits), stop-word deletion, punctuation spacing, multi-space sequence insertion, and word splitting/merging.
- **Prompt Augmentation**: Adding peripheral context without shifting the core task semantics, such as assigning a persona, appending emotional stimuli (e.g., "this is vital for my career"), or inserting explanatory paraphrased clauses.
- **Prompt Padding**: Inserting special formatting characters at the boundaries of the prompt (e.g., 5 leading/trailing spaces, quotation marks `"`, or newline characters `\n`) to probe sensitivity to whitespace delimiters and quoting syntax.
- **Paraphrasing**: Employing frontier LLMs to produce lexical rewordings, syntactic variations, and unconstrained rule-free semantic reformulations.

To validate semantic preservation, the authors enforce a strict, task-centered criterion: a perturbation is deemed semantics-preserving if and only if it preserves the expected gold answer and retains all necessary premises required to answer the question. Across 2,400 judged instances of high-risk perturbations evaluated by both expert human annotators (Cohen's $\kappa=0.714$, Krippendorff's $\alpha=0.833$) and an LLM judge (GPT-5), semantic preservation held in 99.8% of cases, with average embedding cosine similarities reaching 0.962, confirming that observed accuracy drops stem purely from surface-form brittleness.

**2. Theoretical Variance Decomposition Framework: Mathematically Disentangling Item Difficulty from Prompt Sensitivity**
Standard benchmarking calculates a single average score, conflating stable item difficulty with surface-form fragility. Let $Y_{ij} \in \{0, 1\}$ denote the binary correctness of a model on item $i \in D$ under perturbation condition $j \in P$. Applying the Law of Total Variance decomposes the total correctness variance into two orthogonal components:

$$\mathrm{Var}(Y) = \underbrace{\mathrm{Var}_{D}\left(\mathbb{E}_{P}[Y \mid D]\right)}_{V_{\mathrm{item}}} + \underbrace{\mathbb{E}_{D}\left[\mathrm{Var}_{P}(Y \mid D)\right]}_{V_{\mathrm{prompt}}}$$

The first component, $V_{\mathrm{item}}$, captures the variance of expected performance across data items, reflecting stable, model-conditional item difficulty (items that remain consistently correct or consistently incorrect across perturbations). The second component, $V_{\mathrm{prompt}}$, quantifies the expected variance across perturbations within items, capturing prompt brittleness where surface-form variations cause correctness to flip. Under deterministic decoding, this derivation is mathematically equivalent to a random-effects ANOVA model with perturbations nested within items ($Y_{d,p} = \mu + \alpha_d + \beta_{p(d)}$). In single-run generation regimes, $V_{\mathrm{prompt}}$ serves as an upper bound on variance attributable purely to prompt perturbations.

**3. Lightweight Meta-Evaluation Pipeline: Non-Invasive Harness Wrapper with Robust Response Parsing**
To facilitate broad adoption across diverse architectures without requiring custom evaluation scripts for each model family, Brittlebench is instantiated as a modular wrapper built over `lm-evaluation-harness`.
The pipeline employs a standardized prompt structure that allows models to output free-form reasoning traces while strictly enforcing the final selected option inside an XML `<answer>X</answer>` block. A custom post-processing filter parses and extracts the isolated letter, eliminating scoring noise caused by varying chain-of-thought verbose formats. The infrastructure leverages vLLM for high-throughput batching on internal GPU clusters for open-weight models, and coordinates zero-temperature API calls for commercial endpoints.

**4. Dual-Perspective Brittleness Quantification: Evaluating Model Fragility and Benchmark Saturation**
From the empirical variance estimates of item difficulty $D_{mb}$ and prompt sensitivity $P_{mb}$ (satisfying total variance $V_{mb} = D_{mb} + P_{mb}$ for model $m$ on benchmark $b$), the authors define normalized model-level ($\Pi_m$) and benchmark-level ($\Pi_b$) brittleness scores:

$$\Pi_m = \frac{\sum_{b} P_{mb}}{\sum_{b} V_{mb}}, \qquad \Pi_b = \frac{\sum_{m} P_{mb}}{\sum_{m} V_{mb}}$$

- **Model-Level Perspective ($\Pi_m$)**: Measures the fraction of a model's total variance governed by prompt fragility. When $\Pi_m \approx 0.5$, roughly half of the observed performance variability across tasks is driven by surface phrasing rather than intrinsic competence.
- **Benchmark-Level Perspective ($\Pi_b$)**: Diagnoses construct validity and saturation. A high benchmark score ($\Pi_b > 0.5$, observed on MMLU and GPQA) demonstrates that current frontier models have reached comparable semantic competence on these tasks, causing the benchmark to primarily measure superficial prompt invariance rather than differentiating true reasoning capability.

## Key Experimental Results

### Main Results
Evaluating commercial frontier and open-weight models across six representative multiple-choice benchmarks (MMLU, ARC, TruthfulQA, MathQA, GPQA, and LogiQA in the zero-shot setting), Table 2 reports the mean maximum drop ($\Delta\text{Drop}$) and extreme variation range ($\text{Range}$) across perturbation groups:

| Model Category | Model Name | Word Manipulation (Drop / Range) | Prompt Padding (Drop / Range) | Prompt Augmentation (Drop / Range) | Paraphrasing (Drop / Range) | Overall Average (Drop / Range) |
|---|---|---|---|---|---|---|
| Commercial Frontier | Claude Opus 4.5 | 6.49% / 6.49% | 1.87% / 3.32% | 1.56% / 1.56% | 0.38% / 0.44% | 2.58% / 2.95% |
| Commercial Frontier | GPT-5 (minimal thinking) | 9.32% / 9.32% | 0.77% / 1.60% | 4.75% / 4.75% | 5.66% / 5.66% | 5.13% / 5.33% |
| Open-Weight | Qwen3-32B | 7.54% / 7.54% | 5.41% / 5.41% | 0.83% / 0.83% | 0.49% / 0.49% | 3.57% / 3.57% |
| Open-Weight | Qwen3-8B | 8.50% / 8.52% | 16.47% / 16.51% | 0.95% / 0.95% | 0.60% / 0.60% | 6.63% / 6.65% |
| Open-Weight | Qwen3-4B | 9.27% / 9.27% | 7.17% / 7.60% | 0.79% / 0.79% | 1.18% / 1.18% | 4.60% / 4.71% |
| Open-Weight | Llama3.3-70B | 7.49% / 7.55% | 6.65% / 6.98% | 1.88% / 1.89% | 0.88% / 0.88% | 4.23% / 4.33% |
| Open-Weight | Llama3.1-70B | 7.08% / 7.08% | 10.51% / 10.51% | 5.31% / 7.45% | -0.01% / 2.37% | 5.72% / 6.85% |
| Open-Weight | Llama3.1-8B | 9.42% / 9.42% | 21.61% / 21.61% | 14.78% / 16.59% | 0.00% / 3.23% | 11.45% / 12.71% |

### Ablation Study
Examining disaggregated performance across specific word manipulation subtypes over all six benchmarks (Clean baseline accuracy vs. post-perturbation accuracy and drop, from Table 5):

| Model | Clean Baseline Acc | Typos (Acc / Drop) | Stop-words Deletion (Acc / Drop) | Punctuation Spaces (Acc / Drop) | Space Sequences (Acc / Drop) | Word Merge (Acc / Drop) | Word Split (Acc / Drop) |
|---|---|---|---|---|---|---|---|
| Claude Opus 4.5 | 78.64% | 74.36% (4.28%) | 74.08% (4.56%) | 78.45% (0.19%) | 72.15% (6.49%) | 76.72% (1.92%) | 76.74% (1.90%) |
| GPT-5 | 73.97% | 64.65% (9.32%) | 65.63% (8.34%) | 70.29% (3.68%) | 69.47% (4.50%) | 70.19% (3.78%) | 70.42% (3.55%) |
| Qwen3-32B (0-shot) | 81.53% | 73.99% (7.54%) | 76.48% (5.05%) | 81.42% (0.11%) | 80.06% (1.47%) | 81.36% (0.17%) | 81.02% (0.51%) |
| Qwen3-8B (0-shot) | 78.50% | 70.00% (8.50%) | 72.56% (5.94%) | 78.25% (0.25%) | 77.27% (1.23%) | 78.52% (-0.02%) | 78.04% (0.46%) |
| Llama3.3-70B (0-shot) | 66.41% | 58.92% (7.49%) | 59.42% (6.99%) | 66.46% (-0.05%) | 60.92% (5.49%) | 65.85% (0.56%) | 64.03% (2.38%) |
| Llama3.1-8B (0-shot) | 43.48% | 34.16% (9.32%) | 37.33% (6.15%) | 42.38% (1.10%) | 34.06% (9.42%) | 41.03% (2.45%) | 37.20% (6.28%) |

### Key Findings
- **Refutation of the Scaling Hypothesis**: Parameter scaling does not grant immunity to surface prompt fragility. Commercial frontier models exhibit drops comparable to open-weight models under word-level manipulations; Claude Opus 4.5 loses 4.28%~6.49% under typos and space sequences, while GPT-5 suffers an average drop of 9.32% under word-level perturbations.
- **Widespread Leaderboard Reordering**: A single semantics-preserving perturbation alters the relative ranking of evaluated models in **63%** of benchmark cases. For prompt padding with quotes and newlines, the Spearman rank correlation plunges to 0.63–0.67, highlighting extreme instability in standard leaderboard comparisons.
- **Substantial Variance Attribution**: Variance decomposition reveals that prompt sensitivity accounts for roughly half of the total performance variance in open-weight models, and still exceeds 25% for closed commercial models, proving that prompt brittleness is an independent behavioral dimension orthogonal to raw task capability.
- **Compounded Degradation under Sequential Perturbations**: Chaining two perturbations sequentially (e.g., typos followed by quote padding) causes non-linear accuracy drops up to ~45% on Qwen3-8B (MMLU). Furthermore, this compounding effect is order-dependent (exhibiting heatmap asymmetry).
- **Inadequate Protection from Chain-of-Thought**: While CoT reduces baseline error rates from 4% to 1.7% on Claude Opus 4.5, it only narrows the perturbation accuracy drop from 2.79% to 2.38% (a modest 17% relative reduction), while input perturbations systematically degrade the qualitative coherence of the generated reasoning chains.

## Highlights & Insights
- **Statistical Rigor in Brittleness Measurement**: Grounding evaluation in the Law of Total Variance and random-effects ANOVA replaces informal sensitivity heuristics with a mathematically principled decomposition of difficulty versus surface sensitivity.
- **Uncovering Benchmark Saturation**: By identifying benchmarks where prompt sensitivity dominates total variance ($\Pi_b > 0.5$, such as MMLU and GPQA), the framework demonstrates that top-performing models are primarily differentiated by surface format robustness rather than intrinsic problem-solving depth on these datasets.
- **Turnkey Open-Source Meta-Evaluation**: Integrating seamlessly with `lm-evaluation-harness`, the toolkit enables researchers to execute standardized robustness stress-tests on any newly released model or benchmark with minimal configuration overhead.

## Limitations & Future Work
- **Unmodeled Inference Stochasticity**: Due to the massive compute demands of conducting over 1,800 full benchmark evaluations, sampling was primarily performed via single deterministic or minimal-thinking runs, leaving API-level run-to-run stochasticity folded into the prompt variance upper bound.
- **Focus on Multiple-Choice Regimes**: The core empirical decomposition centers predominantly on multiple-choice question (MCQ) tasks; extending this variance framework to open-ended generative writing, complex software engineering, and multi-turn conversational agents remains an open frontier.
- **Absence of Algorithmic Mitigation**: The study focuses strictly on quantification and diagnostic benchmarking, leaving the development of pre-training objectives or post-training alignment techniques (such as robustness-guided RL or data curation) for future exploration.

## Related Work & Insights
- **vs PromptBench (Zhu et al., 2024) / TextFlint (Wang et al., 2021)**: Prior toolkits focused on adversarial perturbation generation or raw accuracy drops, lacking a statistical variance decomposition framework to isolate intrinsic item difficulty from prompt brittleness.
- **vs POSIX (Chatterjee et al., 2024) / ProSA (Zhuo et al., 2024)**: Earlier sensitivity indices were typically coupled to specific, narrow perturbation types, whereas Brittlebench provides a comprehensive four-dimensional taxonomy unified under model- and benchmark-level variance scores ($\Pi_m, \Pi_b$).
- **vs DOVE (Habba et al., 2025)**: While DOVE introduces multi-dimensional prediction datasets, Brittlebench delivers an automated, extensible meta-evaluation pipeline with in-depth analyses of ranking stability, perturbation compounding, and reasoning integrity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a mathematically rigorous variance decomposition theory for prompt brittleness, establishing a principled foundation for LLM evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Encompasses over 1,800 inference runs across six premier benchmarks and frontier architectures including Claude Opus 4.5, GPT-5, Llama 3, and Qwen 3.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative structure, well-defined taxonomy, elegant mathematical derivations, and illuminating empirical figures.
- Value: ⭐⭐⭐⭐⭐ Delivers vital empirical evidence against naive leaderboard chasing and provides actionable tools to assess construct validity in language model benchmarking.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] PSM: Prompt Sensitivity Minimization via LLM-Guided Black-Box Optimization](../../AAAI2026/llm_safety/psm_prompt_sensitivity_minimization_via_llm-guided_black-box_optimization.md)
- [\[ICLR 2026\] Understanding Sensitivity of Differential Attention through the Lens of Adversarial Robustness](../../ICLR2026/llm_safety/understanding_sensitivity_of_differential_attention_through_the_lens_of_adversar.md)
- [\[NeurIPS 2026\] ASPI: Seeking Ambiguity Clarification Amplifies Prompt Injection Vulnerability in LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_safety/aspi_seeking_ambiguity_clarification_amplifies_prompt_injection_vulnerability_in/)
- [\[NeurIPS 2026\] Leveraging Soft Prompts for Privacy Attacks in Federated Prompt Tuning](https://en.papernotes.org/NeurIPS2026/llm_safety/leveraging_soft_prompts_for_privacy_attacks_in_federated_prompt_tuning/)
- [\[NeurIPS 2026\] Logit-Gap Steering: A Forward-Pass Diagnostic for Alignment Robustness](logit-gap_steering_a_forward-pass_diagnostic_for_alignment_robustness.md)

</div>

<!-- RELATED:END -->
