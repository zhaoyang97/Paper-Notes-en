---
title: >-
  [Paper Note] How Human-Like Are Large Language Models? A Register-Aware Linguistic Evaluation Framework
distinctions: [Oral]
description: >-
  [EMNLP 2026][LLM Evaluation] This work presents a register-aware linguistic evaluation framework formalizing human-likeness as a two-sample test over 67 lexicogrammatical features and MMD, revealing that modern LLMs remain far from genuinely human-like across registers.
tags:
  - "EMNLP 2026"
  - "LLM Evaluation"
  - "Human-Likeness Evaluation"
  - "Register-Aware"
  - "Computational Linguistics"
  - "Maximum Mean Discrepancy"
  - "Lexicogrammatical Features"
date: 2026-11-03
content_hash: 384dd15bf5ffc215
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_evaluation/how_human_like_are_large_language_models_a_register_aware_linguistic_evaluation_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_evaluation/how_human_like_are_large_language_models_a_register_aware_linguistic_evaluation_/) for clean math rendering, diagrams, and cross-venue search.

# How Human-Like Are Large Language Models? A Register-Aware Linguistic Evaluation Framework

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.34/)  
**Code**: [https://github.com/BjoernNieth/Register_Aware_LLMs](https://github.com/BjoernNieth/Register_Aware_LLMs)  
**Area**: LLM Evaluation  
**Keywords**: Register-aware evaluation, Linguistic evaluation framework, Maximum Mean Discrepancy, Biber features, Human-likeness  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_evaluation/how_human_like_are_large_language_models_a_register_aware_linguistic_evaluation_/](https://en.papernotes.org/EMNLP2026/llm_evaluation/how_human_like_are_large_language_models_a_register_aware_linguistic_evaluation_/)  

## TL;DR

A novel register-aware linguistic evaluation framework is introduced based on 67 Biber lexico-grammatical features and Maximum Mean Discrepancy (MMD) two-sample testing, revealing that prominent open-source LLMs deviate systematically from the human baseline across registers, and human-likeness depends heavily on communicative register rather than model parameter scale.

## Background & Motivation

Mainstream evaluations of Large Language Models (LLMs) predominantly focus on task-oriented benchmarks, factual correctness, and downstream accuracy. However, they consistently overlook the fundamental question of how closely generated texts resemble real human language on an intrinsic linguistic level. From the standpoint of corpus linguistics, human language production is inherently context-dependent, where situational factors—including communicative purpose, audience, interaction mode, and production circumstances—govern distinct varieties of language use termed "registers". Even when an LLM-generated text is factually sound, failing to respect the register-specific frequency and co-occurrence patterns of linguistic features renders it unnatural to human readers, undermining conversational trust and failing to fulfill practical communicative objectives.

Existing corpus-level analyses of LLM stylistic variation suffer from critical limitations. Most studies evaluate models under explicit-register conditioning by supplying a lengthy human prefix for continuation, which merely tests prompt-following memory rather than an internal, generative understanding of register norms. Furthermore, prior work typically compares marginal frequency distributions or relies on uninterpretable neural embeddings (e.g., MAUVE), lacking a metric that simultaneously provides a principled statistical test and human-interpretable linguistic diagnostics.

To address these shortcomings, assessing human-likeness requires treating situational register as a first-class dimension. **The core idea is to frame human-likeness evaluation as a two-sample testing problem over a register-conditioned feature space, employing implicit-register prompt conditioning alongside 67 Biber lexico-grammatical features and Maximum Mean Discrepancy (MMD) to deliver a statistically rigorous, highly interpretable metric.**

## Method

### Overall Architecture

The evaluation pipeline comprises four tightly coupled stages: register-grounded corpus generation under implicit prompts, multidimensional feature extraction, feature standardization with kernel mean embedding mapping, and two-sample discrepancy quantification with functional dimension projection. Given a target register, the framework subsamples a representative human reference corpus and converts situational metadata into natural-language generation prompts without leaking source text. Open-source LLMs generate synthetic text under zero- and few-shot regimes. Lexico-grammatical analysis extracts 67 standardized features per text, mapped into a Reproducing Kernel Hilbert Space (RKHS) to compute the MMD against a resampled human-human baseline confidence interval.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Target Register & Context Metadata<br/>R = {r_1, ..., r_K}"] --> B["Implicit-Register Conditioning<br/>Metadata-driven task prompt generation"]
    B --> C["67 Biber Linguistic Feature Extraction<br/>pybiber frequency parsing & length control"]
    C --> D["Feature Standardization & Kernel Embedding<br/>Z-score normalization & median heuristic RBF"]
    D --> E["MMD Two-Sample Discrepancy Testing<br/>Model-vs-human distance & human baseline CI"]
    E --> F["Biber Dimension Score Projection<br/>Involvement, narrativity & persuasion attribution"]
```

### Key Designs

**1. Implicit-Register Conditioning: Eliminating Prefix-Continuation Shortcut Biases**

Conventional evaluation prompts provide human text prefixes for continuation, which confounds instruction following with the model's intrinsic command of register-appropriate style. To circumvent this shortcut, the proposed framework enforces implicit-register conditioning. Generation prompts strictly omit source text passages, translating only contextual metadata (such as participant demographics, conversation topics, setting activities, paper title and abstract, or procedure headlines) into high-level writing task descriptions. The model must independently infer and operationalize the linguistic conventions demanded by the communicative scenario. In few-shot settings, in-context demonstrations are selected with distinct, non-overlapping contexts to ensure models deduce register conventions in-context rather than merely copying lexical phrasing.

**2. 67 Biber Lexico-Grammatical Features and Interpretable Functional Dimension Projection**

Unlike black-box embeddings that obscure the linguistic causes of stylistic failure, the framework integrates Douglas Biber's established Multi-Dimensional Analysis (MDA) methodology. It extracts 67 fine-grained syntactic and lexical features, spanning tense and aspect markers, pronoun categories, nominalizations, participial clauses, passive forms, and prepositional structures. Crucially, these features are linearly combined using validated historical factor loadings onto six primary communicative dimensions: Involved vs. Informational Production, Narrative vs. Non-Narrative Concerns, Explicit Reference, Overt Expression of Persuasion, Abstract Style, and On-line Informational Elaboration. This transforms abstract statistical divergences into actionable grammatical diagnostics.

**3. Two-Sample Statistical Discrepancy Testing via Standardized MMD**

Because discrete, high-dimensional linguistic feature distributions hinder continuous density estimation, the framework applies the Maximum Mean Discrepancy (MMD) within a Reproducing Kernel Hilbert Space $\mathcal{H}_k$:

$$\text{MMD}^2(P_r, P_{r,\theta}) = \|\mu_{P_r} - \mu_{P_{r,\theta}}\|^2_{\mathcal{H}_k} = \mathbb{E}_{x,x'}[k(x,x')] - 2\mathbb{E}_{x,y}[k(x,y)] + \mathbb{E}_{y,y'}[k(y,y')]$$

Equipped with an RBF kernel $k(x, y) = \exp(-\gamma \|x - y\|^2)$, where the bandwidth $\gamma$ is calculated via the median heuristic across pooled human samples, the metric guarantees that $\text{MMD} = 0$ if and only if distributions match identically. All features are standardized using the empirical mean and standard deviation of the comprehensive human corpus. A bootstrapped $95\%$ confidence interval for human-human MMD at sample size $n=600$ serves as an empirical upper bound; any model distance exceeding this bound constitutes a statistically confirmed register divergence.

### A Worked Example

Consider generating academic introductions for the S2ORC_ACL register:
1. **Contextual Input**: The prompt generator takes the title and abstract metadata from an ACL paper and formats the instruction: "You are an author of ACL papers. Your task is to write the introduction of a paper given its title and abstract. Write an introduction of at least 400 words. Output only the introduction text."
2. **Autoregressive Sampling & Length Clipping**: The target LLM (e.g., Llama-3.3-70B) generates output, soft-clipped to sentence boundaries between 400 and 440 tokens to mitigate length-induced positional bias.
3. **Feature Parsing**: pybiber parses the generated text, yielding a 67-dimensional frequency vector (e.g., nominalizations $= 24.1$, present participles $= 2.2$, split infinitives $= 1.3$).
4. **Standardization & MMD Computation**: The vector is standardized by the full ACL human reference parameters and evaluated via MMD against the $n=600$ human ACL corpus, recording an $\text{MMD}^2$ of $0.095$. This vastly exceeds the human-human $95\%$ CI bound ($\approx 0.0025$).
5. **Functional Attribution**: Projecting into Biber dimensions confirms that the model's text displays uncharacteristic narrative drift and over-generates phrasal coordinations and split infinitives compared to human computational linguistics researchers.

## Key Experimental Results

### Main Results

Evaluations span five distinct communicative registers: spontaneous spoken dialogue (BNC2014Spoken), academic introductions (S2ORC_ACL), instructional how-to articles (wikiHow), creative storytelling (WritingPrompts), and extreme news summarization/reporting (XSum). Seven instruction-tuned open-source models were benchmarked: Apertus-70B, Llama-3.3-70B, Llama-3.1-8B, Qwen-3-32B, Qwen-3-8B, Gemma-3-27B, and Gemma-3-12B.

The table below presents the observed zero-shot $\text{MMD}^2$ distances to the human reference distribution (lower indicates higher human-likeness; bold indicates closest to human):

| Register Category | Dataset | Human Baseline 95% CI Upper Bound | Best Model & MMD² | Runner-up Model & MMD² | Worst Model & MMD² |
|---|---|---|---|---|---|
| Spoken Conversation | BNC2014Spoken | ~0.0025 | **Qwen-3-8B (0.138)** | Llama-3.3-70B (0.162) | Gemma-3-27B (0.335) |
| Academic Writing | S2ORC_ACL | ~0.0025 | **Apertus-70B (0.048)** | Llama-3.1-8B (0.076) | Gemma-3-12B (0.285) |
| Instructive Text | wikiHow | ~0.0025 | **Apertus-70B (0.016)** | Qwen-3-8B (0.024) | Gemma-3-12B (0.108) |
| Creative Writing | WritingPrompts | ~0.0025 | **Qwen-3-32B (0.052)** | Qwen-3-8B (0.065) | Llama-3.1-8B (0.420) |
| News Reporting | XSum | ~0.0025 | **Qwen-3-32B (0.018)** | Apertus-70B (0.022) | Llama-3.1-8B (0.215) |

### Ablation Study

To demonstrate that the 67 Biber linguistic features offer sufficient discriminative capacity to distinguish AI-generated from human texts, a logistic regression classifier (5-fold cross-validation) was trained across all datasets.

The classification results on the held-out test sets are detailed below:

| Configuration / Register | Accuracy | ROC AUC | Note |
|---|---|---|---|
| All Registers Combined | 0.881 | 0.949 | Cross-register variance diminishes linear separation |
| Spoken Conversation (BNC2014Spoken) | 0.988 | 0.999 | Drastic grammatical differences yield near-perfect separation |
| Academic Writing (S2ORC_ACL) | 0.951 | 0.989 | Lexical length and coordination structures expose generation |
| Instructive Text (wikiHow) | 0.920 | 0.981 | Imperative forms and nominalization biases form clear boundaries |
| Creative Writing (WritingPrompts) | 0.923 | 0.970 | Tense distribution and modality deviations are readily captured |
| News Reporting (XSum) | 0.954 | 0.992 | Distinct clausal and participial construction patterns |

### Key Findings

- **Universal Deviation from Human Baselines**: Across all five registers and seven open-source models, no model achieved an MMD² falling within the human-human sampling confidence interval, proving that modern LLMs consistently diverge from real human linguistic feature distributions.
- **Human-Likeness is Register-Dependent, Not Scale-Driven**: Parameter scale does not guarantee stylistic human-likeness. The smaller Qwen-3-8B significantly outperformed larger models like Llama-3.3-70B in spoken dialogue, creative writing, and news reporting, while the fully open Apertus-70B excelled in academic writing and instructional guides.
- **Systematic Machine Biases Across Domains**: All tested LLMs universally exhibit biases toward longer mean word lengths, elevated frequencies of present participle clauses, and increased rates of nominalizations compared to human writers. In conversational settings, models consistently under-produce personal involvement markers.
- **Robustness to Prompt Variations**: Prompt ablation shows that varying tone, phrasing, and instruction order shifts absolute MMD² magnitudes slightly but preserves relative model rankings with high correlation (Spearman rank correlation $\ge 0.985$). Few-shot demonstrations aid smaller models like Llama-8B but fail to bridge the structural distributional gap.

## Highlights & Insights

- Bridged classical functional corpus linguistics (Biber MDA) with statistical learning theory (RKHS MMD), establishing an interpretable and mathematically sound benchmark for language generation.
- Debunked the assumption that scaling model parameters inherently improves stylistic naturalness, proving that linguistic human-likeness is highly situational and requires register-sensitive post-training.
- The proposed MMD formulation can serve directly as a differentiable training objective or reward penalty to guide alignment toward full human distributions while curbing machine mode collapse.

## Limitations & Future Work

- **Language and Feature Scope**: The evaluation is confined to English corpora and relies on 67 fixed grammatical rules, which may not encompass all subtle nuances of conversational pragmatics.
- **Prompting Regimes**: The empirical study targets basic zero-shot and few-shot generation, leaving complex test-time reasoning strategies (e.g., Chain-of-Thought or self-refinement) unexamined.
- **Independence from Task Efficacy**: The framework quantifies linguistic stylistic alignment, but texts closer to the human distribution are not inherently guaranteed to possess superior factual truthfulness or argument persuasiveness.

## Related Work & Insights

- **vs MAUVE**: While MAUVE utilizes neural hidden embeddings to compute divergence frontiers, it is a complete black-box; the Biber-MMD framework achieves equal statistical rigor while pinpointing exactly which grammatical constructs drive stylistic disparities.
- **vs Continuation-Based Stylometry**: Prior stylometric evaluations rely on continuation of human prefixes, measuring memorized continuation rather than internal register conceptualization; this work evaluates purely metadata-driven, implicit generation.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the intersection of register-functional corpus linguistics and MMD two-sample testing for LLMs]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluation spanning 7 models, 5 diverse registers, statistical CI bounds, and prompt ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Flawlessly structured, statistically rigorous, and clearly motivated with thorough linguistic explanations]
- Value: ⭐⭐⭐⭐⭐ [Provides an open-source, actionable diagnostic tool and alignment target for human-like synthetic text generation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Unpacking Human Preference for LLMs: Demographically Aware Evaluation with the HUMAINE Framework](../../ICLR2026/llm_evaluation/unpacking_human_preference_for_llms_demographically_aware_evaluation_of_long-fo.md)
- [\[ACL 2026\] SciCustom: A Framework for Custom Evaluation of Scientific Capabilities in Large Language Models](../../ACL2026/llm_evaluation/scicustom_a_framework_for_custom_evaluation_of_scientific_capabilities_in_large_.md)
- [\[ICLR 2026\] Don't Pass@k: A Bayesian Framework for Large Language Model Evaluation](../../ICLR2026/llm_evaluation/dont_passk_a_bayesian_framework_for_large_language_model_evaluation.md)
- [\[ACL 2026\] Enhancing Linguistic Competence of Language Models through Pre-training with Language Learning Tasks](../../ACL2026/llm_evaluation/enhancing_linguistic_competence_of_language_models_through_pre-training_with_lan.md)

</div>

<!-- RELATED:END -->
