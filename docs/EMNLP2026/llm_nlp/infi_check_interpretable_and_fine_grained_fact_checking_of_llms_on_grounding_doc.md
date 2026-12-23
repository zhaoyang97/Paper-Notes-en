---
title: >-
  [Paper Note] InFi-Check: Interpretable and Fine-Grained Fact-Checking of LLMs on Grounding Documents
description: >-
  [EMNLP 2026][LLM (Other)][Fact-Checking] Controlled data synthesis pipeline generating fine-grained hallucination data with evidence, justifications, and corrections, enabling InFi-Checker to outperform frontier LLMs by 27.65% in balanced accuracy.
tags:
  - EMNLP 2026
  - LLM (Other)
  - Fact-Checking
  - Hallucination Detection
  - Interpretability
date: 2026-11-10
content_hash: f66728cd53f626da
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_nlp/infi_check_interpretable_and_fine_grained_fact_checking_of_llms_on_grounding_doc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_nlp/infi_check_interpretable_and_fine_grained_fact_checking_of_llms_on_grounding_doc/) for clean math rendering, diagrams, and cross-venue search.

# InFi-Check: Interpretable and Fine-Grained Fact-Checking of LLMs on Grounding Documents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1136/)  
**Code**: [https://github.com/Phosphor-Bai/InFi-Check](https://github.com/Phosphor-Bai/InFi-Check)  
**Area**: LLM (Other)  
**Keywords**: Fact-Checking, LLM Hallucination, Fine-Grained Error Classification, Interpretable Diagnostics, Synthetic Data Pipeline  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_nlp/infi_check_interpretable_and_fine_grained_fact_checking_of_llms_on_grounding_doc/](https://en.papernotes.org/EMNLP2026/llm_nlp/infi_check_interpretable_and_fine_grained_fact_checking_of_llms_on_grounding_doc/)  

## TL;DR
InFi-Check introduces a controlled synthesis pipeline and a structured diagnostic framework that unifies sentence-level evidence extraction, 6 fine-grained error categories, natural language justifications, and direct corrections, training the InFi-Checker model to surpass frontier LLMs by 27.65% in balanced accuracy.

## Background & Motivation
Recent advances in large language models (LLMs) have fundamentally transformed human-computer interaction and automated knowledge synthesis, yet their persistent tendency to generate hallucinations severely undermines system reliability and practical deployment in high-stakes domains. To evaluate and mitigate these risks, fact-checking against reliable grounding documents has emerged as a critical safeguard, with prior research exploring entailment-based NLI, question-answering consistency, and atomic-fact verification. However, the vast majority of existing fact-checking frameworks (such as MiniCheck, AlignScore, and FactCG) formulate the task as an oversimplified binary classification problem, merely predicting whether an entire generated response is factual or hallucinated.

This binary abstraction suffers from two critical, structural limitations. First, it completely lacks interpretability: existing models output a single scalar score or binary label without localizing the erroneous sentence, pointing to supporting evidence in the grounding document, or providing a justification of why the claim is false and how to correct it. In real-world applications, this opaque black-box judgment offers no actionable feedback for hallucination root-cause analysis or targeted post-hoc correction. Second, it discards fine-grained error distinctions: hallucinations are fundamentally heterogeneous, spanning semantic-level proposition distortions (such as predicate swaps or entity fabrications), discourse-level relationship collapses (such as pronoun coreference errors or inverted causal links), and extrinsic additions of ungrounded information. Collapsing these distinct linguistic phenomena into a monolithic "hallucination" label prevents developers from deploying specialized error-mitigation policies.

Addressing these bottlenecks through manual annotation is economically prohibitive and prone to severe human subjectivity and low inter-annotator agreement across nuanced categories. The core tension lies in developing an automated, controllable methodology that produces dense, linguistically grounded supervisory signals across all error categories. **Core idea: develop a chain-of-thought guided controlled data synthesis pipeline that leverages 9 perturbation strategies across semantic, discourse, and extrinsic linguistic levels to produce large-scale grounded claims accompanied by supporting evidence, 6 fine-grained error types, causal justifications, and direct corrections, and train an end-to-end structured diagnostic model InFi-Checker.**

## Method

### Overall Architecture
The InFi-Check framework integrates a five-stage controlled data synthesis pipeline with an end-to-end structured fact-checking model, InFi-Checker. The synthesis pipeline begins with source documents, extracting grounded claims and corresponding evidence sentences without relying on pre-existing noisy summaries. Next, it establishes a linguistically motivated fine-grained error typology spanning semantic, discourse, and extrinsic domains, utilizing advanced LLMs via structured chain-of-thought (CoT) to inject targeted hallucinations into grounded claims. The resulting perturbed claims, evidence sentences, error labels, justifications, and corrections are aggregated into a sentence-by-sentence structured format, forming the training set InFi-Check-TR (15,660 samples) and the human-curated benchmark InFi-Check-FG (519 instances). Finally, InFi-Checker is fine-tuned to parse arbitrary document-claim pairs and generate complete sentence-level diagnostic dictionaries.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Document<br/>Source Text Input"] --> B["Stage 1 & 2: Grounded Claim & Evidence Extraction<br/>Extract-and-Rewrite Pipeline"]
    B --> C["Stage 3: Error Typology & Chain-of-Thought Design<br/>9 Linguistic Perturbation Strategies"]
    C --> D["Stage 4: Controlled Hallucinated Claim Construction<br/>Targeted Error Injection"]
    D --> E["Stage 5: Interpretable Diagnostic Output Synthesis<br/>Structured Sentence-Level Format"]
    E --> F["InFi-Checker SFT Training<br/>Llama-3.1-8B & Qwen3-8B Backbones"]
    F --> G["Sentence-Level Structured Fact-Checking<br/>Evidence + Label + Justification + Correction"]
```

### Key Designs

**1. Grounded Claim Generation and Evidence Extraction: Eliminating pre-existing summary noise and grounding drift**
To address the pervasive issue where public summary datasets (such as TL;DR or extractive news corpora) contain unfaithful content or lack strict document grounding, InFi-Check constructs grounded claims directly from source documents (BBC News and DetNet Wikipedia). LLMs (GPT-4o and DeepSeek-R1) generate concise claims subject to strict length constraints $[100, \min(\text{doc\_len}/3 + 10, 200)]$ words. For each generated claim sentence, supporting sentences in the source document are explicitly extracted. A multi-LLM consensus voting mechanism (involving Claude-3.7-Sonnet, Qwen-2.5, and Gemini) verifies whether the claim is fully entailed by the extracted evidence. If support is incomplete, an iterative rewriting model revises the sentence until full grounding is achieved, guaranteeing that original base claims are 100% factual and traceable.

**2. Fine-Grained Error Typology and CoT-Controlled Construction: Comprehensive linguistic coverage without label leakage**
Grounded in Fillmore's Frame Semantics and Brown & Yule's Discourse Analysis, InFi-Check establishes a taxonomy covering 6 fine-grained error categories via 9 distinct construction strategies: Semantic-level errors comprise Predicate Errors (PredE, via relation swapping and converting speculative predictions to factual statements), Entity Errors (EntE, via entity swapping and phrase over-compression), and Circumstance Errors (CircE, via temporal, spatial, or numerical perturbations); Discourse-level errors comprise Co-reference Errors (CorefE, via cross-sentence pronoun swaps and conflated sentence merging) and Discourse Link Errors (LinkE, via reversing temporal or causal logical connections); Extrinsic errors comprise Out-of-Article additions (OutE, injecting plausible but unsupported external facts). Rather than unconstrained text editing, the LLM follows an explicit chain-of-thought: identifying target source components, performing the designated perturbation, and articulating a detailed causal justification. This ensures flawless alignment between injected distortions and fine-grained labels.

**3. Interpretable Sentence-Level Diagnostic Output Synthesis: Unifying evidence, error categorization, justification, and correction**
To transform fact-checking from opaque categorization into actionable error diagnosis, the framework formats the target output into an explicit list of structured JSON dictionaries parsed sentence by sentence. Each dictionary entry binds five core diagnostic keys: the evaluated claim sentence (`summary sentence`), the exact retrieved source sentences (`related sentence(s) from the document`), a binary support indicator (`supported or not`), a detailed analytical justification (`reason`, containing the error location, causal explanation, and direct correction), and the 7-class label (`error type`, selecting among the 6 error classes or `No Error`). This structure forces the model to ground every judgment in extracted textual evidence, preventing superficial keyword guessing and ensuring full transparency for downstream revision.

### Loss & Training
InFi-Checker is implemented using Llama-3.1-8B-Instruct and Qwen3-8B backbones, fine-tuned on the synthetic InFi-Check-TR dataset (15,660 instances generated from 1,263 documents, including 3,489 error-free samples) via supervised fine-tuning (SFT). The optimization objective is standard token-level auto-regressive cross-entropy loss:
$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{|Y|} \log P_{\theta}(y_t \mid X, y_{<t})$$
where input $X$ contains the concatenated grounding document and candidate claim, and target $Y$ is the formatted JSON sequence of sentence-level diagnostic dictionaries. The models are trained for 3 epochs using the Adam optimizer with a batch size of 32. The learning rate follows a cosine decay schedule from $1\times 10^{-5}$ down to $1\times 10^{-6}$ with a 10% linear warm-up phase. For InFi-Checker-Qwen, standard generation without hidden reasoning tokens ("no-think" mode) is employed to preserve strict compliance with the target structured schema.

## Key Experimental Results

### Main Results
On the manually curated InFi-Check-FG benchmark (519 instances across news and encyclopedia domains), models are evaluated using balanced accuracy (BAcc, the unweighted mean across all 7 categories). InFi-Checker achieves substantial performance gains over all baselines, resolving the near-total blindness of closed-source frontier LLMs on discourse-level errors (CorefE and LinkE).

| Model | PredE | EntE | CircE | CorefE | LinkE | OutE | NoE | BAcc (Avg) |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct (0-shot) | 18.82 | 9.52 | 31.03 | 3.13 | 0.00 | 0.00 | 61.11 | 17.66 |
| Qwen3-8B (1-shot) | 76.47 | 52.38 | 24.14 | 70.31 | 0.00 | 50.00 | 80.16 | 50.49 |
| Claude-3.7-Sonnet (0-shot) | 70.59 | 66.67 | 34.48 | 37.50 | 26.67 | 81.58 | 53.97 | 53.07 |
| DeepSeek-V3.2-NoThink (1-shot) | 75.29 | 71.43 | 55.17 | 15.62 | 13.33 | 89.47 | 94.05 | 59.19 |
| GPT-4o (1-shot) | 84.71 | 61.90 | 44.83 | 75.00 | 0.00 | 94.74 | 91.67 | 64.69 |
| GPT-4.1 (1-shot) | 85.88 | 76.19 | 41.38 | 56.25 | 3.33 | 68.42 | 80.95 | 58.91 |
| GPT-5 (0-shot) | 63.53 | 57.14 | 62.07 | 42.19 | 16.67 | 60.53 | 41.27 | 49.06 |
| o3 (1-shot) | 81.18 | 57.14 | 58.62 | 56.25 | 3.33 | 81.58 | 87.30 | 60.77 |
| **InFi-Checker-Llama (Ours)** | **95.29** | 90.48 | 79.31 | 95.31 | 86.67 | **100.00** | 89.29 | 90.91 |
| **InFi-Checker-Qwen (Ours)** | 93.51 | **91.67** | **87.50** | **100.00** | **88.89** | 96.77 | 88.01 | **92.34** |

Out-of-distribution (OOD) generalization Macro-F1 (%) on six established binary fact-checking benchmarks:

| Model Category | Model Name | ClaimVerify | ExpertQA | Factcheck-Bench | REVEAL | MediaSum | MeetingBank | Average Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Open-Source | Llama-3.1-8B-Instruct | 63.6 | 49.8 | 69.8 | 78.2 | 50.8 | 62.3 | 62.4 |
| Open-Source | Qwen3-8B | 66.1 | 55.6 | 78.4 | 83.2 | 77.7 | 74.2 | 72.5 |
| Frontier API | Claude-3.7-Sonnet | 83.7 | 74.4 | 86.9 | 88.0 | 85.4 | 84.0 | 83.7 |
| Frontier API | DeepSeek-V3.2-NoThink | 75.4 | 74.4 | 87.9 | 91.0 | 65.5 | 82.9 | 79.5 |
| Frontier API | GPT-4o | 78.3 | 68.3 | 86.0 | 86.9 | 71.5 | 76.9 | 78.0 |
| Frontier API | GPT-4.1 | 81.6 | 80.3 | 91.3 | 93.2 | 75.9 | 86.3 | 84.8 |
| Frontier API | GPT-5 | 87.7 | 75.9 | 90.4 | 93.7 | 80.2 | 87.6 | **85.9** |
| Frontier API | o3 | 83.3 | 79.6 | 86.9 | 92.2 | 82.9 | 83.8 | 84.8 |
| Specialized Binary | AlignScore-large | 79.8 | 75.0 | 83.7 | 92.2 | 75.8 | 76.5 | 80.5 |
| Specialized Binary | FactCG | 76.2 | 75.3 | 89.0 | 90.0 | 79.1 | 71.9 | 80.3 |
| Specialized Binary | MiniCheck | 85.6 | 72.9 | 86.8 | 91.0 | 74.3 | 77.8 | 81.4 |
| **Ours** | **InFi-Checker-Llama** | 75.9 | 78.3 | 83.7 | 87.7 | 73.5 | 65.8 | 77.5 |
| **Ours** | **InFi-Checker-Qwen** | **89.6** | 75.7 | 88.0 | 90.0 | 80.4 | 78.5 | 83.7 |

### Ablation Study
Ablation of key output components on InFi-Checker-Llama evaluated on InFi-Check-FG, where $J$ denotes Justification and Correction, $E$ denotes extracted Evidence sentences, and $S$ denotes Sentence-by-sentence structured claim analysis:

| Configuration / Variant | Justification + Correction (J) | Evidence (E) | Sentence-by-Sentence (S) | BAcc (%) | Delta |
|---|:---:|:---:|:---:|:---:|:---:|
| **Full Model (JES)** | **✓** | **✓** | **✓** | **90.91** | Baseline |
| w/o Justification & Correction (ES) | - | ✓ | ✓ | 75.02 | -15.89 |
| w/o Evidence Sentences (JS) | ✓ | - | ✓ | 69.85 | -21.06 |
| w/o Sentence-Level Analysis (JE) | ✓ | ✓ | - | 61.17 | -29.74 |
| Justification only (J) | ✓ | - | - | 36.95 | -53.96 |
| Evidence only (E) | - | ✓ | - | 53.76 | -37.15 |
| Sentence-level only (S) | - | - | ✓ | 30.02 | -60.89 |
| Raw prediction (No structure) | - | - | - | 20.59 | -70.32 |

Independent decomposition of the $J$ reasoning component (preserving $E$ and $S$):
- Full Justification + Correction: **90.91%**
- Justification only: **86.30%** (-4.61)
- Correction only: **83.17%** (-7.74)
- No interpretable reasoning: **75.02%** (-15.89)

### Key Findings
1. **Frontier LLMs exhibit systematic failure on discourse-level hallucinations**: Even state-of-the-art models struggle significantly with cross-sentence discourse inconsistencies. In 1-shot evaluations on InFi-Check-FG, GPT-4o scores 0.00% on Discourse Link Errors (LinkE) and o3 scores only 3.33%. In contrast, InFi-Checker scores 86.67%~88.89%, demonstrating that explicit training on reversed causal and temporal links across sentences is essential for multi-sentence hallucination detection.
2. **Fine-grained supervision strongly transfers to binary fact-checking**: In binary-collapsed evaluations across six OOD benchmarks, InFi-Checker-Qwen reaches an average Macro-F1 of 83.7%, outperforming the binary-specialized SOTA MiniCheck (81.4%) and AlignScore (80.5%), and approaching GPT-4.1 (84.8%). A controlled ablation training InFi-Check-Qwen-Binary on the same corpus with collapsed binary labels achieves only 72.0% on FRANK and 70.9% on ClaimVerify, verifying that learning typed error boundaries enriches the internal representation of factuality.
3. **Structured sentence-level parsing prevents spurious label guessing**: The ablation shows that removing sentence-by-sentence analysis ($S$) causes the largest single drop in BAcc (-29.74%), followed by removing evidence retrieval ($E$, -21.06%). In strict accuracy evaluation (demanding exact error-type and sentence-index matching), InFi-Checker achieves a high Sentence Alignment Ratio (SAR) of 94.02%~94.92%. An independent LLM-as-Judge audit via Gemini-3-pro-preview confirms that InFi-Checker's evidence error rate is only 4.73% and correction error rate is 0.93%.

## Highlights & Insights
- **Inverse synthetic generation guarantees gold-standard fidelity**: Prior synthetic datasets often perturb arbitrary sentences with heuristic substitutions, causing label noise and broken syntax. InFi-Check enforces full initial grounding followed by CoT-guided error injection, achieving 95% inter-annotator agreement on hallucination validity in human evaluation.
- **Fine-grained training acts as an inductive regularizer**: Counter-intuitively, optimizing for 7-class fine-grained categorization does not dilute binary discriminative power; instead, learning why and how a statement deviates from source facts establishes a substantially more robust decision boundary for generalized fact-checking.
- **Superior cost and latency efficiency**: Evaluating the complete InFi-Check-FG benchmark costs only $3.9 for InFi-Checker-Llama and $4.4 for InFi-Checker-Qwen (at $0.8/GPU-hour), compared to $12.4 for o3 and $23.9 for GPT-5. Per-instance latency is 34-38 seconds for 8B models versus ~50 seconds for frontier commercial APIs.

## Limitations & Future Work
- **Handling multi-label compound errors within a single sentence**: The current framework assumes each claim sentence contains at most one dominant hallucination type. In real-world generations, a sentence might simultaneously distort a named entity and invert a temporal relationship. Currently, this requires iterative multi-pass editing, but future work could model multi-label co-occurrence directly.
- **Over-sensitivity to legitimate semantic compression**: Qualitative false-positive analysis shows that InFi-Checker occasionally flags valid hierarchical summarization (e.g., condensing an exhaustive list of artifacts into a representative category) as an Entity or Circumstance Error. Disentangling acceptable abstraction from factual distortion remains an open challenge.
- **Context truncation under long outputs**: Under the 4096-token training window, approximately 2.5% to 3.3% of long instances encounter output truncation, leading to JSON parsing failures. Extending training to wider context windows (e.g., 32k tokens) in production deployments can mitigate this issue.

## Related Work & Insights
- **vs MiniCheck (Tang et al., 2024a)**: MiniCheck synthesizes training data for fast binary fact-checking using lightweight models. InFi-Checker surpasses MiniCheck in binary Macro-F1 (83.7% vs 81.4%) while extending capabilities to sentence-level evidence extraction, 6 fine-grained error classifications, and actionable natural language corrections.
- **vs FRANK Benchmark (Pagnoni et al., 2021)**: FRANK introduced a foundational error taxonomy for summarization based on human annotations across CNN/DM and XSum. InFi-Check operationalizes this linguistics-driven taxonomy into a fully automated, scalable synthetic pipeline, scaling training data to 15.6k instances with end-to-end diagnostic generation.
- **vs FactCG (Lei et al., 2025) & ClearCheck (Seo et al., 2025)**: While FactCG uses graph-based multi-hop synthesis and ClearCheck employs multi-task reasoning, both remain restricted to binary classification outputs. InFi-Checker proves that structured generative diagnosis (jointly predicting evidence, labels, explanations, and revisions) provides superior cross-domain generalization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Pioneers an interpretable and fine-grained fact-checking pipeline for document-grounded LLMs, converting black-box binary classification into multi-slot structured diagnosis)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Comprehensive evaluation covering the 519-instance InFi-Check-FG benchmark, 6 OOD binary datasets, SAR alignment metrics, Wilson confidence intervals, and generator-isolated testing on InFi-Check-DS)
- Writing Quality: ⭐⭐⭐⭐⭐ (Extremely well-structured, mathematically and linguistically grounded, featuring rigorous error analyses and exhaustive prompts in the appendix)
- Value: ⭐⭐⭐⭐⭐ (Provides an immediate drop-in, cost-effective 8B fact-checking model and diagnostic tool for RAG systems, hallucination mitigation, and alignment data filtering)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] Advancing Fact-Checking for Large Language Models via Argumentative Reasoning](advancing_fact_checking_for_large_language_models_via_argumentative_reasoni.md)
- [\[ICLR 2026\] Fine-Grained Activation Steering: Steering Less, Achieving More](../../ICLR2026/llm_nlp/fine-grained_activation_steering_steering_less_achieving_more.md)
- [\[ACL 2025\] ChartLens: Fine-Grained Visual Attribution in Charts](../../ACL2025/llm_nlp/chartlens_fine-grained_visual_attribution_in_charts.md)

</div>

<!-- RELATED:END -->
