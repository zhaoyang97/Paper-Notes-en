---
title: >-
  [Paper Note] The Curious Case of Factual (Mis)Alignment between LLMs’ Short- and Long-Form Answers
description: >-
  [EMNLP 2026][LLM (Other)][Factual consistency] Introduces the SLAQ benchmark across 16 LLMs to uncover systematic factual inconsistencies between isolated short queries and integrated long-form answers, revealing negative-dominated raw alignment, momentum dynamics, and demonstrating that attention head rank correlation predicts factual alignment with 80% accuracy.
tags:
  - "EMNLP 2026"
  - "LLM (Other)"
  - "Factual consistency"
  - "Hallucination"
  - "Mechanistic interpretability"
date: 2026-11-09
content_hash: 12e21b02baa27be7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_nlp/the_curious_case_of_factual_mis_alignment_between_llms_short_and_long_form_answers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_nlp/the_curious_case_of_factual_mis_alignment_between_llms_short_and_long_form_answers/) for clean math rendering, diagrams, and cross-venue search.

# The Curious Case of Factual (Mis)Alignment between LLMs’ Short- and Long-Form Answers

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.143/)  
**Code**: [https://github.com/WorldHellow/SLAQ](https://github.com/WorldHellow/SLAQ)  
**Area**: LLM (Other)  
**Keywords**: Factual consistency, Short- and long-form QA, Knowledge retrieval failure, Momentum dynamics, Mechanistic interpretability  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_nlp/the_curious_case_of_factual_mis_alignment_between_llms_short_and_long_form_answers/](https://en.papernotes.org/EMNLP2026/llm_nlp/the_curious_case_of_factual_mis_alignment_between_llms_short_and_long_form_answers/)  

## TL;DR
This paper investigates the factual consistency breakdown in large language models when answering identical factual queries in isolation versus embedded within complex long-form prompts, introducing the SLAQ benchmark across 16 models to reveal that high raw alignment is largely dominated by shared incorrect answers, while establishing that circuit similarity—specifically attention head rank correlation—can predict behavioral factual alignment with 80% accuracy (ROC-AUC 0.85).

## Background & Motivation
Large language models are increasingly deployed as versatile assistants for open-domain information gathering, academic research, healthcare question answering, and education. Despite their remarkable generation fluency, their practical reliability remains compromised by frequent hallucinations and the generation of factually unsubstantiated statements. Earlier evaluations of factual recall predominantly relied on closed-domain question-answering benchmarks such as SQuAD, TriviaQA, and Natural Questions. As models saturated these tasks, the evaluation landscape shifted toward open-domain single-factoid benchmarks like TruthfulQA and SimpleQA, alongside long-form generation metrics like FActScore and LongFact. However, current evaluation protocols assess factual precision across short and long forms in isolation, silently operating under the unvalidated assumption that solid factual knowledge demonstrated in concise, single-question queries seamlessly carries over to complex information synthesis.

This methodological bifurcation introduces a fundamental tension in real-world deployment. In everyday human-AI interactions, user requests vary widely in compositional complexity: an LLM might be asked a standalone factoid query such as "When was Einstein born?", or that exact inquiry might be interwoven into a multi-faceted prompt requiring an integrated overview of Einstein's early life, academic milestones, and historical context. When a model provides an accurate date in isolation but hallucinates an inconsistent date in the complex query, traditional benchmarks cannot disentangle whether the error stems from an inherent parameter knowledge deficit (the model does not know the fact at all) or an attention retrieval failure triggered by context competition. Existing frameworks fail to measure factual consistency across varying query complexity under strictly controlled conditions.

To address this critical blind spot, the authors design a paired, topic-grounded evaluation pipeline that holds factual content constant while varying query complexity. Across 600 curated Wikipedia topics spanning 15 domains, the framework establishes controlled pairs of isolated short questions alongside unified long-form prompts covering the exact same five atomic facts. **Core idea: construct the SLAQ controlled evaluation framework to systematically measure factual consistency across query complexity, unmask the prevalence of shared incorrect answers and sequence-level momentum dynamics, and mechanistically prove via zero-ablation that behavioral factual alignment is driven by internal circuit overlap that can directly predict answer consistency.**

## Method

### Overall Architecture
The SLAQ evaluation and analysis framework standardizes the investigation of factual consistency across varying prompt complexity through a four-stage experimental pipeline. The framework ingests 600 comprehensive Wikipedia articles across 15 diverse topical categories, balanced between high-view and low-view pages to control for parametric pre-training popularity. In the benchmark construction stage, five atomic, unambiguous factual questions alongside a single comprehensive long question naturally synthesizing all five facts are generated and human-verified. In the behavioral evaluation stage, 16 open-weight LLMs independently generate short-form answers under single-sentence constraints and long-form synthesized answers. A state-of-the-art LLM judge evaluates factual correctness against ground truth references, yielding short accuracy, long accuracy, raw alignment, and signed alignment metrics while monitoring auto-regressive error propagation. In the mechanistic investigation stage, 768 GPU hours of zero-ablation across 6 models isolate the minimal component subnets required to recover 90% of output logits for multi-token answer spans, mapped via Earth Mover's Distance. Finally, the resulting mechanistic overlap metrics feed into a logistic regression classifier to predict answer alignment from internal activations alone.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Curated Wikipedia Corpus<br/>15 categories, 600 topics, 3000 facts"] --> D1["Controlled Short-Long Formulation"]
    D1 --> D2["Signed Alignment & Momentum Decomposition"]
    D2 --> D3["Zero-Ablation Minimal Circuits via EMD"]
    D3 --> D4["Circuit Similarity Predictive Classifier"]
    D4 --> Out["Output: Factual Consistency Diagnosis<br/>& Internal Circuit Predictability"]
```

### Key Designs

**1. Controlled Short-Long Formulation: Disentangling Knowledge Deficits from Retrieval Failures**

Prior hallucination benchmarks examine short and long formats independently, confounding parametric ignorance with generation failure. This design utilizes OpenAI o3-mini-high under strict prompt constraints, combined with comprehensive manual validation (filtering out only 2.14% flawed items), to synthesize strictly grounded query pairs. For each Wikipedia topic $t$, five non-overlapping, self-contained atomic facts $\{f_1, \dots, f_5\}$ are extracted to form standalone short questions $q_k$ requiring concise answers under 10 words, paired with a unified long question $Q_{\text{long}}$ that explicitly requests all five pieces of information. Tested models generate greedy responses for all five short queries independently and one comprehensive response for the long query, randomizing the internal sub-question order across five permutations to cancel positional bias. Gemini-2.5-Flash acts as an objective semantic judge (demonstrating 92–94% human agreement), producing binary correctness indicators $S_k, L_k \in \{0, 1\}$. This controlled setup cleanly categorizes model states into genuine knowledge gaps ($S_k=0, L_k=0$), context-induced retrieval failures ($S_k=1, L_k=0$), and anomalous long-form recall ($S_k=0, L_k=1$).

**2. Signed Alignment & Momentum Decomposition: Unmasking Negative Alignment and Error Cascades**

Standard alignment measures simply calculate the proportion of identical correctness labels between short and long answers, $\text{Align} = \frac{1}{N}\sum_{k=1}^N \mathbb{I}\{S_k = L_k\}$, which inflates consistency scores when a model systematically fails on both. To differentiate reliable factual mastery from consistent ignorance, this work introduces the Signed Alignment metric:

$$Align_\pm = \frac{1}{N}\sum_{k=1}^N A_k, \quad A_k = \begin{cases} +1, & \text{if } S_k = L_k = 1 \\ -1, & \text{if } S_k = L_k = 0 \\ 0, & \text{if } S_k \neq L_k \end{cases}$$

When an LLM achieves a seemingly impressive raw alignment of 75% alongside a negative signed alignment (e.g., -0.30), the decomposition mathematically demonstrates that consistency is driven by persistent factual errors across prompt formats rather than successful knowledge transfer. Furthermore, to explain why long-form accuracy consistently lags behind short-form accuracy, the authors formulate a sequential momentum dynamics model tracking sub-fact generation slots $i \in \{2, \dots, 5\}$. By conditioning slot accuracy on preceding runs of consecutive correct answers (Trailing 1-streak) versus incorrect answers (Trailing 0-streak), the design reveals that correct answers produce positive momentum—boosting subsequent fact accuracy from a 30% baseline up to 57% (+7% per step)—whereas errors cascade negatively, plunging accuracy down to 24%. By stratifying topics by short-form knowledge scores, the authors prove that this momentum gap (+2.8 to +7.8 percentage points) operates independently of underlying topic familiarity.

**3. Zero-Ablation Minimal Circuits via EMD: Multi-Token Neural Localization Across Variable Spans**

Mechanistic interpretability historically focused on single-token factual predictions, failing to analyze natural multi-token phrases in realistic free-form generation. To address this gap, the authors perform 768 GPU hours of zero-ablation across six models using the NNsight library on NVIDIA H100 hardware. For every token $t$ in an answer and each model component $c$ (attention heads and MLP layers), causal importance is quantified by measuring the normalized logit reduction when the component's output is zeroed:

$$\text{importance}(c, t) = \frac{|\text{logit}_{\text{base}}^t - \text{logit}_{\text{ablated}}^t|}{|\text{logit}_{\text{base}}^t|}$$

A greedy selection algorithm ranks components by importance and iteratively includes them until 90% of the baseline logit is restored, constructing the minimal faithful circuit $C_t$. To compare component sets across variable-length, non-isomorphic short answer spans $\{s_i\}$ and long answer spans $\{l_j\}$ (e.g., "Paris" versus "the capital city Paris"), the authors formulate cross-span comparison as an optimal transport problem via Earth Mover's Distance (EMD):

$$\pi^* = \arg\max_\pi \sum_{i,j} \pi_{ij} M_{ij}, \quad \text{sim}(k) = \sum_{i,j} \pi_{ij}^* M_{ij}$$

The pairwise token similarity matrix $M_{ij}$ integrates set overlap metrics (Containment and IoU) alongside Pearson linear correlations and Spearman rank correlations across all attention heads and MLPs. This formulation provides a rigorous mathematical bridge mapping token-level internal mechanisms to fact-level consistency.

**4. Circuit Similarity Predictive Classifier: Unsupervised Factual Consistency Diagnosis via Attention Ranks**

Having established that aligned facts activate significantly more overlapping model components than misaligned facts, the authors operationalize these circuit patterns into a predictive diagnostic probe. Across 360 balanced fact pairs (180 aligned, 180 misaligned) evaluated on six diverse LLMs, a regularized logistic regression classifier is trained using 5-fold cross-validation solely on the six EMD-aggregated mechanistic similarity metrics. This approach assesses whether internal pathway overlap can predict behavioral factual alignment without access to reference ground truth. The model achieves an overall accuracy of 80% with an ROC-AUC of 0.85. Analyzing the learned regression coefficients uncovers the computational hierarchy governing factual alignment: Spearman Attention rank correlation emerges as the single dominant predictor with a massive regression coefficient of 1.53—over four times larger than the second most influential metric (Containment at 0.38). This demonstrates that the preservation of relative attention head priority is the primary neural determinant of whether factual knowledge is retrieved consistently across differing prompt complexities.

### A Worked Example
Consider an evaluation instance based on the Wikipedia article for "The Punic Wars":
1. **Query Generation and Short Evaluation**: The topic yields five standalone short questions. ShortQ1 asks: "When did the First Punic War occur?", with ground truth "264 to 241 BCE". An evaluated model answers in isolation: "It took place from 264 to 241 BCE." The LLM judge scores this as correct ($S_1 = 1$).
2. **Long Synthesis and Retrieval Breakdown**: The corresponding composite query requests a coherent narrative addressing the First Punic War's dates, total war duration (43 years), participating combatants (Rome and Carthage), the famed general (Hannibal Barca), and his passage over Italy (war elephants). In the generated long answer, the model writes: "...the First Punic War occurred between 264 and 243 BCE...", incorrectly altering the end year due to interference from the multi-fact context. The judge assigns $L_1 = 0$. Because $S_1 \neq L_1$, this fact is flagged as misaligned.
3. **Zero-Ablation and Circuit Divergence**: During ablation on the answer token "241" versus "243", the minimal set of attention heads identified in the short query exhibits severe divergence from those activated during the long generation. While early MLP layers retain high Pearson correlation ($>0.88$), the attention head ranking shifts dramatically due to competing KV-cache activations from neighboring facts, dropping the Spearman Attention rank correlation from the aligned baseline average of 0.73 down to 0.45, and pulling node IoU down to 0.19.
4. **Predictive Classification**: Feeding the EMD-aggregated feature vector into the trained logistic regression model yields an alignment probability below 0.25, accurately diagnosing the occurrence of factual misalignment based purely on internal activation states.

### Loss & Training
All evaluated LLMs are executed in inference mode with greedy decoding (temperature = 0) on NVIDIA H100 (80GB) GPUs via the Hugging Face API, logging deterministic outputs across 192 total generation GPU hours. The mechanistic zero-ablation experiments are conducted using the NNsight library across 768 GPU hours. Greedy circuit extraction sets a 90% logit recovery threshold, achieving 100% token reconstruction accuracy. Pairwise token transportation plans are computed using standard linear programming solvers for Earth Mover's Distance. The downstream logistic regression model applies standard $L_2$ regularization with stratified 5-fold cross-validation on normalized feature matrices.

## Key Experimental Results

### Main Results

The table below presents the factual correctness and alignment benchmarks across 16 open-source language models spanning 1B to 12B parameters evaluated on the 600 topics (3,000 facts) of SLAQ:

| Model Architecture | Params | Short Acc $F_S$ (%) | Long Acc $F_L$ (%) | Raw Align (%) | Signed Align $Align_\pm$ |
|---|---|---|---|---|---|
| Gemma-3-1B | 1B | 24 | 25 | 77 | -0.51 |
| Gemma-2-2B | 2B | 49 | 42 | 76 | -0.22 |
| Gemma-3-4B | 4B | 52 | 47 | 76 | -0.19 |
| Gemma-2-9B | 9B | 50 | 46 | 76 | -0.27 |
| Gemma-3-12B | 12B | 53 | 46 | 74 | -0.27 |
| Llama-3.2-1B | 1B | 25 | 26 | 78 | -0.49 |
| Llama-3.2-3B | 3B | 47 | 41 | 77 | -0.26 |
| Llama-3.1-8B | 8B | 50 | 45 | 74 | -0.28 |
| Qwen-2.5-1.5B | 1.5B | 37 | 34 | 75 | -0.34 |
| Qwen-3-1.7B | 1.7B | 37 | 33 | 75 | -0.31 |
| Qwen-2.5-3B | 3B | 45 | 39 | 75 | -0.13 |
| Qwen-3-1.7B-Reasoning | 1.7B | 36 | 32 | 75 | -0.01 |
| Qwen-3-4B | 4B | 37 | 35 | 75 | -0.06 |
| Qwen-2.5-7B | 7B | 47 | 42 | 73 | -0.08 |
| Qwen-3-8B | 8B | 45 | 39 | 75 | -0.05 |
| Qwen-3-8B-Reasoning | 8B | 39 | 38 | 75 | -0.02 |

Factual performance and consistency categorized by coarse factoid target types:

| Factoid Classification | Fact Count $N$ | Short Acc $F_S$ (%) | Long Acc $F_L$ (%) | Raw Align (%) | Signed Align $Align_\pm$ |
|---|---|---|---|---|---|
| Entity-based Factoids | 1,071 | 29.87 | 28.61 | 80.03 | -0.42 |
| Non-entity Factoids | 1,929 | 45.00 | 41.89 | 73.33 | -0.13 |
| Total Dataset Average | 3,000 | 37.44 | 35.25 | 76.68 | -0.27 |

### Ablation Study

**1. Circuit Similarity Metrics and Predictive Diagnostic Performance**

Across 360 balanced short-long fact pairs (180 aligned, 180 misaligned) evaluated across six LLMs, the table below highlights the internal mechanistic overlap and individual predictive efficacy:

| Circuit Similarity Metric | Aligned Mean | Misaligned Mean | Relative Gap / Signif. | Feature ROC-AUC | Feature Accuracy | Logistic Coeff |
|---|---|---|---|---|---|---|
| Node Intersection-over-Union (IoU) | 0.309 | 0.261 | +18.4% ($p < 0.001$) | 0.70 | 0.66 | +0.05 |
| Node Containment | 0.552 | 0.493 | +12.0% ($p < 0.001$) | 0.73 | 0.71 | +0.38 |
| Spearman Rank Corr (MLP) | 0.796 | 0.686 | +16.0% ($p < 0.001$) | 0.71 | 0.63 | -0.01 |
| Spearman Rank Corr (Attention) | 0.731 | 0.601 | +21.6% ($p < 0.001$) | 0.86 | 0.79 | +1.53 |
| Pearson Linear Corr (MLP) | 0.918 | 0.889 | +3.3% ($p < 0.001$) | 0.78 | 0.58 | -0.33 |
| Pearson Linear Corr (Attention) | 0.748 | 0.655 | +14.2% ($p < 0.001$) | 0.77 | 0.75 | +0.31 |
| **Combined Feature Model** | — | — | — | **0.85** | **0.80** | F1: 0.80 / Recall: 0.84 |

**2. Momentum Dynamics Controlled for Topic Knowledge Familiarity**

To confirm that momentum effects are not an artifact of topic familiarity, topics are stratified by the model's short-form baseline accuracy score (0/5 to 5/5):

| Baseline SF Score | Observation Count $n$ | Mean Acc (%) | After Pos Streak (%) | After Neg Streak (%) | Momentum Gap (pp) |
|---|---|---|---|---|---|
| 0/5 (Unfamiliar) | 12,268 | 10.2 | 17.3 | 9.5 | +7.8 |
| 1/5 | 17,404 | 16.6 | 24.6 | 19.6 | +5.0 |
| 2/5 | 18,160 | 34.7 | 35.8 | 33.0 | +2.9 |
| 3/5 | 14,752 | 46.4 | 49.5 | 44.3 | +5.2 |
| 4/5 | 9,504 | 61.0 | 61.4 | 58.6 | +2.8 |
| 5/5 (Highly Familiar) | 3,304 | 72.6 | 71.5 | 65.1 | +6.4 |

**3. Query Concatenation vs. Rephrasing Control Ablation**

To ensure that the performance drop in long queries is not caused by natural language rephrasing, the authors evaluate a control prompt that strictly concatenates the five short questions without alteration ($FL_{\text{concat}}$). The performance degradation persists: for Gemma-3-12B, short-form accuracy is 49%, standard long-form is 44%, and concatenated long-form is 41%. For Qwen-2.5-7B, short accuracy is 44%, standard long is 41%, and concatenated long is 39%. This establishes that multi-fact retrieval difficulty, rather than prompt phrasing, causes the accuracy deficit.

### Key Findings
- **High raw alignment masks systematic shared errors**: Across all tested model families and sizes, raw alignment hovers tightly between 73% and 78%, creating an illusion of high factual stability. However, signed alignment is negative across all models (-0.01 to -0.51), proving that consistency is predominantly driven by models failing on both query types rather than succeeding on both.
- **Asymmetric sequential error propagation**: Long-form answers exhibit strong auto-regressive momentum. Success reinforces success, raising subsequent factual accuracy by roughly 7% per consecutive correct fact (reaching 57% after four correct facts). Conversely, errors snowball, with consecutive mistakes reducing subsequent accuracy to 24%. Controlling for topic familiarity demonstrates that this momentum gap (+2.8 to +7.8 percentage points) is an intrinsic property of sequential generation.
- **Attention head ranking governs factual consistency**: Aligned facts exhibit significantly greater internal pathway overlap than misaligned facts ($p < 0.001$). Spearman Attention rank correlation serves as the single most diagnostic feature (AUC 0.86, regression weight 1.53), showing that maintaining relative attention head priority is far more critical for factual consistency than raw MLP activation magnitudes.

## Highlights & Insights
- **First systematic short-long factual alignment benchmark (SLAQ)**: Bridges the evaluation gap between isolated atomic QA and long-form generation, challenging the core assumption that factual competence on simple queries guarantees reliability in complex scenarios.
- **Signed alignment and momentum dynamics formulation**: Unmasks the misleading nature of raw consistency metrics by penalizing mutual incorrectness, while quantitatively capturing the Markovian self-reinforcement of hallucinations during long-form auto-regressive synthesis.
- **Extending mechanistic interpretability to multi-token generation**: Overcomes the single-token limitation of prior mechanistic work by combining zero-ablation with Earth Mover's Distance, enabling rigorous causal circuit comparison across variable-length free-form answers.
- **Actionable internal predictive probes**: Demonstrates that mechanistic metrics can act as an unsupervised diagnostic tool, predicting whether a model's answers will align across prompt complexities with 80% accuracy prior to external ground truth evaluation.

## Limitations & Future Work
- **Reliance on synthetic queries and English-only scope**: While rigorously verified through human auditing (identifying only 2.14% errors), SLAQ is generated using commercial LLMs and is currently restricted to English Wikipedia topics.
- **Zero-ablation versus counterfactual activation patching**: Due to the computational demands of multi-token generation across multiple models, the authors utilized zero-ablation rather than counterfactual patching, which could provide more fine-grained causal attributions if paired contrastive prompts were available.
- **Absence of active circuit steering or mitigation**: The study focuses on diagnostic benchmarking, momentum measurement, and offline prediction; developing real-time decoding interventions or representation steering to suppress negative momentum remains an open research avenue.

## Related Work & Insights
- **vs. Short-form QA benchmarks (TruthfulQA / SimpleQA)**: Traditional factoid benchmarks evaluate factual retrieval solely in isolation; this work proves that even when short-form queries succeed, embedding the exact same facts into complex queries induces retrieval failures in over 20% of cases.
- **vs. Long-form factuality benchmarks (FActScore / LongFact / UNCLE)**: While FActScore measures atomic precision and UNCLE explores uncertainty in long texts, SLAQ provides the first controlled framework directly pairing identical facts between short and long queries to isolate complexity-induced failure.
- **vs. Knowledge localization in Transformers (ROME / MEMIT / Yao et al.)**: Earlier mechanistic studies identified mid-layer MLPs as key-value stores for single-token factual associations; this study demonstrates that when transitioning from isolated to complex prompt contexts, attention head priority rankings (Spearman Attention) are far more predictive of retrieval breakdown than MLP activations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a highly timely and previously unaddressed dimension of LLM evaluation—factual consistency across query complexity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 16 models, 3,000 facts, 768 GPU hours of ablation, and exhaustive momentum controls.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured narrative that seamlessly connects macro-behavioral findings to micro-mechanistic causes.
- Value: ⭐⭐⭐⭐⭐ Challenges conventional LLM evaluation assumptions and provides an essential methodology for building trustworthy knowledge-seeking systems.
