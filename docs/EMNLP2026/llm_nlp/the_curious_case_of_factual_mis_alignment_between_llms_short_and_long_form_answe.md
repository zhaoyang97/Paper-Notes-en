---
title: >-
  [Paper Note] The Curious Case of Factual (Mis)Alignment between LLMs’ Short- and Long-Form Answers
description: >-
  [EMNLP 2026][LLM (Other)][Factual Consistency] Investigates factual alignment and momentum dynamics between LLMs' short- and long-form answers, predicting circuit overlap via mechanistic interpretability.
tags:
  - EMNLP 2026
  - LLM (Other)
  - Factual Consistency
  - Hallucination
  - Mechanistic Interpretability
date: 2026-11-08
content_hash: 3286e8cd17060410
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_nlp/the_curious_case_of_factual_mis_alignment_between_llms_short_and_long_form_answe/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_nlp/the_curious_case_of_factual_mis_alignment_between_llms_short_and_long_form_answe/) for clean math rendering, diagrams, and cross-venue search.

# The Curious Case of Factual (Mis)Alignment between LLMs’ Short- and Long-Form Answers

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.143/)  
**Code**: [https://github.com/WorldHellow/SLAQ](https://github.com/WorldHellow/SLAQ)  
**Area**: LLM (Other)  
**Keywords**: factual consistency, long-form question answering, momentum effect, mechanistic interpretability, zero-ablation  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_nlp/the_curious_case_of_factual_mis_alignment_between_llms_short_and_long_form_answe/](https://en.papernotes.org/EMNLP2026/llm_nlp/the_curious_case_of_factual_mis_alignment_between_llms_short_and_long_form_answe/)  

## TL;DR
This paper introduces the SLAQ benchmark to evaluate factual consistency in LLMs between isolated short questions and multi-fact long queries, discovering that high raw alignment is paradoxically driven by shared incorrect answers and compounding momentum dynamics, while mechanistic analysis demonstrates that attention head importance rank correlation reliably predicts answer alignment.

## Background & Motivation
As large language models (LLMs) are widely deployed across high-stakes open-domain applications ranging from educational tutoring to search assistants, their trustworthiness is severely constrained by their propensity to hallucinate. Prior factuality evaluations have largely evolved along two segregated tracks: single-factoid short-form benchmarks (such as TriviaQA, TruthfulQA, and SimpleQA) measuring atomic factual recall, and long-form benchmarks (such as FactScore and LongFact) evaluating unconstrained generation across Wikipedia biographies or open topics. However, current evaluation paradigms implicitly assume that reliable performance on isolated, simple factual queries naturally translates to faithfulness in more complex, real-world knowledge-seeking interactions.

This segregated evaluation practice obscures a fundamental inconsistency: whether an LLM will provide the same factual answer to an identical question when posed in isolation versus when embedded within a complex, multi-fact query. For example, a model can accurately provide Albert Einstein's birth date when asked directly, yet fail to supply the same date when the question is integrated into a multi-hop long-form prompt covering his life. While existing literature documents phenomena such as the "snowballing" of errors or "lost in the middle" positional biases, it fails to disentangle genuine knowledge gaps (where the model does not know the fact regardless of format) from retrieval and generation failures induced by query complexity (where the model answers the short query correctly but errs on the long query).

To resolve this limitation, this paper formalizes the problem of factual consistency over query complexity and introduces the Short-Long Form Alignment for Factual Question Answering (SLAQ) evaluation framework. The study benchmarks 16 LLMs across diverse architectures, measures positive and negative sequential momentum dynamics, and leverages mechanistic interpretability to determine whether behavioral alignment reflects shared underlying computational circuits. **Core idea: evaluate LLMs' factual consistency across query complexity via the controlled SLAQ framework, demonstrating that high raw alignment predominantly reflects shared errors governed by sequential momentum, and establishing that factual alignment can be accurately predicted by internal circuit overlap via attention head rank correlation.**

## Method

### Overall Architecture
The SLAQ evaluation pipeline establishes a strictly controlled comparative loop spanning synthetic dataset generation, dual-format behavioral inference, sequential momentum modeling, and mechanistic circuit analysis. Starting from 15 diverse English Wikipedia categories, the framework extracts high-density articles and employs an advanced generator to produce five self-contained short questions (SQ) alongside a single long query (LQ) synthesizing all five target facts. Sixteen evaluated LLMs independently answer the short queries and the composite long query. A designated LLM judge assesses semantic factual correctness to derive short and long accuracy ($F_S, F_L$), raw alignment ($\text{Align}$), and signed alignment ($\text{Align}_\pm$). At the mechanistic level, zero-ablation identifies the minimal causal components (attention heads and MLP layers) required for answer generation, and Earth Mover's Distance (EMD) aggregates token-level similarities to predict cross-format factual consistency.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Wikipedia Topic Articles<br/>15 Categories / 600 Topics"] --> B["Controlled Dual-Format Query Generation<br/>5 Isolated SQs + 1 Composite LQ"]
    B --> C["Dual-Format Inference & Evaluation<br/>Compute Accuracy FS/FL, Align, and Align±"]
    C --> D["Sequential Momentum Dynamics Analysis<br/>Impact of Trailing Correct/Incorrect Streaks"]
    C --> E["Zero-Ablation Causal Circuit Extraction<br/>Measure Attention Head & MLP Importance"]
    E --> F["Multi-Token Optimal Transport Alignment<br/>Earth Mover's Distance Aggregation"]
    F --> G["Circuit Overlap & Alignment Prediction<br/>Logistic Regression for Factual Consistency"]
```

### Key Designs

**1. Controlled Dual-Format Query Generation and Alignment Metrics: Disentangling Knowledge Gaps from Retrieval Failures**

To isolate the causal effect of query complexity while eliminating confounding variables, SLAQ curates articles longer than 1,000 words across 15 Wikipedia categories, balancing between the 300 most-viewed and 300 least-viewed pages over the past five years to account for fact popularity. Using OpenAI o3-mini-high, the framework generates five self-contained short questions targeting singular atomic facts alongside a unified long query that explicitly combines them. The construction enforces four strict constraints: (1) strict textual grounding without external assumptions, (2) an open-domain phrasing test ensuring the subject is uniquely identifiable without article context, (3) a single-fact and single-answer rule avoiding ambiguous lists, and (4) concise short answers under 10 words. Human verification filtered out all non-compliant pairs.

To evaluate consistency, let $S_k \in \{0, 1\}$ and $L_k \in \{0, 1\}$ denote the binary correctness labels of the model's responses to the short and long queries for fact $k$, adjudicated by Gemini-2.5-Flash based on factual equivalence rather than surface string matching. Raw alignment ($\text{Align}$) measures the fraction of facts where the correctness label is identical:

$$\text{Align} = \frac{1}{N} \sum_{k=1}^N \mathbb{I}\{S_k = L_k\}$$

Because raw alignment conflates mutually correct answers ($S_k = L_k = 1$) with mutually incorrect answers ($S_k = L_k = 0$), the authors introduce Signed Alignment ($\text{Align}_\pm$). For each fact, $A_k = +1$ if both answers are correct, $A_k = -1$ if both are incorrect, and $A_k = 0$ if misaligned ($S_k \neq L_k$). The signed metric $\text{Align}_\pm = \frac{1}{N} \sum_{k=1}^N A_k$ decouples stable factual retrieval from shared parametric knowledge gaps.

**2. Sequential Momentum Dynamics: Quantifying Cascading Errors and Reinforcement in Long-Form QA**

In generating a long-form response, autoregressive decoding conditions subsequent tokens on previously generated text. To uncover whether cross-format divergence stems from sequential generation dependencies, the framework models momentum dynamics across the five fact slots (slots 1 to 5) in long responses. By randomizing the presentation order of the five sub-questions within the long query across five permutations, intrinsic input position biases are eliminated.

The analysis tracks the conditional probability $P(\text{correct})$ for slot $k \in \{2, 3, 4, 5\}$ given the length of the immediately preceding run of correct slots (trailing 1-streak) or incorrect slots (trailing 0-streak). To ensure that momentum is not an artifact of topic familiarity, the authors control for the model's baseline knowledge by conditioning on its short-form score for that topic (SF Score, ranging from 0/5 to 5/5). Measuring the momentum gap across fixed-familiarity groups confirms whether error compounding is an intrinsic autoregressive dynamic.

**3. Zero-Ablation Circuit Extraction and Multi-Token Optimal Transport: Bridging Token-Level Circuits to Free-Form Spans**

To investigate whether behavioral alignment stems from shared internal computations, the authors identify minimal causal circuits using zero-ablation. For each component $c$ (attention head or MLP layer) and output token $t$, importance is defined as the normalized logit reduction for the gold token when $c$ is ablated:

$$\text{importance}(c, t) = \frac{\text{logit}_{\text{base}}^t - \text{logit}_{\text{ablated}}^t}{|\text{logit}_{\text{base}}^t|}$$

A greedy selection iteratively aggregates components in decreasing order of importance until 90% of the baseline logit is restored, producing minimal circuit $C_t$. Because factual answers in free-form text span multiple tokens of variable lengths with divergent token boundaries, token-level circuits cannot be compared via simple index matching. The authors formulate cross-answer circuit comparison as an optimal transport problem. For short answer tokens $\{s_i\}$ and long answer corresponding tokens $\{l_j\}$, a bipartite similarity matrix $M_{ij}$ is constructed, and Earth Mover's Distance (EMD) solves for transport coefficients $\pi_{ij}^*$:

$$\pi^* = \arg\max_{\pi} \sum_{i, j} \pi_{ij} M_{ij}$$

The aggregated fact-level similarity $\text{sim}(k) = \sum_{i,j} \pi_{ij}^* M_{ij}$ yields an unbiased score across differing syntactic structures. Six similarity metrics are computed: Component Intersection-over-Union (IoU), Node Containment, and both Pearson and Spearman correlation coefficients across attention heads and MLP layers.

## Key Experimental Results

### Main Results
The main benchmark evaluated 16 LLMs across five model families (Gemma-2, Gemma-3, Llama-3, Llama-3.2, Qwen-2.5, Qwen-3, and Qwen-3-Reasoning) spanning 1B to 12B parameters on 600 topics (3,000 facts) using greedy decoding. The table below presents short accuracy ($F_S$), long accuracy ($F_L$), raw alignment ($\text{Align}$), and signed alignment ($\text{Align}_\pm$):

| Model | Size | $F_S$ (%) | $F_L$ (%) | Align (%) | $\text{Align}_\pm$ |
|-------|------|-----------|-----------|-----------|--------------------|
| Gemma-3-1B | 1B | 24 | 25 | 77 | -0.51 |
| Gemma-2-2B | 2B | 49 | 42 | 76 | -0.01 |
| Gemma-3-4B | 4B | 52 | 45 | 76 | -0.19 |
| Gemma-2-9B | 9B | 50 | 45 | 76 | -0.13 |
| Gemma-3-12B | 12B | 53 | 45 | 74 | -0.22 |
| Llama-3.2-1B | 1B | 25 | 26 | 78 | -0.49 |
| Llama-3.2-3B | 3B | 47 | 41 | 77 | -0.27 |
| Llama-3-8B | 8B | 50 | 39 | 74 | -0.27 |
| Qwen-2.5-1.5B | 1.5B | 36 | 32 | 75 | -0.34 |
| Qwen-3-1.7B | 1.7B | 46 | 39 | 75 | -0.26 |
| Qwen-2.5-3B | 3B | 47 | 38 | 75 | -0.28 |
| Qwen-3-1.7B-R | 1.7B | 45 | 37 | 75 | -0.28 |
| Qwen-3-4B | 4B | 46 | 40 | 75 | -0.31 |
| Qwen-2.5-7B | 7B | 37 | 34 | 73 | -0.42 |
| Qwen-3-8B | 8B | 37 | 37 | 75 | -0.36 |
| Qwen-3-8B-R | 8B | 39 | 39 | 75 | -0.34 |

### Ablation Study

**1. Sequential Momentum Controlled for Topic Familiarity:**
The table below reports long-form factual accuracy at slots 2–5 conditioned on whether the preceding slot was correct (Positive Streak) versus incorrect (Negative Streak), partitioned by the model's short-form baseline score (SF Score, 0/5 to 5/5) across 75,444 observations:

| Baseline SF Score | Sample $n$ | Mean Acc (%) | After Pos Streak (%) | After Neg Streak (%) | Momentum Gap (pp) |
|-------------------|------------|--------------|----------------------|----------------------|-------------------|
| 0/5 (Unfamiliar) | 12,268 | 10.2 | 17.3 | 9.5 | +7.8 |
| 1/5 | 17,404 | 16.6 | 24.6 | 19.6 | +5.0 |
| 2/5 | 18,160 | 34.7 | 35.8 | 33.0 | +2.9 |
| 3/5 | 14,752 | 46.4 | 49.5 | 44.3 | +5.2 |
| 4/5 | 9,504 | 61.0 | 61.4 | 58.6 | +2.8 |
| 5/5 (Highly Familiar) | 3,304 | 72.6 | 71.5 | 65.1 | +6.4 |

**2. Mechanistic Similarity Metrics and Predictive Power:**
Zero-ablation across 360 fact pairs (180 aligned vs 180 misaligned) over six models (Llama-3.2 1B/3B, Qwen-2.5 1B/3B, Qwen-3 1.7B/4B) evaluates circuit divergence and logistic regression classification performance under 5-fold cross-validation:

| Mechanistic Metric | Aligned Mean $\mu$ | Misaligned Mean $\mu$ | Relative Gap (%) | Feature ROC-AUC | Logistic Reg. Coeff. |
|--------------------|--------------------|-----------------------|------------------|-----------------|----------------------|
| Circuit IoU | 0.309 | 0.261 | +18.4% | 0.70 | 0.05 |
| Node Containment | 0.552 | 0.493 | +12.0% | 0.71 | 0.38 |
| Spearman MLP | 0.796 | 0.731 | +8.9% | 0.73 | -0.01 |
| Spearman Attention | 0.686 | 0.601 | +14.1% | **0.86** | **1.53** |
| Pearson MLP | 0.918 | 0.889 | +3.3% | 0.63 | -0.33 |
| Pearson Attention | 0.748 | 0.655 | +14.2% | 0.78 | 0.31 |
| **Combined Model** | - | - | - | **0.85** | **Accuracy 80%** |

### Key Findings
- **Systematic Short-Form Superiority**: Factual accuracy on short queries systematically exceeds that on long queries ($F_S > F_L$) for almost all models, typically by 5–10 percentage points. The concatenation ablation (Figure 6), where short questions were verbatim merged without syntactic rephrasing, demonstrated that this gap persists, confirming that managing multiple facts concurrently is inherently challenging for LLMs.
- **The Consistency Illusion**: Raw alignment is remarkably uniform across all architectures and scales (73%–78%). However, signed alignment is negative for every model evaluated (-0.01 to -0.51). This proves that high consistency is predominantly driven by models systematically failing to answer the same facts correctly across both formats, rather than robust parametric retrieval.
- **Bi-directional Momentum Dynamics**: Generation exhibits pronounced sequential inertia: consecutive correct answers increase subsequent accuracy from 30% to 57% (+7% per correct fact), while consecutive mistakes depress subsequent accuracy to 24%. Controlling for baseline topic familiarity proves this momentum gap (+2.8 to +7.8 pp) is an intrinsic generation property rather than a topic-level confounder.
- **Attention Ranking as the Causal Anchor**: Aligned facts activate significantly more overlapping internal components ($p < 0.001$). Among all internal representations, Spearman rank correlation of attention head importance is the single most predictive feature of factual alignment (ROC-AUC 0.86, regression coefficient 1.53, quadrupling any other feature), demonstrating that relative attention prioritization governs cross-complexity factual retrieval.

## Highlights & Insights
- **Factual Consistency as a Standalone Reliability Dimension**: Establishes that high performance on benchmark factoids does not guarantee faithful retrieval under query complexity, introducing SLAQ as an essential diagnostic tool.
- **Signed Alignment Unmasks Pseudo-Consistency**: The combination of $\text{Align}$ and $\text{Align}_\pm$ provides an elegant formal decomposition to differentiate robust knowledge retention from persistent blind spots.
- **Optimal Transport for Free-Form Mechanistic Interpretability**: Overcomes the historic limitation of mechanistic interpretability to single-token tasks by applying Earth Mover's Distance across variable-length factual text spans, achieving an 80% accuracy in predicting cross-query behavioral alignment.

## Limitations & Future Work
- **Synthetic Data and English-Only Scope**: The benchmark is generated using OpenAI o3-mini-high on English Wikipedia. Although rigorously verified, it does not evaluate non-English languages or non-encyclopedic domains.
- **Structured Long-Form Constraints**: The long queries and answers are constrained to synthesize five atomic facts, leaving multi-thousand-token open-ended creative generation unexamined.
- **Ablation Methodology**: Mechanistic analysis utilizes zero-ablation (consuming 768 GPU hours) rather than counterfactual activation patching; future work should explore counterfactual interventions and targeted circuit editing to mitigate cascading momentum failures.

## Related Work & Insights
- **vs TruthfulQA / SimpleQA**: Prior benchmarks assess factuality purely in atomic isolations; SLAQ shows that simple question competence fails to propagate reliably into composite queries.
- **vs FactScore / LongFact**: Prior long-form benchmarks score aggregate factuality but conflate knowledge gaps with query-induced retrieval degradation; SLAQ explicitly disentangles these failure modes.
- **vs UNCLE**: While concurrent work UNCLE examines short and long queries to assess uncertainty calibration, SLAQ directly assesses factual consistency and provides causal mechanistic grounding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes cross-complexity factual alignment and adapts optimal transport for multi-token mechanistic circuit analysis.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 16 models, controlled familiarity baselines, input order permutations, and 768 GPU hours of causal zero-ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing and seamless narrative progression from behavioral discovery to mechanistic explanation.
- Value: ⭐⭐⭐⭐⭐ Challenges conventional factuality benchmarking and offers practical circuit metrics for predicting long-form generation errors.
