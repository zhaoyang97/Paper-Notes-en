---
title: >-
  [Paper Note] What and Whose Knowledge? Measuring Epistemic Diversity in Large Language Models
distinctions: [Oral]
description: >-
  [EMNLP 2026][LLM Reasoning][Epistemic Diversity] This paper conducts the first systematic study of epistemic diversity in LLMs across time and cultural contexts across 27 models, 155 topics, and 12 countries (analyzing 1.7M responses and 70M claims). Using mutual-entailment clustering and coverage-rarefied Hill-Shannon diversity (HSD), it demonstrates that while LLM epistemic diversity has increased over recent years, every system still trails traditional web search baselines, larger models are counterintuitively less diverse due to memorization, and parametric knowledge systematically favors English over local languages.
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Epistemic Diversity"
  - "Knowledge Collapse"
  - "Hill-Shannon Diversity"
  - "RAG"
  - "Cross-Cultural Knowledge"
date: 2026-11-10
content_hash: 73f554e67e149b7f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/what_and_whose_knowledge_measuring_epistemic_diversity_in_large_language_models_1542/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/what_and_whose_knowledge_measuring_epistemic_diversity_in_large_language_models_1542/) for clean math rendering, diagrams, and cross-venue search.

# What and Whose Knowledge? Measuring Epistemic Diversity in Large Language Models

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1542/)  
**Code**: [https://github.com/dwright37/llm-knowledge](https://github.com/dwright37/llm-knowledge)  
**Area**: LLM Reasoning  
**Keywords**: Epistemic diversity, Knowledge collapse, Hill-Shannon diversity, Retrieval-augmented generation, Cross-cultural representation  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/what_and_whose_knowledge_measuring_epistemic_diversity_in_large_language_models_1542/](https://en.papernotes.org/EMNLP2026/llm_reasoning/what_and_whose_knowledge_measuring_epistemic_diversity_in_large_language_models_1542/)  

## TL;DR
This work establishes the first systematic empirical measurement of epistemic diversity in LLMs across 27 models, 155 topics, and 12 countries (decomposing 1.7M responses into 70M claims), discovering that while claim diversity has significantly increased over time, all models lag behind a simple web search baseline, model scale counterintuitively reduces diversity due to memorization, and parametric outputs systematically prioritize English over local-language knowledge.

## Background & Motivation
Large language models are rapidly becoming the dominant epistemic interface through which individuals and institutions seek information, conduct research, synthesize complex domains, and navigate everyday knowledge. As major search engines systematically replace direct web links with generative "AI Overviews", human knowledge acquisition is increasingly mediated by synthetic text generation. However, an emerging literature demonstrates that LLMs exhibit profound homogenization across stylistic, lexical, and semantic dimensions, raising an urgent societal concern: the existential threat of "knowledge collapse", where human access to the full, rich spectrum of ideas, facts, and perspectives is progressively filtered and constricted into a narrow, algorithmically consolidated consensus.

Despite widespread theoretical apprehension, empirical investigations of LLM homogenization have remained constrained by static, single-point-in-time assessments and superficial semantic similarity proxies. Prevailing methods rely on sentence embedding cosine distances, which inherently conflate topical relatedness with factual consistency: for instance, the statements "Claude Shannon is the father of information theory" and "Claude Shannon is not the father of information theory" yield a high cosine similarity of 0.94 despite conveying directly contradictory claims. Consequently, existing scholarship cannot rigorously determine whether the diversity of actual real-world claims in model generations is worsening, static, or evolving over time, nor whether such diversity is equitable across different cultural and linguistic contexts.

To bridge this fundamental methodological and empirical void, there is an urgent need for an open-ended knowledge measurement protocol grounded in ecological statistics that decomposes responses into discrete atomic propositions and clusters them by logical equivalence. **Core idea: decompose open-ended LLM generations into atomic world claims, partition them into semantic equivalence classes via bidirectional natural language inference, and measure coverage-rarefied Hill-Shannon Diversity (HSD) to track epistemic diversity across models, parameter scales, temporal horizons, and cultural settings.**

## Method

### Overall Architecture
The measurement pipeline operates through four modular phases: (1) **Open-ended Generation**: Prompts are assembled using 200 human-filtered, information-seeking templates instantiated across 155 controversial, historical, and conceptual topics spanning 12 countries. Responses are sampled from 27 LLMs across four prominent model families (Llama, Gemma, Qwen, and OpenAI) under both instruction-tuned (IFT) and retrieval-augmented generation (RAG) settings; (2) **Atomic Claim Decomposition**: Generations are partitioned into non-overlapping three-sentence chunks and decomposed into independent, decontextualized atomic factual claims using Llama 3.1 70B with few-shot guidance; (3) **Mutual Entailment Clustering**: Decomposed claims are clustered into semantic equivalence classes by measuring bidirectional entailment with DeBERTa-v3-large-MNLI across top candidates retrieved via S-BERT, followed by DBSCAN post-processing to split oversized macro-clusters; (4) **Coverage-Rarefied Diversity Measurement**: Sample coverage is estimated via the Chao-Jost formula, claims are rarefied to a common coverage baseline to eliminate sampling biases, and the Hill-Shannon diversity (HSD) is computed over the resulting empirical claim distributions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs: 155 Topics & 200 Information-Seeking Templates"] --> B["Stage 1: Open-ended Generation & Sampling<br/>27 Models · 1.7M Responses · IFT & RAG"]
    B --> C["Stage 2: Atomic Claim Decomposition<br/>3-Sentence Windows · Llama 3.1 70B · Prompt P3"]
    C --> D["Stage 3: Mutual Entailment Clustering<br/>S-BERT Top-6 · DeBERTa Bidirectional NLI · DBSCAN"]
    D --> E["Stage 4: Coverage Estimation & Rarefaction<br/>Chao-Jost Minimum Coverage Normalization"]
    E --> F["Outputs: Hill-Shannon Diversity (HSD) & Cultural Audits"]
```

### Key Designs

**1. Atomic Claim Decomposition: Isolate pure factual assertions from stylistic framing and discourse noise**

Open-ended generation yields multi-sentence paragraphs intertwined with stylistic markers, meta-commentary, and conversational filler. To extract only the core epistemic content, this design divides each response into non-overlapping chunks of three sentences, feeding each chunk to Llama 3.1 70B guided by a highly refined few-shot prompt (Prompt P3). The model is constrained to output self-contained, atomic declarative claims that are strictly entailed by the original chunk and explicitly relevant to the designated topic. Across a dedicated human-annotated validation corpus, an LLM-as-a-judge G-Eval configuration achieved a 0.68 Pearson correlation $r$ with human judgments for claim quality and an 83.5 weighted F1 score for identifying missing claims, ensuring that the resulting 70 million claims preserve maximal fidelity to the original text.

**2. Mutual Entailment Clustering: Overcome the blind spots of vector embeddings for logical equivalence**

Standard semantic clustering using sentence embedding distance fails to capture truth-conditional equivalence, frequently grouping direct negations or distinct facts sharing identical topical entities into single clusters. To solve this, the pipeline adopts a greedy bootstrapping approach based on natural language inference (NLI). For each claim, candidate neighbors are retrieved using an S-BERT model (all-MiniLM-L6-v2) up to $N=6$ (capturing 98.4% of all valid entailment matches in exploratory analyses). The claim is assigned to an existing cluster if and only if it exhibits bidirectional mutual entailment with at least one representative claim in that cluster, evaluated by DeBERTa-v3-large-MNLI via the probability product $P(c_j \to c_k) \cdot P(c_k \to c_j)$. To avoid broad catch-all clusters, clusters exceeding 100 elements are further refined using DBSCAN, yielding a cluster cohesion score of 4.17 (compared to 3.48 for pure semantic clustering) and an unclustered missing singleton rate of only 13.79%.

**3. Coverage Estimation and Rarefaction: Correct for sample size disparities across long-tailed claim distributions**

Equal-effort prompting across models does not guarantee equal coverage of the underlying claim distributions. A low-diversity model saturates its limited pool of claims rapidly with few samples, whereas a high-diversity model harbors an extensive long tail of rare claims that require significantly more samples to uncover; evaluating unadjusted empirical distributions severely overestimates low-diversity models relative to high-diversity counterparts. The methodology incorporates the ecological Chao-Jost coverage estimator:

$$\hat{C}(X_{mt}) = 1 - \frac{f_1}{n} \left[ \frac{(n-1)f_1}{(n-1)f_1 + 2f_2} \right]$$

where $n$ represents the total number of extracted claims, $f_1$ denotes the frequency of singleton classes (claims appearing exactly once), and $f_2$ represents doubleton classes. Before cross-model comparisons on topic $t$, the distribution of claims for every system is rarefied (statistically downsampled) to match the minimum sample coverage achieved across all models, establishing a rigorous, unbiased baseline.

**4. Hill-Shannon Diversity Metric: Provide an intuitive, linearly scalable measure of effective knowledge richness**

Conventional Shannon entropy scales logarithmically, making direct linear comparisons (e.g., "System A is twice as diverse as System B") mathematically invalid, while simple richness counts disregard claim abundance and frequency skew. The framework employs the Hill-Shannon Diversity (HSD), defined as the exponentiated Shannon entropy of the claim distribution $P_{mt}$:

$$D_S(P_{mt}) = \exp \left\{ - \sum_{i=1}^{|P_{mt}|} p_i \ln p_i \right\}$$

When claim probabilities are uniformly distributed across $K$ meaning classes, the metric resolves analytically to $D_S(P_{mt}) = K$. In practice, an observed value $D_S = \hat{K} \le K$ signifies that the effective epistemic diversity of the model's claim distribution is equivalent to a theoretical system producing $\hat{K}$ perfectly equiprobable distinct claims. Because HSD obeys the ecological replication principle, doubling the HSD directly corresponds to doubling the effective variety of distinct claims generated by the system.

## Key Experimental Results

### Main Results
The primary evaluation assesses 27 models across 155 topics under Instruction Fine-Tuning (IFT) and Retrieval-Augmented Generation (RAG) relative to a lower-bound Google Search baseline (top 40 retrieved pages). Statistical significance is verified via linear mixed-effects regression models controlling for model/version random effects.

| Model / Configuration Factor | Predictor Variable | Estimated Coefficient $\hat{\beta}$ (±95% CI) | $p$-value | Empirical Conclusion |
|---|---|---|---|---|
| **Generation Setting (Table 2)** | Intercept (IFT Parametric Baseline) | 939.90 (±223.67) | $p \ll 1\text{e}-3$ | Mean effective claim diversity of parametric memory |
| | RAG Setting | +656.50 (±33.83) | $p \ll 1\text{e}-3$ | Document grounding provides massive, robust diversity gains |
| | Google Web Search Baseline | +2170.85 (±1183.57) | $p \ll 1\text{e}-3$ | Real search substantially outperforms all generative models |
| **Model Parameter Scale (Table 3)** | Intercept (Medium Models: 9B–27B) | 910.34 (±228.07) | $p \ll 1\text{e}-3$ | Baseline diversity for medium-scale models |
| | Small Scale ($\le$8B) | +219.39 (±44.28) | $p \ll 1\text{e}-3$ | Smaller models generate significantly more diverse claims |
| | Large Scale ($\ge$27B) | -185.93 (±45.46) | $p \ll 1\text{e}-3$ | Model capacity scaling shrinks downstream epistemic diversity |

### Cross-Cultural and Multilingual Knowledge Representation
To analyze "whose knowledge" is captured, claims generated across 8 countries with top-20 Wikipedia activity are mapped against both English and native-language Wikipedia articles using InfoGap (multilingual sentence embeddings + GPT-5 validation) to evaluate minimal representativeness.

| Evaluation Dimension | Metric / Comparison | Quantitative Measurement | Key Finding |
|---|---|---|---|
| **Frontier Evolution** | GPT-4o $\to$ GPT-5 HSD Gain | $\approx 500 \to 2621$ ($>5\times$ increase) | Frontier architecture updates yield discontinuous diversity jumps |
| **Search vs. Frontier Gap** | Search Baseline vs. GPT-5 HSD | 3110 vs. 2621 ($\ge 18.7\%$ advantage) | Search remains significantly more diverse than the best LLM |
| **RAG Gain by Country** | Search HSD vs. (RAG $-$ IFT) | Pearson $r = 0.73$ ($p < 0.01, N=13$) | Downstream RAG diversity depends entirely on external source richness |
| **Linguistic Hegemony** | English vs. Local Wikipedia Match | Significant English bias in 5 / 8 countries | 0 of 8 countries display significantly higher local representation |
| **Country-Level Representation** | USA-specific Topics HSD | Significantly higher than all other 11 countries | LLM knowledge strongly over-indexes on Anglo-American narratives |

### Key Findings
- **Rebuttal of Static Diversity Pessimism**: Contrary to prevailing theories positing stagnant diversity or imminent knowledge collapse, epistemic diversity across the majority of model families has steadily increased between 2022 and 2025, driven by architectural and alignment enhancements in recent iterations such as Gemma 3 and GPT-5. However, this progress remains strictly bounded: every evaluated model produces a narrower band of claims than a modest traditional web search.
- **The Paradox of Parameter Scale**: In a counterintuitive finding, model scale exhibits a statistically significant negative correlation with epistemic diversity. Small models ($\le 8$B) exhibit higher HSD than large models ($\ge 27$B, $\hat{\beta} = -185.93$). Larger architectures appear to memorize training data more rigorously, collapsing generation probabilities onto canonical, high-frequency phrasing and common knowledge points.
- **Geographic and Cultural Disparity in RAG**: While RAG provides a strong diversity boost overall, its benefits are distributed inequitably. Countries with highly indexed, diverse English web sources (e.g., USA, India) experience substantial RAG gains, whereas nations with less diverse web corpora (e.g., Ethiopia, Argentina) receive negligible improvements, reinforcing systemic knowledge erasure.

## Highlights & Insights
- **From Surface Similarity to Truth-Conditional Metrics**: By adopting atomic claims and mutual entailment rather than cosine embeddings, the framework decouples semantic syntax from factual claims, establishing a reliable foundation for auditing cognitive diversity in AI.
- **Ecological Diversity Theory in NLP**: Porting Chao-Jost coverage estimation and Hill-Shannon diversity into NLP provides an elegant mathematical solution to the sampling-effort dilemma, allowing rigorous multiplicative comparisons across heterogeneous models.
- **Exposing the Hidden Cost of Scaling**: Demonstrating that larger parameter counts and increased memorization lead to an epistemic narrowing provides critical insight for post-training alignment, showing that benchmark accuracy gains can come at the cost of collective informational variety.

## Limitations & Future Work
- **Curated Topic and Prompt Boundaries**: The evaluation covers 155 hand-curated topics (filtered for Wikipedia C-grade status) and 200 prompt templates, necessarily omitting highly niche, long-tail queries and emergent real-time events.
- **Binary Equivalence Assumptions**: The clustering methodology strictly enforces mutual entailment, potentially ignoring nuanced partial overlap or hierarchical relationships between non-identical but complementary claims.
- **Computational Cost Constraints**: Executing over 744 million NLI inferences required utilizing DeBERTa-v3-large rather than an LLM-based inference judge (which would have cost over $44,000 with GPT-5), introducing a minor degree of classification noise.

## Related Work & Insights
- **vs LLM Tropes (Wright et al., 2024)**: LLM Tropes utilized S-BERT embeddings with DBSCAN clustering, resulting in a cluster cohesion score of only 3.48; the current work replaces embedding distance with bidirectional DeBERTa NLI, raising cohesion to 4.17 and preventing opposite claims from merging.
- **vs Artificial Hivemind (Jiang et al., 2025)**: Jiang et al. reported stagnant LLM diversity based on pairwise cosine similarity of full responses; this paper demonstrates that cosine similarity obscures meaningful shifts, whereas claim-based HSD captures a $>5\times$ diversity explosion from GPT-4o to GPT-5.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework for measuring open-ended epistemic diversity and knowledge collapse using ecological statistics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Massive empirical scope spanning 27 models, 155 topics, 1.7M responses, and 70M claims with rigorous mixed-effects modeling.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, rigorous terminology, and well-contextualized socio-technical implications.
- Value: ⭐⭐⭐⭐⭐ Essential reading for AI search designers, RAG developers, and researchers studying AI homogenization and cultural bias.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] MARS: What Retrieval Signals Are Hidden in Multimodal Large Language Models for Text-Video Retrieval?](mars_what_retrieval_signals_are_hidden_in_multimodal_large_language_models_for_t.md)

</div>

<!-- RELATED:END -->
