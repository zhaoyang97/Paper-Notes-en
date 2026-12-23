---
date: 2026-10-29
content_hash: b91ce9114c65f17c
description: '[NeurIPS 2026][LLM Evaluation][virtual cell] AssayBench unifies 1,920
  human CRISPR screens into a free-text conditioned phenotypic endpoint gene ranking
  benchmark and introduces Adjusted nDCG (AnDCG) to correct for assay-specific baselines,
  demonstrating that while frontier generalist LLMs outperform specialized biology
  models, a substantial gap remains relative to empirical performance ceilings.'
tags:
- NeurIPS 2026
- LLM Evaluation
- virtual cell
- phenotypic screen prediction
- CRISPR screens
- continuous ranking evaluation
- frontier large language models
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/assaybench_an_assay-level_virtual_cell_benchmark_for_llms_and_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/assaybench_an_assay-level_virtual_cell_benchmark_for_llms_and_agents/) for clean math rendering, diagrams, and cross-venue search.

# AssayBench: An Assay-Level Virtual Cell Benchmark for LLMs and Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10876](https://arxiv.org/abs/2605.10876)  
**Code**: [https://github.com/Genentech/AssayBench](https://github.com/Genentech/AssayBench)  
**Area**: LLM Evaluation  
**Keywords**: virtual cell, phenotypic screen prediction, CRISPR screens, continuous ranking evaluation, frontier large language models  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/assaybench_an_assay-level_virtual_cell_benchmark_for_llms_and_agents/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/assaybench_an_assay-level_virtual_cell_benchmark_for_llms_and_agents/)  

## TL;DR

AssayBench unifies 1,920 human CRISPR screens into a free-text conditioned phenotypic endpoint gene ranking benchmark and introduces Adjusted nDCG (AnDCG) to correct for assay-specific baselines, demonstrating that while frontier generalist LLMs outperform specialized biology models, a substantial gap remains relative to empirical performance ceilings.

## Background & Motivation

Building a virtual cell—a computational model that reliably simulates cellular behavior and predicts functional responses to unseen genetic or chemical perturbations—stands as a central ambition in accelerated drug discovery. In practical therapeutic development workflows, the primary operational challenge is not reconstructing high-dimensional transcriptomic molecular profiles, but prioritizing perturbation candidates that drive specific functional phenotypic endpoints, such as reducing chemotherapeutic resistance, suppressing viral infection burden, or altering pathway reporter expression. However, existing perturbation benchmarks predominantly focus on single-cell molecular readouts that remain only indirectly coupled to macroscopic assay endpoints.

Systematically benchmarking phenotypic screen prediction faces formidable technical barriers. Publicly available screening datasets originate from diverse laboratories testing heterogeneous cell lines, CRISPR library modalities, and treatment durations under disparate statistical significance criteria (combining divergent thresholds on fold changes, false discovery rates, and $p$-values across unidirectional and bidirectional assays). Fixed-schema models cannot readily consume such heterogeneous experimental contexts, while traditional discrete hit-rate metrics introduce strong baseline distortions across assays of varying inherent difficulty.

AssayBench establishes a comprehensive benchmark covering five broad cellular phenotype categories under a realistic temporal split to induce out-of-distribution shifts. **Core Idea: frame heterogeneous CRISPR screens as free-text conditioned phenotypic gene ranking tasks and introduce an analytical baseline-adjusted continuous metric (AnDCG), establishing a systematic testbed for evaluating LLMs and autonomous agents as virtual cell surrogates.**

## Method

### Overall Architecture

The AssayBench pipeline comprises four sequential stages: data curation and significance harmonization, temporal splitting with an isolated recent-literature cohort, prompt construction from rich experimental metadata, and continuous ranking evaluation. The model receives a plain-text prompt detailing the experimental context (cell line, library methodology, perturbation condition, duration, and significance rules) and outputs an ordered list of 100 candidate HGNC gene symbols, evaluated against unbiased continuous ranking metrics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw BioGRID ORCS & Recent Literature<br/>1971 Human Genome-Scale CRISPR Screens"] --> B["Curation & Continuous Relevance Scoring<br/>Percentile Rank Geometric Fusion + AUROC QC"]
    B --> C["Temporal Splitting & LaTest Holdout<br/>Train: 1349, Val: 218, Test: 334, LaTest: 19"]
    C --> D["Screen-Level Prompt Generation<br/>Cell Type / Library / Condition Free-Text Spec"]
    D --> E["Model Inference & Ensembling<br/>Zero-Shot LLMs / SFT+GRPO / Bayesian RRF"]
    E --> F["Adjusted Continuous Evaluation<br/>AnDCG@k / Precision@k / dFDR@k"]
```

### Key Designs

**1. Continuous relevance scoring and phenotypic direction decomposition: harmonizing heterogeneous screening criteria**

To convert non-standardized significance criteria into unified, continuous ground-truth targets, AssayBench standardizes gene symbols to HGNC nomenclature and parses each criterion into directional rules over statistical metric vectors $\{\mathbf{s}_k \in \mathbb{R}^G\}_{k=1}^K$ for $G$ evaluated genes. Each metric is mapped to an in-screen percentile rank $\mathbf{p}_k \in [0, 1]^G$ such that higher values consistently indicate greater significance. For multi-metric criteria ($K > 1$), percentiles are fused via geometric mean into a preliminary relevance score:

$$\tilde{\mathbf{y}} = \exp\left( \frac{1}{K} \sum_{k=1}^K \log\left(\max(\mathbf{p}_k, 10^{-10})\right) \right)$$

Consistency between $\tilde{\mathbf{y}}$ and the original discrete hit labels is verified via ROC-AUC, excluding screens scoring below 0.95. Non-hit genes are set to zero, yielding a sparse relevance vector $\mathbf{y} \in [0, 1]^G$. For bidirectional screens, the dataset decomposes each assay into directional entries where genes driving the opposing phenotype receive negated scores, explicitly penalizing models that rank opposite-direction genes near the top.

**2. Condensed and adjusted normalized discounted cumulative gain (AnDCG): cross-assay comparable evaluation**

Evaluating unconstrained LLM ranking outputs under standard nDCG introduces two critical failure modes: first, LLMs cannot know a priori which subset of genes was physically assayed in a historical experiment, so penalizing valid unassayed predictions as false positives unduly punishes general biological knowledge; second, screens with high baseline hit rates yield inflated raw nDCG under random guessing.

AssayBench resolves these challenges through condensation after truncation and screen-specific random baseline adjustment. For a predicted list of length $k$, unassayed genes are assigned `MISSING` and dropped without allowing lower-ranked predictions to move up, yielding a condensed sequence $\mathbf{x}'$ of length $k' \le k$. Discounted Cumulative Gain is computed as $\text{DCG}@k = \sum_{i=1}^{k'} \frac{x'_i}{\log_2(i+1)}$. The expected DCG under a uniform random permutation of the $N$ screen genes is analytically computed as $\mathbb{E}[\text{DCG}@k] = \text{DCG}@k((\bar{r}, \dots, \bar{r}))$ with mean ground-truth relevance $\bar{r} = \frac{1}{N}\sum_{i=1}^N r_i$. Defining $\text{nDCG}_{\text{rand}}@k = \frac{\mathbb{E}[\text{DCG}@k]}{\text{IDCG}@k}$, the metric is adjusted as:

$$\text{AnDCG}@k = \max\left( \frac{\text{nDCG}@k - \text{nDCG}_{\text{rand}}@k}{1 - \text{nDCG}_{\text{rand}}@k}, \; 0 \right)$$

This rescales performance continuously such that 0 corresponds strictly to random guessing and 1 to the ideal upper bound, enabling valid comparisons across diverse cell types and phenotypes.

**3. Temporal out-of-distribution partitioning and LaTest holdout: separating biological reasoning from pretraining memorization**

To rigorously probe out-of-distribution generalization rather than in-domain memorization, the benchmark adopts an explicit temporal split: screens published before 2021 form the training set (1,349 entries), those from 2021 form the validation set (218 entries), and those published after 2021 constitute the test set (334 entries).

Because frontier LLM pretraining corpora incorporate extensive biomedical literature published through early 2025, the authors curated an additional temporal probe dataset, "LaTest", consisting of 19 screens from five high-impact publications released between September 2025 and April 2026. Evaluating performance degradation between historical test screens and LaTest, combined with citation-count regression analysis, provides a rigorous method to isolate genuine biological deduction from pretraining data memorization.

**4. Bayesian reciprocal rank fusion (RRF) ensembling: maximizing generalization without temporal overfitting**

To surpass zero-shot frontier models without succumbing to distribution-shift regressions common in naive few-shot or prompt-overfitting methods, an algorithmic ensembling strategy was derived using evolutionary search and refined through Bayesian optimization. Predictions across frontier engines are aggregated via reciprocal rank fusion:

$$S(g) = \sum_{m} \frac{w_m}{K_{\text{RRF}} + \text{rank}_m(g) + 1} \times \prod_{c} \text{Bonus}_c$$

with $K_{\text{RRF}} = 6.808$, alongside agreement bonuses of 1.181 and 1.290 when a gene is independently nominated by at least 2 or 3 distinct LLMs. By ablating training-set nearest-neighbor augmentations that caused overfitting on historical data, an ensemble over Gemini 3 Pro, GPT-5.4, and Gemini 3 Flash delivers the highest and most robust test generalization across all evaluated approaches.

### Loss & Training

For trainable model baselines investigated on AssayBench:
1. **GPT-OSS-120B Post-Training**: Supervised fine-tuning (SFT) was conducted on the 1,349 training screens to teach structured HGNC ranking output, followed by Group Relative Policy Optimization (GRPO) directly reinforcing generated lists using scalar AnDCG@100 rewards computed against training ground truth.
2. **Neural Gene-Relevance Predictor (DeepSet)**: Experimental context was encoded by concatenating a 1536-dimensional text-embedding-3-small vector with a 4-dimensional one-hot phenotype direction vector, projected to 256 dimensions. Genes were represented by 43 biologically informed 128-dimensional embeddings pooled via a permutation-invariant DeepSet network. The combined representations were trained with AdamW to minimize Mean Squared Error (MSE) on continuous relevance scores, checkpointed by validation AnDCG@100.

## Key Experimental Results

### Main Results

Primary evaluation on the temporal test split (334 screens) benchmarks frontier closed LLMs, fine-tuned open-weight models, specialized biology agents, and frequency baselines at $k=100$.

| Category | Model | AnDCG@100 (↑) | Precision@100 (↑) | dFDR@100 (↓) |
|---|---|---|---|---|
| **Empirical Ceiling** | Oracle kNN (best matching training screen) | 0.2918 | 0.3798 | 0.0037 |
| **Ensemble Optimization** | LLM Ensemble (Gemini 3 Pro + GPT-5.4 + Flash) | **0.1631** | 0.2196 | 0.0178 |
| **Generalist Frontier LLM** | Gemini 3 Pro (Zero-shot) | 0.1570 | 0.2226 | 0.0164 |
| Generalist Frontier LLM | GPT-5.4 (Zero-shot) | 0.1470 | 0.1980 | 0.0206 |
| Generalist Frontier LLM | Gemini 3 Flash (Zero-shot) | 0.1446 | 0.2009 | 0.0180 |
| **Optimized Frontier LLM** | Gemini 3 Pro (Few-shot 10-shot) | 0.1537 | 0.2134 | 0.0213 |
| Optimized Frontier LLM | Gemini 3 Flash (GEPA Prompt Opt) | 0.1406 | 0.1987 | 0.0214 |
| **Fine-Tuned Open LLM** | GPT-OSS-120B (SFT + GRPO) | 0.1293 | 0.1699 | 0.0252 |
| Fine-Tuned Open LLM | GPT-OSS-120B (SFT) | 0.1224 | 0.1738 | 0.0255 |
| Base Open LLM | GPT-OSS-120B (Zero-shot) | 0.1211 | 0.1757 | 0.0223 |
| **Biology Specialist / Agent** | Biomni A1 (Claude 4 Agent w/ bio tools) | 0.1079 | 0.1701 | 0.0176 |
| Biology Specialist / Agent | C2S-Scale (Gemma-2B single-cell tuned) | 0.0355 | 0.0863 | 0.0218 |
| **Neural / Frequency Baseline** | Gene-frequency (stratified by phenotype) | 0.1334 | **0.2204** | 0.0292 |
| Neural / Frequency Baseline | Text-retrieval Embedding kNN | 0.0646 | 0.1062 | 0.0226 |
| Neural / Frequency Baseline | Neural relevance predictor (DeepSet) | 0.0565 | 0.1577 | 0.0306 |
| Small Open LLM | Qwen3.5-2B | 0.0284 | 0.0755 | 0.0216 |

### Ablation Study

Evaluating technical replicate reproducibility ceilings alongside out-of-distribution performance on recent literature (LaTest, published post-September 2025) highlights intrinsic biological limits and memorization effects.

| Configuration / Setting | Evaluation Cohort | AnDCG@100 | Precision@100 | Mechanism & Analysis |
|---|---|---|---|---|
| **Technical Replicate Ceiling** | Experimental replicate pairs | **~0.3000** | -- | Residual variability between identical experimental setups doubles the best LLM score, showing large headroom |
| **Oracle kNN** | Test split | 0.2918 | 0.3798 | Optimal training screen retrieval outperforms the best LLM by 86% |
| **Oracle kNN** | Recent Literature (LaTest) | 0.2307 | 0.3079 | Out-of-distribution temporal shift lowers retrieval bounds but maintains high recall |
| **Gemini 3 Pro** | Test split | 0.1570 | 0.2226 | Strong baseline performance on historical screens |
| **Gemini 3 Pro** | Recent Literature (LaTest) | 0.1113 | 0.2340 | Performance drops by ~29%, indicating exposure to older publications in pretraining |
| **GPT-OSS-120B (SFT+GRPO)** | Recent Literature (LaTest) | 0.1012 | 0.2525 | Reinforcement learning on ranking metrics preserves higher out-of-distribution retention |
| **GPT-OSS-120B (Base)** | Recent Literature (LaTest) | 0.0826 | 0.2497 | Base open-weight model exhibits notable degradation on post-2025 screens |
| **Biomni A1 Agent** | Recent Literature (LaTest) | 0.0728 | 0.0214 | Agentic tool-calling fails to discover novel hits on unindexed screens, with Precision collapsing to 0.0214 |

### Key Findings

- **Generalist frontier models outperform specialized biology models**: Off-the-shelf zero-shot models (Gemini 3 Pro, GPT-5.4, Gemini 3 Flash) substantially outperform biology-specialized models (C2S-Scale) and biomedical agents (Biomni A1), confirming that broad causal reasoning and context comprehension learned from massive pretraining surpass narrow task-specific fine-tuning.
- **Substantial headroom remains below empirical ceilings**: The top-performing LLM ensemble achieves 0.1631 AnDCG@100, which reaches barely over half the performance ceiling established by biological technical replicates (~0.30) and Oracle kNN (0.2918), emphasizing that virtual cell modeling remains far from solved.
- **Phenotype priors dominate viability screens**: The phenotype-stratified Gene-frequency baseline achieves a competitive AnDCG@100 of 0.1334, outperforming base GPT-OSS-120B. Stratified analysis demonstrates that this strength is heavily concentrated in the Fitness / Proliferation / Viability category, where pan-cancer essential genes recur frequently; conversely, in context-specific categories like Host-Pathogen response or Molecular Reporter activity, the frequency baseline fails, and LLMs show distinct advantages.
- **Memorization influences older screens, yet genuine reasoning scales**: Regression models show citation count is a strong covariate for model accuracy, explaining much of the performance drop on recent LaTest screens. Nevertheless, frontier LLMs maintain clear superiority over random baselines and small models on LaTest, and cross-generation comparisons in the Qwen family (~8B) reveal steady performance gains over time, supporting the hypothesis of progressive biological reasoning capabilities.
- **Systematic biological cognitive biases**: Error analysis reveals that model families display distinct biases: GPT models disproportionately predict cell-cycle genes, Gemini models over-represent developmental-biology genes, and all models over-predict disease-associated genes, reflecting thematic distribution skews in their pretraining corpora.

## Highlights & Insights

- **Assay-endpoint ranking formulation**: By formulating phenotypic screening as a conditioned gene ranking task rather than single-cell molecular state reconstruction or binary classification, AssayBench aligns directly with real-world decision-making in drug target prioritization while making benchmarking computationally tractable.
- **Unbiased evaluation via AnDCG**: The condensation-after-truncation procedure eliminates artificial penalties for unassayed predictions, while subtracting the analytical random baseline standardizes comparisons across heterogeneous assays and phenotype distributions.
- **Effective RRF ensembling**: Bayesian optimization over reciprocal rank fusion parameters with model agreement bonuses achieved a benchmark-leading 0.1631 AnDCG@100, outperforming complex agentic and retrieval-augmented pipelines by avoiding temporal overfitting.

## Limitations & Future Work

- **Conservative empirical ceiling estimates**: Replicates were identified by matching metadata fields rather than explicit laboratory duplicate annotations; if some matched pairs represent slightly different biological conditions, the true biological reproducibility ceiling and resulting model performance gap are even larger than reported.
- **Limited fine-tuning dataset scale**: SFT on 1,349 screens remains constrained, leading to overfitting in complex prompt optimization pipelines like GEPA. Incorporating auxiliary biological tasks (e.g., pathway hierarchy inference and perturbation reasoning) will be critical for scaling learned representations.
- **Public data contamination risks**: Public availability of historical CRISPR screens makes pretraining data leakage inevitable. Updating AssayBench quarterly with newly released screens will be essential to sustain its role as an out-of-distribution evaluation suite.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Calibrating LLMs with Semantic-Level Reward](https://en.papernotes.org/NeurIPS2026/llm_evaluation/calibrating_llms_with_semantic_level_reward/)
- [\[NeurIPS 2026\] PhysElite: How Far Are LLMs from Solving Olympiad-Level Physics Problems?](https://en.papernotes.org/NeurIPS2026/llm_evaluation/physelite_how_far_are_llms_from_solving_olympiad-level_physics_problems/)
- [\[ICLR 2026\] DeepResearch Bench: A Comprehensive Benchmark for Deep Research Agents](../../ICLR2026/llm_evaluation/deepresearch_bench_a_comprehensive_benchmark_for_deep_research_agents.md)
- [\[ICLR 2026\] ResearchRubrics: A Benchmark of Prompts and Rubrics For Evaluating Deep Research Agents](../../ICLR2026/llm_evaluation/researchrubrics_a_benchmark_of_prompts_and_rubrics_for_evaluating_deep_research_.md)
- [\[NeurIPS 2026\] SciR: A Controllable Benchmark for Scientific Reasoning in LLMs](https://en.papernotes.org/NeurIPS2026/llm_evaluation/scir_a_controllable_benchmark_for_scientific_reasoning_in_llms/)

</div>

<!-- RELATED:END -->
