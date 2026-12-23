---
title: >-
  [Paper Note] STRABLE: Benchmarking Tabular Machine Learning with Strings
description: >-
  [NeurIPS 2026][Others][Tabular Learning] A benchmark of 108 real-world datasets evaluating 445 pipelines, proving modular workflows dominate the Pareto frontier and uncovering crucial dimensionality reduction properties for decoder-only LLM embeddings on string tables.
tags:
  - NeurIPS 2026
  - Others
  - Tabular Learning
  - String Features
  - Benchmarking
date: 2026-10-30
content_hash: b1e5f8a024c9d713
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/others/strable_benchmarking_tabular_machine_learning_with_strings/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/others/strable_benchmarking_tabular_machine_learning_with_strings/) for clean math rendering, diagrams, and cross-venue search.

# STRABLE: Benchmarking Tabular Machine Learning with Strings

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12292](https://arxiv.org/abs/2605.12292)  
**OpenReview**: [https://openreview.net/forum?id=RIVxz1UYR5](https://openreview.net/forum?id=RIVxz1UYR5)  
**Code**: [https://soda-inria.github.io/strable/](https://soda-inria.github.io/strable/)  
**Area**: Others  
**Keywords**: tabular learning, string features, benchmarking, embedding post-processing, foundation models  
**Web**: [https://en.papernotes.org/NeurIPS2026/others/strable_benchmarking_tabular_machine_learning_with_strings/](https://en.papernotes.org/NeurIPS2026/others/strable_benchmarking_tabular_machine_learning_with_strings/)  

## TL;DR
STRABLE addresses the severe lack of real-world string-heavy evaluations in tabular machine learning by assembling 108 uncurated datasets across diverse domains, evaluating 445 pipelines to establish that modular pipelines dominate the Pareto frontier while revealing why decoder-only LLM embeddings require variance-normalizing post-processing before dimensionality reduction.

## Background & Motivation
Tabular data forms the computational bedrock of enterprise analytics, healthcare, public finance, and applied machine learning. Recent advances in tabular-specific architectures—ranging from competitive gradient-boosted decision trees like XGBoost and CatBoost to modern deep learning methods such as RealMLP, TabM, and tabular foundation models like TabPFN-2.5 and TabICLv2—have continuously reshaped state-of-the-art predictive modeling. However, virtually all standard tabular benchmarking suites (including OpenML-CC18, PMLB, and TabArena) operate within an artificial universe of pure numerical arrays or low-cardinality categorical codes. They routinely strip, one-hot-encode, or pre-vectorize string entries before any algorithm sees them. This clean-room setup sharply diverges from production data, where tables are densely populated with raw strings, ranging from personal names and institutional codes to product descriptions and unformatted free-text notes.

The absence of an empirical testbed containing raw, heterogeneous strings has left critical architectural questions unanswered. Researchers have been unable to rigorously establish whether real-world tables with strings demand dedicated, end-to-end architectures that jointly model text tokens and numerical columns (e.g., CARTE, TabSTAR, ConTextTab), or whether decoupled modular workflows—combining string encoders, dimensionality reduction, and tabular learners—remain superior. Furthermore, when adopting high-dimensional large language model (LLM) embeddings within tabular pipelines, it remains unclear whether complex neural embeddings consistently outperform statistical character-level representations, and whether standard dimensionality reduction techniques (such as truncated PCA) inadvertently trigger severe geometric distortion in decoder representations.

To resolve these foundational questions, the field requires a comprehensive benchmark that preserves raw string columns without biased manual curation, covers broad application domains, and supports scalable, reproducible comparisons. **Core idea: Introduce STRABLE, a benchmark corpus of 108 real-world string-numeric tables evaluating 445 pipelines, proving that modular pipelines decisively dominate end-to-end architectures on the Pareto frontier and establishing that decoder-only LLM embeddings require variance-normalizing post-processing to avoid representation collapse.**

## Method

### Overall Architecture
The STRABLE benchmark establishes a rigorous framework spanning multi-source dataset aggregation, a fine-grained semantic string taxonomy, and extensive pipeline evaluation across modular and end-to-end paradigms. The evaluation workflow encompasses minimal raw-table preprocessing, column-wise representation extraction, post-processing for dimensionality reduction, and downstream tabular prediction paired with non-parametric statistical hypothesis testing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Heterogeneous Data Tables<br/>(108 Real-World Datasets / 8 Application Domains)"] --> B["Six-Type String Taxonomy & Minimal Preprocessing"]
    B --> C["Modular Decoupled Pipelines & Pareto Trade-Off Analysis"]
    C --> D["Decoder LLM Embedding Geometry & Variance-Normalizing Post-Processing"]
    D --> E["Benchmarking Convergence Theory & Inductive Bias Decomposition"]
    E --> F["Downstream Predictive Output & Pareto Frontier Characterization"]
```

### Key Designs

**1. Six-Type String Taxonomy & Minimal Preprocessing**
Existing benchmarks typically treat string columns either as low-cardinality discrete bins or solely as extended natural language paragraphs. STRABLE introduces a fine-grained six-type semantic taxonomy to profile non-numeric columns across diverse tables: low-uniqueness categorical entries (Categorical, 49.45%), proper nouns (Name, 22.78%), structured codes with recognized patterns (Structured Code, such as postal codes or NDC medicine codes, 17.01%), multi-word natural language (Free Text, 8.23%), temporal strings (Datetime, 1.97%), and arbitrary keys (Identifier, 0.50%). Over 50.5% of these string columns belong to modalities historically discarded or flattened by suites such as PMLB or AMLB. To preserve natural enterprise data properties, STRABLE adheres strictly to minimal preprocessing: nested fields are flattened, duplicate rows and all-null or single-value columns are dropped, and no manual feature engineering is imposed. For regression tasks, a parameter-free skewness-minimization protocol selects the optimal target transformation from a candidate set ($\log(y)$, $\log(1+y)$, $\sqrt[3]{y}$, $\operatorname{arcsinh}(y)$, and signed log) based solely on training splits. Large datasets exceeding 75,000 samples are sub-sampled using stratified or uniform sampling to ensure tractability for foundation models while maintaining ranking consistency ($\tau = 0.96$).

**2. Modular Decoupled Pipelines & Pareto Trade-Off Analysis**
STRABLE systematically evaluates 445 pipeline combinations spanning two paradigm families: native end-to-end (E2E) architectures that natively ingest mixed tables (CatBoost with native ordered target statistics, Mambular with Mamba state-space layers, TabSTAR with fine-tuned transformer text encoders, and ConTextTab with row/column cross-attention), versus three-stage modular pipelines composed of a string encoder, a dimensionality reduction post-processor, and a downstream tabular learner. The modular encoders cover statistical baselines (Tf-Idf with character n-grams + truncated SVD, TargetEncoder, FastText), masked language models (RoBERTa, DeBERTa-v3, ModernBERT), contrastive embedders (E5, BGE, All-MiniLM), row-wise pre-trained transformers (TARTE), and causal decoder-only LLMs (LLaMA-3.1-8B, Qwen-3-8B, OPT, Jasper-0.6B). Downstream tabular learners range from linear models (Ridge) and randomized tree ensembles (ExtraTrees) to gradient boosting (XGBoost) and state-of-the-art tabular foundation models (TabPFN-2.5, TabICLv2). The empirical analysis demonstrates that decoupled modular pipelines outperform all tested E2E architectures in both absolute rank and computational runtime, with lightweight encoders (Tf-Idf) paired with advanced tabular learners (TabPFN-2.5) anchoring the optimal knee of the Pareto frontier.

**3. Decoder LLM Embedding Geometry & Variance-Normalizing Post-Processing**
When integrating modern billions-parameter language models into tabular workflows, raw embeddings produce high-dimensional representations (e.g., 4096 dimensions for LLaMA-3.1-8B) that must be compressed to a tractable size (such as 30 dimensions) before passing to downstream tabular learners. The authors discover a critical failure mode: standard truncated PCA applied directly to raw decoder-only embeddings severely degrades predictive performance. In-depth geometric profiling reveals that autoregressive decoder models suffer from representation degeneration, clustering into a narrow anisotropic cone with an average off-diagonal cosine similarity of $\approx 0.57$ (compared to only 0.25 for encoder-only MiniLM-L6-v2). Furthermore, variance in decoder embeddings is heavily concentrated across only a few dominant dimensions (median Gini coefficient of 0.422 for LLaMA-3.1-8B versus 0.152 for MiniLM). Standard unscaled PCA is dominated by these uninformative high-variance axes. STRABLE demonstrates that applying standard scaling prior to PCA (StandScal + PCA) or directly slicing the leading 30 dimensions (No PCA) recovers $+12\%$ to $+16\%$ in downstream score, especially for models trained with Matryoshka Representation Learning (MRL, e.g., Qwen-3-8B) where semantic density is explicitly front-loaded into leading components.

**4. Benchmarking Convergence Theory & Inductive Bias Decomposition**
To ensure that benchmark rankings reliably generalize beyond the sampled datasets, STRABLE develops a theoretical model of ranking stability based on Kendall-$\tau$ correlation. Under the formulation that benchmark tables are sampled i.i.d. from an underlying data distribution $\mathcal{D}$, the expected disagreement between two independent finite benchmarks of size $N$ satisfies the asymptotic relationship $\mathbb{E}[1 - \tau_{N,N}] \approx 2\,\mathbb{E}[1 - \tau_{N,\infty}]$, converging exponentially at a rate governed by the minimal pairwise signal-to-noise ratio $\rho_{\min} = \min_{i<j} |\Delta_{ij}|/\nu_{ij}$. To explicitly account for algorithmic inductive biases, the observed performance is decomposed via a latent meta-feature model:
$$X_{i,d} = \mu_i + \beta_i^\top z_d + \epsilon_{i,d}$$
where $z_d \sim \mathcal{N}(0, \Sigma_z)$ represents dataset characteristics and $\nu_{ij}^2 = (\beta_i - \beta_j)^\top \Sigma_z (\beta_i - \beta_j) + 2\sigma^2$ is the pairwise effective variance. Theoretical extrapolation confirms that at $N = 108$, STRABLE achieves an expected oracle ranking correlation of $\mathbb{E}[\tau_{108,\infty}] \approx 0.931$ (less than $3.5\%$ pairwise ordering errors). Leave-one-domain-out experiments across 8 domains and alternative data-preparation policies verify that pipeline rankings remain highly preserved ($\tau \ge 0.70$).

### Loss & Training
All pipelines are evaluated under a rigorous nested cross-validation scheme: an outer 3-fold cross-validation computes the generalized test performance (employing stratified splits for classification), while an inner 8-fold cross-validation conducts randomized hyperparameter optimization over 100 iterations for tunable baselines (Ridge, XGBoost, CatBoost, ExtraTrees). Regression performance is quantified via $R^2$ on the transformed target scale, and classification is measured using AUROC. Statistical significance across the 445 pipelines is verified using the Friedman test for repeated measures followed by post-hoc Conover-Iman pairwise tests at a significance threshold of $\alpha = 0.05$.

## Key Experimental Results

### Main Results
The primary benchmark across 108 real-world datasets reveals the predictive performance and computational throughput of representative modular and end-to-end architectures on the Pareto optimality frontier:

| Encoder Pipeline | Tabular Learner | Score (R² / AUC) | Runtime (s/1k samples) | Pareto Frontier Status |
|---|---|---|---|---|
| TargetEncoder | Ridge (tuned) | 0.6593 | 0.0924 | Pareto-optimal (ultra-fast baseline) |
| TargetEncoder | ExtraTrees (tuned) | 0.7290 | 0.1695 | Pareto-optimal |
| Tf-Idf + SVD | ExtraTrees (tuned) | 0.7407 | 0.9679 | Pareto-optimal |
| LM E5-small-v2 (30-PCA) | ExtraTrees (tuned) | 0.7422 | 2.5152 | Pareto-optimal |
| Tf-Idf + SVD | TabICLv2 | 0.7799 | 2.9988 | Pareto-optimal (high efficiency) |
| Tf-Idf + SVD | TabPFN-2.5 | 0.7891 | 6.6700 | Pareto-optimal (sweet spot / overall top) |
| Qwen-3-8B (First-30 NoPCA) | TabPFN-2.5 | 0.7880 | 276.0000 | Peak predictive rank (dominated by runtime) |
| CatBoost (E2E) | Native ordered target stats | 0.6950 | 18.4200 | Dominated by modular pipelines |
| TabSTAR (E2E) | Tuned E5-small backbone | 0.7010 | 45.1000 | Dominated by modular pipelines |
| ConTextTab (E2E) | Row/Column cross-attention | 0.7290 | 38.6000 | Dominated by modular pipelines |

### Ablation Study
Ablations investigate modality contributions, dimensionality reduction techniques for LLM embeddings, and string-type regime shifts:

| Evaluation Slice | Pipeline Variant / Configuration | Metric (Score / Gini / Kendall-τ) | Mechanism & Findings |
|---|---|---|---|
| Modality Ablation (All Learners) | Numerical features only (Num-only) | 0.4510 (Score) | Discarding string columns causes massive performance drop |
| Modality Ablation (All Learners) | String features only (Str-only) | 0.6260 (Score) | Strings contain denser discriminative signal than numbers |
| Modality Ablation (All Learners) | Combined Numerical + Strings | 0.6870 (Score) | Integrating both modalities yields +0.236 absolute gain |
| Post-Processing (LLaMA-3.1-8B) | Default 30-PCA | 0.6120 (Baseline) | Extreme variance concentration degrades PCA projection |
| Post-Processing (LLaMA-3.1-8B) | StandScal + 30-PCA | 0.6854 (+12.0%) | Variance equalization prevents dominant-axis collapse |
| Post-Processing (LLaMA-3.1-8B) | First-30 Slicing (No PCA) | 0.6871 (+12.3%) | Preserves natural representation without covariance distortion |
| Post-Processing (Qwen-3-8B) | Default 30-PCA | 0.6650 (Baseline) | Standard PCA fails to leverage foundation model capacity |
| Post-Processing (Qwen-3-8B) | First-30 Slicing (No PCA) | 0.7712 (+15.97%) | MRL training explicitly packs high semantic density into leading dims |
| String Regime (Leading Type) | Free Text-dominant tables | LLM + TabPFN in Top-10 | Extended syntactic prose allows LLMs to showcase deep semantics |
| String Regime (Leading Type) | Categorical / Code-dominant | Tf-Idf + TabPFN ranks #1 | Discrete short tokens favor frequency n-gram encoding |

### Key Findings
- **Modular pipelines decisively outperform end-to-end architectures**: Across 108 tables, modular pipelines composed of specialized string encoders and strong tabular learners consistently exceed native E2E architectures (such as TabSTAR, ConTextTab, and CatBoost) in both predictive accuracy and runtime efficiency.
- **Architectural divergence in post-processing sensitivity**: Encoder-only language models (MiniLM, E5) distribute variance evenly across dimensions (Gini 0.11-0.16) and tolerate default PCA. In contrast, decoder-only LLMs (LLaMA, Qwen, OPT) exhibit severe anisotropic cone effects and high Gini variance concentration (0.24-0.42), requiring variance normalization or direct MRL slicing to prevent double-digit performance degradation.
- **Average words per cell is the primary driver of ranking disruption**: When assessing which meta-features alter algorithmic rankings, average words per cell is the single most disruptive factor ($\tau \approx 0.09$). While lightweight frequency encoders dominate categorical and structured-code tables, large LLMs demonstrate a clear performance edge on free-text-dominant datasets.

## Highlights & Insights
- **Debunking the "Larger is Always Better" assumption in tabular AI**: In real-world enterprise tables, over 89% of string columns comprise short repetitive entities (names, codes, categories). For these distributions, character n-gram Tf-Idf paired with TabPFN-2.5 achieves parity with or surpasses 8-billion-parameter LLMs at less than 1/40th of the computational runtime.
- **Unveiling the geometric bottleneck of decoder embeddings in tabular data**: The paper identifies why off-the-shelf PCA breaks causal decoder representations on tables, providing a simple, actionable remedy (variance standardization or MRL leading-slice extraction) that unlocks the true potential of modern LLMs in tabular machine learning.
- **Statistical rigor in benchmark design**: The study mathematically formalizes benchmark ranking convergence via Kendall-$\tau$ theory, proving that 108 datasets suffice to reach near-oracle stability ($\tau \approx 0.931$) even when accounting for model-dataset inductive bias interactions.

## Limitations & Future Work
- **Constrained coverage of long-form and document-level tables**: STRABLE focuses on data-science tables dominated by short entities, meaning that text-intensive, sentence-heavy tables represent only a modest fraction (8.23%) of the corpus.
- **Exclusion of temporal dynamics and generative auto-regressive prediction**: The benchmark evaluates I.I.D. supervised tasks and omits time-series splits. Furthermore, instruction-tuned autoregressive direct-generation models (e.g., TabuLa) were not benchmarked across all tables due to prohibitive inference latency and serialization sensitivity.
- **Future Directions**: Developing automated, meta-feature-aware routing schemes (such as routing columns via a cardinality threshold CT=30 to LLMs vs. statistical encoders) and exploring specialized manifold learning techniques tailored to mixed-modality tabular geometries.

## Related Work & Insights
- **vs OpenML-CC18 / TabArena / PMLB**: Prior suites either exclude high-cardinality features or rely on pre-engineered numerical encodings; STRABLE establishes the first large-scale benchmark treating raw heterogeneous strings as first-class citizens.
- **vs CARTE / TextTabBench / MulTaBench**: Whereas CARTE focuses on curated entity retrieval and TextTabBench covers only 13 text-heavy datasets, STRABLE spans 108 diverse datasets across 8 application fields with a comprehensive six-type string taxonomy.
- **vs End-to-End Tabular Learners (TabSTAR / ConTextTab)**: Demonstrates that current end-to-end architectures struggle with representation balance, proving that decoupled modular pipelines remain the practical gold standard on the Pareto frontier.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic benchmark and taxonomy for tabular machine learning with raw heterogeneous strings, filling a major gap in the literature.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated 445 pipelines across 108 real-world datasets spanning 842 compute days, backed by exhaustive ablations and formal statistical theory.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid, cohesive exposition bridging empirical machine learning, geometric embedding analysis, and mathematical rank convergence.
- Value: ⭐⭐⭐⭐⭐ Delivers indispensable empirical and theoretical guidelines on when and how to deploy language models on tabular data.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy](ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy.md)
- [\[NeurIPS 2026\] MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better Machine Learning Systems](https://en.papernotes.org/NeurIPS2026/others/mls_bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_bett/)
- [\[NeurIPS 2026\] Project Auto-World: Towards Automated Benchmarking of Neural Relational Reasoners](https://en.papernotes.org/NeurIPS2026/llm_evaluation/project_auto_world_towards_automated_benchmarking_of_neural_relational/)
- [\[NeurIPS 2026\] inference-time refinement closes the synthetic-real gap in tabular diffusion](https://en.papernotes.org/NeurIPS2026/generative_models/inference_time_refinement_closes_the_synthetic_real_gap_in_tabular_diffusion/)
- [\[NeurIPS 2026\] TabDLM: Free-Form Tabular Data Generation via Joint Numerical–Language Diffusion](https://en.papernotes.org/NeurIPS2026/generative_models/tabdlm_free-form_tabular_data_generation_via_joint_numericallanguage_diffusion/)

</div>

<!-- RELATED:END -->
