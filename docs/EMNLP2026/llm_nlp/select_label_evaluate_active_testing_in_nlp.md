---
title: >-
  [Paper Note] Select, Label, Evaluate: Active Testing in NLP
description: >-
  [EMNLP 2026][LLM/NLP][Active Testing] Formalizes the first Active Testing framework for NLP, introducing multi-head attention Agreement sampling and Horvitz-Thompson unbiased estimation with an adaptive stopping criterion to cut test annotation costs by up to 95% while keeping performance estimation error under 1%.
tags:
  - "EMNLP 2026"
  - "LLM/NLP"
  - "Active Testing"
  - "Model Evaluation"
  - "Unbiased Estimation"
  - "Cross-lingual Transfer"
  - "Sample Efficiency"
date: 2026-11-10
content_hash: 2e8298bcf2f6d67c
---

# Select, Label, Evaluate: Active Testing in NLP

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1160/)  
**Code**: [https://github.com/amazon-science/NLPActiveTesting](https://github.com/amazon-science/NLPActiveTesting)  
**Area**: LLM/NLP  
**Keywords**: Active Testing, Model Evaluation, Unbiased Estimation, Cross-lingual Evaluation, Minority Class Detection  

## TL;DR
This paper introduces the first formal Active Testing framework in NLP, presenting an unsupervised multi-head attention disagreement sampling strategy (Agreement), Horvitz-Thompson unbiased estimation, and an adaptive stopping rule that reduces test set human annotation burdens by up to 95% while bounding model evaluation error within 1% of the full test set.

## Background & Motivation
Natural Language Processing has witnessed rapid progress with large language models attaining unprecedented performance across text classification, question answering, and abstractive summarization. Nevertheless, rigorous model development and validation remain severely bottle-necked by the steep financial expense and labor-intensive duration required to acquire high-quality test annotations. Unlike model training pipelines where loss functions can tolerate moderate noise, benchmark evaluation demands pristine, low-error ground-truth labels to serve as definitive standards for scientific benchmarking and industrial deployments. In specialized technical domains such as clinical text processing or specialized financial analysis, obtaining exhaustive annotations requires certified human experts, rendering full test set labeling prohibitively costly and unscalable.

While Active Learning has been extensively studied to reduce data requirements for model training, the systematic application of active sample selection to test set evaluation in NLP remains largely unexplored. Active Learning and Active Testing pursue fundamentally divergent mathematical objectives: Active Learning queries instances to maximally reduce expected model generalization error by identifying points of high epistemic uncertainty, whereas Active Testing evaluates a fixed, frozen predictor by curating a minimal informative subset to estimate its true full-set performance without statistical bias. Directly deploying Active Learning heuristics or computer vision techniques introduces non-trivial sampling biases, and existing importance-weighted estimators such as PURE and LURE suffer from severe theoretical breakdowns on bounded discrete NLP metrics (e.g., Accuracy $\in [0, 1]$), frequently yielding absurd overestimations exceeding 1.0.

To overcome these structural bottlenecks, this work establishes the first systematic framework for Active Testing in NLP. The framework tackles the dual challenge of selectively sampling informative test instances from unlabeled embedding manifolds without label guidance and provably removing selection bias through rigorous statistical estimators. Furthermore, it addresses the pervasive limitation of prior methods that require a rigid pre-defined sample budget by introducing an automated stopping criterion. **Core idea: Formulate an active testing paradigm for NLP utilizing multi-head attention disagreement (Agreement) for unsupervised sample acquisition, paired with Horvitz-Thompson inverse probability weighting and an adaptive convergence-based stopping rule to achieve unbiased model performance estimation at a fraction of full-set annotation costs.**

## Method

### Overall Architecture
The framework executes an end-to-end active testing workflow (Pipeline 1) operating on an unlabeled test candidate pool $X$ of size $N$, a target black-box evaluation model $f$, and an optional annotation budget $B$. Initially, dense textual representations are extracted across all candidate samples using a frozen pretrained encoder, and the predictor's predictions $\hat{y}_i = f(x_i)$ are precomputed and cached. Next, the active query strategy scores each unannotated candidate instance based on semantic dispersion or representation variance without requiring ground-truth supervision; top-ranked instances are iteratively selected to form the active subset $X_A$ and dispatched to human annotators for label acquisition. Finally, the evaluation engine computes performance metrics (such as Accuracy, Precision, Recall, or ROUGE) via an Inverse Probability Weighted (Horvitz-Thompson) estimator. When operating with the adaptive stopping criterion, the algorithm continuously tracks the empirical convergence between the unbiased estimate and the unweighted random baseline, halting annotation automatically as soon as statistical stability is attained.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabeled Test Pool & Target Model"] --> B["Multi-Head Attention Disagreement Sampling (Agreement)"]
    B --> C["Inverse Probability Weighted Unbiased Evaluation (Horvitz-Thompson)"]
    C --> D["Adaptive Budget-Free Stopping Criterion (Adaptive Stopping)"]
    D -->|Tolerance Not Met| B
    D -->|Error Gap Converged| E["Final Unbiased Performance Metric at Minimal Cost"]
```

### Key Designs

**1. Multi-Head Attention Disagreement Sampling (Agreement): Unsupervised Informational Scoring Independent of Ground-Truth Supervision**
Traditional active acquisition baselines such as Surrogate Random Forest or RBF-SVM methods suffer from severe cold-start instability because they require iteratively fitting auxiliary classifiers on accumulating labeled examples, incurring high latency and label dependency. To resolve this, the authors design the Agreement strategy, which operates completely without label feedback. Unlabeled text inputs are initially transformed into contextual token representations via a frozen pretrained language model (e.g., BERT). These hidden states are then forwarded into an independent, lightweight multi-head self-attention module configured with 8 heads, without needing domain task fine-tuning. For each sample, the acquisition score measures the variance of token-to-token attention weights across the 8 heads: at each token position $t$, the distribution over all target tokens is extracted per head, the cross-head variance matrix is computed, and values are averaged across all sequence positions to produce a single scalar uncertainty score. Unselected instances are ranked in descending order of this attention variance. This captures intrinsic structural and semantic ambiguity across representational subspaces, allowing high-disagreement samples to be prioritized without coupling to downstream predictor internals.

**2. Inverse Probability Weighted Unbiased Evaluation (Horvitz-Thompson): Eliminating Selection Bias and Preventing Metric Boundedness Breakdown**
Because active testing preferentially selects non-uniform samples, the empirical sample mean exhibits strong selection bias with respect to the true test distribution. While prior literature in computer vision deployed PURE and LURE estimators on continuous regression losses, analytical derivations in this work demonstrate that both PURE and LURE break down when applied to bounded metrics like classification accuracy: assuming an idealized full-accuracy case on $N=500$ with budget $B=450$, PURE and LURE produce impossible estimates of $1.898$ and $1.724$ respectively. To restore statistical validity, the authors implement the Horvitz-Thompson inverse probability weighted estimator:
$$\hat{M} = \frac{1}{B} \sum_{i=1}^B \frac{M(f(x_i), y_i)}{N q_i}$$
where $q_i = q(x_i; X_{1:i-1}, X)$ denotes the marginal inclusion probability of querying instance $x_i$ given prior selections, and $w_i = \frac{1}{N q_i}$ represents the importance weight. The authors prove that for any non-zero inclusion probabilities $q_i > 0$, the estimator is strictly unbiased ($\mathbb{E}[\hat{M}] = M$) with variance decaying as $\mathcal{O}(1/B)$. For macro-averaged ROUGE-N in summarization, the per-example formulation is integrated analogously. For Precision and Recall, to avoid ratio-of-expectation distortion where importance weighting cannot be naively placed in both numerator and denominator, the authors anchor the denominator to the predicted and true instance counts of the full test set and weight only the true-positive counts.

**3. Adaptive Budget-Free Stopping Criterion (Adaptive Stopping): Dynamic Convergence Monitoring Without Predefined Labeling Quotas**
Existing active testing paradigms require practitioners to predefine a static budget $B$, forcing the annotation pipeline to exhaust all allocated queries regardless of whether sufficient evaluation certainty has already been reached. In practice, full test performance $M(X_F)$ is inaccessible during testing; hence, the authors establish an adaptive stopping rule based on the empirical gap between the unbiased Horvitz-Thompson estimate $\hat{M}$ and the unweighted sample mean $\hat{M}_{\text{random}}$. Formally, Proposition 3.1 guarantees that as the active set thoroughly covers the data distribution and budget $B \to N$, the estimator gap converges in probability to zero: $\hat{M}_{\text{random}} - \hat{M} \xrightarrow{P} 0$. By monitoring $| \hat{M}^{(t)} - \hat{M}^{(t)}_{\text{random}} |$ dynamically after each sample annotation, the procedure terminates automatically when the sliding absolute divergence falls below a user-specified precision tolerance $\tau$ (e.g., $\tau = 0.01$). This eliminates wasted labeling budget on easy-to-evaluate models while guaranteeing high-fidelity convergence.

## Key Experimental Results

### Benchmark & Evaluation Protocol
The benchmark encompasses 18 diverse datasets spanning text classification (12 datasets including AG's News, Banking77, DBPedia, FNC-1, QNLI, SST-2, TREC-6, IMDB, PubMed, Emotion, Rotten, Multilingual), POS tagging (UD-ATIS, UD-EWT), NER (WikiNeural, Universal NER), and summarization (CNN, XLSum). Predictors include frontier LLMs (Claude Sonnet 4.5, Amazon Nova Pro, Qwen) and task-tuned discriminative encoders (fine-tuned BERT, DeBERTa, CNER, UNER). Embeddings are benchmarked across MTEB leaders (BERT, DistilBERT, Qwen, Stella). Human annotation pricing is benchmarked at $\$0.02$ per sample following commercial industry standards (LabelYourData).

### Main Results: Estimation Error and Labeling Expenditure Across Budgets
Under the default setup pairing Qwen embeddings with Claude Sonnet 4.5, active testing demonstrates dramatic sample efficiency, approximating the full test set accuracy ($X_F$) with negligible estimation error.

| Dataset | Budget $B$ / Protocol | Agreement Error | Random Error | Surrogate-SVM Error | Active Cost ($) | Full Test Cost ($) |
|---|---|---|---|---|---|---|
| IMDB (N=25,000) | $B = 100$ (0.4%) | **0.0075** | 0.0125 | 0.0143 | $2.00 | $500.00 |
| IMDB (N=25,000) | $B = 500$ (2.0%) | **0.0038** | 0.0058 | 0.0052 | $10.00 | $500.00 |
| IMDB (N=25,000) | $B = 900$ (3.6%) | **0.0034** | 0.0049 | 0.0041 | $18.00 | $500.00 |
| QNLI (N=5,463) | $B = 100$ (1.8%) | **0.0146** | 0.0382 | 0.0275 | $2.00 | $109.26 |
| QNLI (N=5,463) | $B = 500$ (9.1%) | **0.0062** | 0.0135 | 0.0094 | $10.00 | $109.26 |
| QNLI (N=5,463) | $B = 900$ (16.5%) | **0.0041** | 0.0078 | 0.0055 | $18.00 | $109.26 |
| UD-EWT (POS) | $B = 100$ (5.0%) | **0.0082** | 0.0210 | 0.0165 | $2.00 | $41.54 |

When the adaptive stopping criterion is engaged ($\tau = 0.01$), Agreement terminates after annotating merely 50 samples on IMDB (costing $\$1.00$, elapsed time $5.49$ seconds), avoiding 950 annotations relative to $B=1000$. On QNLI, Agreement terminates at 100 samples (costing $\$2.00$, elapsed time $5.05$ seconds), saving 900 annotations and achieving a $>50\times$ financial saving compared to the full test set.

### Ablation Study: Sensitivity to Attention Heads and Attention Weights
On IMDB, ablations investigate the impact of attention head configurations (4, 8, 16 heads) and evaluate substituting the randomly initialized attention layer with pretrained attention maps from the final layer of BERT (measuring absolute Accuracy estimation error).

| Configuration | $B = 100$ Error | $B = 500$ Error | $B = 900$ Error | Findings & Analysis |
|---|---|---|---|---|
| Agreement (4 Heads) | $0.0084 \pm 0.0058$ | $0.0047 \pm 0.0034$ | $0.0039 \pm 0.0021$ | Fewer heads slightly constrain variance capture |
| **Agreement (8 Heads, Default)** | $\mathbf{0.0075 \pm 0.0062}$ | $\mathbf{0.0037 \pm 0.0039}$ | $\mathbf{0.0034 \pm 0.0025}$ | Optimal estimation error and compute tradeoff |
| Agreement (16 Heads) | $0.0077 \pm 0.0066$ | $0.0038 \pm 0.0034$ | $\mathbf{0.0034 \pm 0.0026}$ | Robust stability with negligible head sensitivity |
| BERT Last-Layer Attention | $0.0146 \pm 0.0015$ | $0.0038 \pm 0.0003$ | $0.0038 \pm 0.0006$ | Random initialization yields superior low-budget diversity |

### Key Findings
- **Enormous Annotation Reduction**: Across 18 datasets, Active Testing consistently achieves $90\%–95\%$ annotation reductions while keeping absolute performance estimation error well within the target $1\%$ ($0.01$) tolerance. On the UD-EWT POS tagging benchmark, a $95\%$ reduction is achieved with $<1\%$ estimation error.
- **Superiority of Agreement Under Scarcity**: Under severe labeling constraints ($B \le 100$), Agreement consistently outperforms both uniform Random sampling and Surrogate-SVM. Computationally, Agreement completes selection in $\sim 5$ seconds, whereas Surrogate-SVM incurs hundreds of seconds due to repeated SVM retraining.
- **Minority Class Discovery**: Formulating minority sample discovery as a retrieval task on highly skewed benchmarks (Emotion, PubMed) demonstrates that Agreement reliably uncovers rare failure modes. On PubMed with $B=100$, Agreement achieves an F1 of $0.096$, exceeding the Random baseline ($0.041$) by over $2.3\times$.
- **Cost-Aware Multilingual Allocation**: In multilingual testing where per-sample costs differ across languages, incorporating language cost priors (e.g., $p=0.6$ favoring cheaper English over Italian) reduces total labeling expenditures by over $40\%$ while maintaining evaluation accuracy within $1\%$ of balanced sampling.

## Highlights & Insights
- **First Systematic NLP Active Testing Formulation**: Formally separates active testing objectives (evaluating a fixed model without bias) from active learning (training optimization), introducing a rigorous framework for NLP practitioners.
- **Label-Free Attention Disagreement Metric**: The multi-head variance mechanism requires zero ground-truth feedback and zero coupling with the target model, resolving cold-start delays and retraining overhead.
- **Corrected Failure Modes of Prior Estimators**: Diagnosed and mathematically demonstrated why prior visual estimators (PURE/LURE) fail on bounded NLP metrics like Accuracy, establishing the Horvitz-Thompson formulation as the rigorous standard.

## Limitations & Future Work
- **Static Predictor and Pool Assumption**: Assumes a stationary evaluation pool and a fixed predictor; scenarios involving streaming drift or dynamically evolving benchmarks were not investigated.
- **Cross-Lingual Semantic Transferability**: Multilingual cost optimization hinges on cross-lingual feature alignment and shared vocabularies; severe linguistic disparities could potentially introduce distribution shift in estimation.
- **Future Directions**: Authors highlight extending active testing to continuous model evaluation leaderboards, multi-turn conversational agents, and generative LLM-as-a-judge alignment auditing.

## Related Work & Insights
- **vs Kossen et al. (2021) / Farquhar et al. (2021)**: Pioneers established active testing in computer vision using PURE/LURE; this paper exposes their invalidity on bounded accuracy metrics in NLP, introduces the attention-based Agreement strategy, and formulates an adaptive stopping rule.
- **vs Rauch et al. (2025) (Active Learning)**: Examined how text embedding quality dictates active learning for model training; this work focuses on evaluating frozen models without data retraining.
- **vs Li et al. (2025) / Zhang et al. (2025)**: Evaluated benchmark prompt pruning using prompt dependencies or historical model leaderboards; this paper requires no historical records or dependency graphs, estimating ground-truth metrics directly on unlabeled test sets.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First comprehensive active testing framework in NLP, introducing label-free Agreement sampling and adaptive stopping.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 18 datasets, 4 tasks, 4 embedding extractors, multiple LLMs, and formal mathematical proofs.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured, mathematically sound, providing concrete counter-examples and clear empirical visualizations.
- Value: ⭐⭐⭐⭐⭐ Immediate practical utility for reducing costly LLM evaluation and human benchmark annotation overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Scaling Up Active Testing to Large Language Models](../../NeurIPS2025/llm_nlp/scaling_up_active_testing_to_large_language_models.md)
- [\[CVPR 2026\] LLM-Guided Probabilistic Fusion for Label-Efficient Document Layout Analysis](../../CVPR2026/llm_nlp/llm-guided_probabilistic_fusion_for_label-efficient_document_layout_analysis.md)
- [\[ACL 2025\] The Nature of NLP: Analyzing Contributions in NLP Papers](../../ACL2025/llm_nlp/the_nature_of_nlp_analyzing_contributions_in_nlp_papers.md)
- [\[ACL 2026\] Expect the Unexpected? Testing the Surprisal of Salient Entities](../../ACL2026/llm_nlp/expect_the_unexpected_testing_the_surprisal_of_salient_entities.md)

</div>

<!-- RELATED:END -->
