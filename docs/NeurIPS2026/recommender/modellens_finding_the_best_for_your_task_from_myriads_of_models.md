---
title: >-
  [Paper Note] ModelLens: Finding the Best for Your Task from Myriads of Models
description: >-
  [NeurIPS 2026][Recommender Systems][Model Recommendation] Introduces ModelLens, a metric-aware ranking framework that learns an implicit capability atlas from 1.62M leaderboard interactions, decoupling structural scaling priors from fine-grained residual interactions to achieve zero-shot model recommendation without executing candidate forward passes on target datasets.
tags:
  - NeurIPS 2026
  - "Recommender Systems"
  - Model Recommendation
  - Transferability Estimation
  - Model Routing
  - Collaborative Ranking
date: 2026-10-30
content_hash: 4cf438dbf80c0918
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/recommender/modellens_finding_the_best_for_your_task_from_myriads_of_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/recommender/modellens_finding_the_best_for_your_task_from_myriads_of_models/) for clean math rendering, diagrams, and cross-venue search.

# ModelLens: Finding the Best for Your Task from Myriads of Models

**Web**: [https://en.papernotes.org/NeurIPS2026/recommender/modellens_finding_the_best_for_your_task_from_myriads_of_models/](https://en.papernotes.org/NeurIPS2026/recommender/modellens_finding_the_best_for_your_task_from_myriads_of_models/)  

> English edition / 英文版

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07075](https://arxiv.org/abs/2605.07075)  
**OpenReview**: [https://openreview.net/forum?id=aorWdSFrIh](https://openreview.net/forum?id=aorWdSFrIh)  
**Code**: [https://github.com/luisrui/ModelLens.git](https://github.com/luisrui/ModelLens.git)  
**Area**: Recommender Systems  
**Keywords**: Model Recommendation, Transferability Estimation, Model Routing, Collaborative Ranking, Cross-Task Generalization

## TL;DR
Introduces ModelLens, the first open-world model recommendation framework that learns a latent capability atlas from 1.62M public leaderboard records, additively decoupling structural scaling priors from task-specific residual interactions to accurately rank unseen models on unseen datasets without requiring candidate forward passes.

## Background & Motivation
Open-source machine learning repositories such as Hugging Face now host hundreds of thousands of pretrained models across diverse architectures, parameter scales, and modalities. When practitioners encounter a new dataset or downstream task, deciding which model to adopt or fine-tune has become an overwhelming challenge. In current industrial practice, teams rely primarily on expensive ad-hoc benchmark trials or practitioner heuristics, neither of which scales as repositories continue to expand exponentially.

Existing paradigms suffer from fundamental structural limitations when deployed in open-world model ecosystems. Automated machine learning (AutoML) and instance-level model routing presuppose a small, pre-curated pool of candidate models (typically 3 to 10), failing to cover the sheer breadth of open hubs. Meanwhile, transferability estimation (TE) methods are pool-agnostic but demand per-candidate forward passes on the target dataset to extract feature representations or class separability metrics, incurring prohibitive computational overhead when ranking tens of thousands of candidates. Furthermore, real-world evaluations are profoundly heterogeneous: distinct task families employ non-comparable metrics (e.g., Accuracy, F1, BLEU, ROUGE, or CIDEr), preventing straightforward scalar score aggregation across disparate benchmarks.

The authors propose that the millions of scattered, heterogeneous model evaluation records across public leaderboards trace out an implicit, highly structured capability atlas. Rather than noise, these interaction patterns encode mutual compatibility between model architectures and task demands. **Core idea: formulate open-world model recommendation as a metric-aware ranking problem over large-scale model–dataset interactions, additively decomposing predictable structural scaling priors from context-dependent residual affinities, reinforced by ID Dropout to achieve accurate zero-shot ranking on unseen models and datasets without any candidate forward passes.**

## Method

### Overall Architecture
ModelLens takes candidate model metadata (tokenized name, text description, parameter size bucket, and architecture family), target dataset metadata (description), and evaluation context (task category and evaluation metric) as input, producing a predicted performance ranking over all candidates. Crucially, it consumes no forward-pass activations, gradients, or feature vectors from the target dataset.

The system processes inputs through three main stages: multi-view entity representation extraction, additive decomposition into structural prior and residual interaction scores, and multi-objective optimization with ID Dropout. Candidate models and target datasets are projected into composite representations. A dedicated structural prior network models global scaling and architectural trends, while a deep residual backbone models fine-grained, metric-dependent compatibility.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Model Metadata, Dataset Description, Evaluation Context (t, μ)"] --> Feat["Multi-View Entity Representations & Feature Concatenation<br/>ID Dropout for Cold-Start Generalization"]
    Feat --> Prior["Structural Prior Network MLP_prior<br/>Global Scaling Law & Architectural Family Prior"]
    Feat --> Residual["Residual Interaction Network MLP_backbone<br/>Cross-Context Attention & Fine-Grained Specialization"]
    Prior --> Fusion["Additive Score Fusion & Temperature Scaling<br/>s = (s_residual + s_prior) / max(τ, ε)"]
    Residual --> Fusion
    Residual --> Point["Auxiliary Pointwise Head z^<br/>Standardized Score Calibration"]
    Fusion --> Loss["Multi-Objective Joint Supervised Optimization<br/>Listwise Plackett-Luce + Pairwise BPR + Pointwise MSE"]
```

### Key Designs

**1. Multi-View Entity Representation & ID Dropout: Balancing Memorization and Zero-Shot Cold-Start Generalization**

To handle the continuous arrival of newly released models and unbenchmarked datasets, relying solely on learned categorical IDs leads to catastrophic failure on new entities, whereas relying purely on text descriptions risks semantic drift (for instance, retrieving text classification models like DeBERTa-MNLI for multimodal benchmarks like MMMU). ModelLens builds a composite representation $\mathbf{h}_m = [\mathbf{e}_m^{\mathrm{id}} \,\|\, \mathbf{e}_m^{\mathrm{name}} \,\|\, \mathbf{e}_m^{\mathrm{desc}}]$ combining a learned entity ID embedding, a subword-tokenized name embedding, and a frozen semantic text embedding from a pretrained sentence encoder. Target datasets are similarly represented as $\mathbf{h}_d = [\mathbf{e}_d^{\mathrm{id}} \,\|\, \mathbf{e}_d^{\mathrm{desc}}]$. During training, an independent Bernoulli ID Dropout mechanism replaces $\mathbf{e}_m^{\mathrm{id}}$ and $\mathbf{e}_d^{\mathrm{id}}$ with shared learnable $[\textsc{unk}]$ tokens with probabilities $p_m$ and $p_d$. This dual-regime training compels the shared network to simultaneously exploit collaborative memorization when IDs are present and semantic reasoning over names and descriptions when IDs are withheld, enabling seamless zero-shot cold-start inference at test time.

**2. Additive Decomposition of Structural Prior & Residual Interaction: Disentangling Neural Scaling Laws from Task Specialization**

Model performance follows global neural scaling laws where larger parameter counts and newer foundational architectures hold broad advantages; however, individual models exhibit sharp fine-grained affinities across specific task types and evaluation metrics. Conflating these two dynamics within a monolithic interaction model causes severe optimization instability. ModelLens decouples them via an additive scoring function. A lightweight structural network $\mathrm{MLP}_{\mathrm{prior}}$ maps model size bucket embeddings $\mathbf{e}_m^{\mathrm{size}}$ and architecture family embeddings $\mathbf{e}_m^{\mathrm{fam}}$ directly to an intrinsic capability prior:
$$s_{\mathrm{prior}}(m) = \mathrm{MLP}_{\mathrm{prior}}\!\bigl([\,\mathbf{e}_{m}^{\mathrm{size}}\;\|\;\mathbf{e}_{m}^{\mathrm{fam}}\,]\bigr)$$
Concurrently, the full concatenation of model, dataset, task type $\mathbf{e}_t$, and metric $\mathbf{e}_\mu$ embeddings is fed into $\mathrm{MLP}_{\mathrm{backbone}}$ to predict a residual affinity $s_{\mathrm{residual}} = \mathbf{w}_{\mathrm{pair}}^{\top}\mathbf{h}$. The final compatibility score is scaled by a learnable temperature $\tau$:
$$\tilde{s}(m, d, t, \mu) = \frac{s_{\mathrm{residual}}(m, d, t, \mu) + s_{\mathrm{prior}}(m)}{\max(\tau, \epsilon)}$$
This architectural split allows the interaction backbone to focus entirely on task-specific alignment and metric discrepancies without wasting capacity relearning the generic principle that larger models generally outperform smaller ones.

**3. Multi-Objective Joint Optimization: Unifying Listwise Ranking, Pairwise Preferences, and Calibrated Pointwise Regression**

Because evaluation records span heterogeneous metrics that cannot be compared directly across datasets, ModelLens groups training records into evaluation cohorts $g = (d, t, \mu)$ and standardizes raw scores via group-level z-score normalization to obtain standardized targets $z(m, d)$. The network is supervised by a tri-partite objective: globally, a Plackett-Luce listwise likelihood loss $\mathcal{L}_{\mathrm{list}}$ optimizes the full permutation likelihood over ground-truth model sequences; locally, sampled pairs of winning and losing models are penalized via Bayesian Personalized Ranking (BPR) loss $\mathcal{L}_{\mathrm{pair}}$ to enforce sharp margins:
$$\mathcal{L}_{\mathrm{pair}} = \mathbb{E}\!\left[-\log\sigma\!\bigl(\tilde{s}(m^{+}, d) - \tilde{s}(m^{-}, d)\bigr)\right]$$
Additionally, an auxiliary pointwise mean squared error loss $\mathcal{L}_{\mathrm{point}} = \mathbb{E}[(\hat{z}(m, d) - z(m, d))^2]$ anchors the shared representation to standardized absolute performance levels. Combining all three objectives guarantees robust global top-heavy ranking while maintaining calibrated capability predictions.

## Key Experimental Results

### Main Results
The authors evaluated ModelLens on a benchmark compiled from Hugging Face, Open LLM Leaderboard, and PapersWithCode comprising 1.62M evaluation records over 47K models and 9.6K datasets. The table below reports ranking performance across Performance Completion (2,967 datasets), New Datasets cold-start (609 held-out datasets), and New Models cold-start (375 held-out models), evaluated via Kendall's weighted $\tau_w$, NDCG@K, Hit@K, and Recall@K:

| Evaluation Setting | Method | Weighted $\tau_w$ | NDCG@1 | Hit@10 | Rec@10 | NDCG@30 | Hit@30 |
|---|---|---|---|---|---|---|---|
| **Performance Completion** (2,967 datasets) | **ModelLens (Ours)** | **0.868** | **0.954** | **0.521** | **0.452** | **0.974** | **0.840** |
| Performance Completion | ZAP | 0.763 | 0.903 | 0.517 | 0.369 | 0.937 | 0.807 |
| Performance Completion | Task2Vec | 0.417 | 0.847 | 0.361 | 0.315 | 0.884 | 0.646 |
| Performance Completion | Model Size (Baseline) | -0.021 | 0.625 | 0.129 | 0.167 | 0.775 | 0.415 |
| Performance Completion | Model Popularity (Baseline) | -0.035 | 0.716 | 0.078 | 0.071 | 0.724 | 0.213 |
| **New Datasets Cold-Start** (609 datasets) | **ModelLens (Ours)** | **0.745** | **0.910** | **0.456** | **0.303** | **0.962** | **0.666** |
| New Datasets Cold-Start | ZAP | 0.253 | 0.852 | 0.189 | 0.270 | 0.870 | 0.543 |
| New Datasets Cold-Start | Task2Vec | 0.227 | 0.691 | 0.221 | 0.129 | 0.817 | 0.365 |
| New Datasets Cold-Start | Model Size (Baseline) | 0.059 | 0.621 | 0.117 | 0.190 | 0.780 | 0.430 |
| **New Models Cold-Start** (375 models) | **ModelLens (Ours)** | **0.402** | **0.929** | **0.137** | **0.210** | **0.932** | **0.412** |
| New Models Cold-Start | ZAP | 0.307 | 0.884 | 0.072 | 0.165 | 0.920 | 0.299 |
| New Models Cold-Start | Task2Vec* | 0.078 | 0.844 | 0.109 | 0.139 | 0.879 | 0.310 |

In downstream instance-level model routing across five QA benchmarks (NQ, PopQA, HotpotQA, Musique, Bamboogle), replacing standard static model pools with ModelLens-recommended candidates under identical inference budget constraints significantly boosted routing accuracy: KNNRouter exact match improved from 0.227 to 0.411 (+81.1%), while Router-R1 exact match increased from 0.355 to 0.482 (+35.8%).

### Ablation Study
The table below details the ablation over the three supervision objectives under the New Datasets cold-start evaluation setting:

| Experimental Configuration | Active Losses | $\tau_w$ | NDCG@1 | Hit@1 | NDCG@10 | Hit@10 | NDCG@30 | Description / Observation |
|---|---|---|---|---|---|---|---|---|
| **Full Model** | $\mathcal{L}_{\mathrm{list}} + \mathcal{L}_{\mathrm{pair}} + \mathcal{L}_{\mathrm{point}}$ | **0.745** | **0.910** | **0.266** | **0.951** | **0.456** | **0.962** | Full multi-objective optimization, achieving peak accuracy |
| w/o Pointwise Loss | $\mathcal{L}_{\mathrm{list}} + \mathcal{L}_{\mathrm{pair}}$ | 0.728 | 0.897 | 0.126 | 0.935 | 0.419 | 0.950 | Hit@1 drops significantly due to uncalibrated score magnitudes |
| w/o Pairwise Loss | $\mathcal{L}_{\mathrm{list}} + \mathcal{L}_{\mathrm{point}}$ | 0.703 | 0.896 | 0.080 | 0.930 | 0.405 | 0.942 | Local discriminative margins degrade, reducing top-1 accuracy |
| w/o Listwise Loss | $\mathcal{L}_{\mathrm{pair}} + \mathcal{L}_{\mathrm{point}}$ | 0.632 | 0.892 | 0.223 | 0.906 | 0.322 | 0.912 | Global ranking structure collapses, $\tau_w$ plunges by 0.113 |
| Only Pairwise Loss | $\mathcal{L}_{\mathrm{pair}}$ | 0.591 | 0.885 | 0.015 | 0.900 | 0.308 | 0.908 | Severely underperforms without listwise and pointwise grounding |
| Only Listwise Loss | $\mathcal{L}_{\mathrm{list}}$ | 0.649 | 0.891 | 0.013 | 0.901 | 0.294 | 0.924 | Fails to resolve fine-grained pairwise top-candidate distinctions |

### Key Findings
- **Listwise Likelihood is the Dominant Supervision Signal**: Eliminating the listwise loss $\mathcal{L}_{\mathrm{list}}$ precipitates the steepest performance drop ($\tau_w$ falls from 0.745 to 0.632), proving that permutation-level global structure is essential when learning across broad model cohorts.
- **Structural Priors Prevent Semantic False-Positives**: Simple heuristic baselines such as model size or download popularity yield negative ranking correlations ($\tau_w \approx -0.03$). In contrast, ModelLens's learned prior explicitly captures non-linear scaling curves while the residual branch filters out spurious textual associations.
- **Upstream Pool Quality Multiplies Downstream Routing Gains**: Across all tested routers, substituting baseline pools with ModelLens-curated candidates boosted task accuracy by 21% to 81% without modifying router architectures, demonstrating that dataset-level model selection and query-level routing operate orthogonally and synergistically.

## Highlights & Insights
- **Repurposing Leaderboard Trails as Self-Supervised Graphs**: Unifies noisy, fragmented, multi-metric leaderboard evaluations into an implicit bipartite interaction graph, extracting high-quality supervision without requiring manual benchmark annotation.
- **Decoupled Structural Prior and Contextual Interaction**: Explicitly assigns global neural scaling patterns to a shared parametric structural prior, freeing the deep interaction backbone to focus entirely on task-specific and metric-dependent adaptations.
- **Inference-Free Real-Time Recommendation**: Completely eliminates the necessity of running candidate forward passes over target datasets, reducing recommendation latency from hours or GPU-days to milliseconds of lightweight embedding lookups.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Leaderboard entries aggregate evaluations under heterogeneous experimental setups (e.g., zero-shot, few-shot prompting, and fine-tuning), and missing model-card descriptions introduce noise into subword and semantic text embeddings.
- **Self-Identified Limitations**: When newly released models inhabit niche domains without comprehensive documentation, the model gracefully degrades toward its structural size prior; furthermore, system-level constraints such as KV cache memory footprint, context window limits, and throughput trade-offs are not yet explicitly modeled.
- **Future Improvements**: Lightweight statistical representations of target dataset samples could be incorporated as optional inputs, while multi-objective Pareto optimization could balance accuracy predictions against hardware memory budgets.

## Related Work & Insights
- **vs. Transferability Estimation (LogME / Task2Vec / Model-Spider)**: Traditional TE approaches mandate running forward passes for every candidate model on the target dataset to extract features or Hessian approximations, which is computationally intractable for 47K models. ModelLens achieves higher average ranking correlation ($\tau_w = 0.369$ vs. LogME's 0.229) on standard vision benchmarks with zero forward-pass compute.
- **vs. Model Routers (RouteLLM / Router-R1)**: Existing routers focus strictly on dispatching individual queries among a fixed pool of 3 to 5 models. ModelLens addresses the prerequisite upstream problem of selecting which models should populate the candidate pool, enabling a complete hierarchical model deployment pipeline.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the open-world model recommendation problem and transforms public leaderboard interaction logs into a learnable capability atlas.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested on 1.62M evaluation records across 47K models and 9.6K datasets, covering completion, cold-start, transferability benchmarks, and downstream routing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulation of prior/residual decomposition, precise ablation analyses, and well-structured motivation.
- Value: ⭐⭐⭐⭐⭐ Highly pragmatic for real-world AI engineering, delivering an inference-free model selection system that dramatically reduces exploration costs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Platonic Task Arithmetic](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/platonic_task_arithmetic/)
- [\[NeurIPS 2026\] Multi-Armed Bandits with Best-Action Queries](https://en.papernotes.org/NeurIPS2026/learning_theory/multi_armed_bandits_with_best_action_queries/)
- [\[NeurIPS 2026\] Tail Competition Explains Scaling in Best-of-N Sampling for Verifiable Problems](https://en.papernotes.org/NeurIPS2026/learning_theory/tail_competition_explains_scaling_in_best-of-n_sampling_for_verifiable_problems/)
- [\[NeurIPS 2026\] To Align or Not To Align: Check Your COMPASS Before You Train](https://en.papernotes.org/NeurIPS2026/learning_theory/to_align_or_not_to_align_check_your_compass_before_you_train/)
- [\[NeurIPS 2026\] Nearly Optimal Fixed-Confidence Best-Arm Identification with 1-Bit Feedback](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/nearly_optimal_fixed_confidence_best_arm_identification_with_1_bit_feedback/)

</div>

<!-- RELATED:END -->
