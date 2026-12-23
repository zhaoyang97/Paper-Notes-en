---
title: >-
  [Paper Note] Federate the Router: Learning Language Model Routers with Sparse and Decentralized Evaluations
description: >-
  [NeurIPS 2026][LLM (Other)][LLM routing] This paper introduces the first federated learning framework for LLM query routing, allowing decentralized clients with sparse and biased local evaluations to collaboratively train parametric MLP and nonparametric K-Means routers to optimize accuracy-cost trade-offs while preserving privacy.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "LLM routing"
  - "federated learning"
  - "sparse evaluations"
  - "MLP router"
  - "K-Means router"
date: 2026-10-30
content_hash: 085828b9c3e596c9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/federate_the_router_learning_language_model_routers_with_sparse_and_decentralize/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/federate_the_router_learning_language_model_routers_with_sparse_and_decentralize/) for clean math rendering, diagrams, and cross-venue search.

# Federate the Router: Learning Language Model Routers with Sparse and Decentralized Evaluations

**Conference**: NeurIPS 2026  
**arXiv**: [2601.22318](https://arxiv.org/abs/2601.22318)  
**OpenReview**: [https://openreview.net/forum?id=MABQINnqfs](https://openreview.net/forum?id=MABQINnqfs)  
**Area**: Optimization  
**Keywords**: large language model routing, federated learning, sparse evaluations, parametric router, nonparametric router  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/federate_the_router_learning_language_model_routers_with_sparse_and_decentralize/](https://en.papernotes.org/NeurIPS2026/optimization/federate_the_router_learning_language_model_routers_with_sparse_and_decentralize/)  

## TL;DR
This paper introduces the first federated learning framework for LLM query routing, enabling decentralized clients to collaboratively train parametric MLP routers and nonparametric K-Means routers using strictly local, sparse, and biased offline query-model evaluation logs, significantly advancing the accuracy-cost Pareto frontier while preserving prompt privacy.

## Background & Motivation
As large language models (LLMs) become pervasive backbones across diverse language-centric applications—such as programming copilot systems, customer service agents, mathematical reasoning, and scientific writing—edge devices and enterprise endpoints facing local compute, memory, and power bottlenecks increasingly access frontier models through remote cloud APIs. However, real-world user queries are intrinsically heterogeneous across tasks and difficulty levels, and available models span a vast spectrum in capabilities and token-based pricing. Routing every prompt to an expensive frontier model incurs prohibitive financial costs, whereas dispatching complex mathematical or reasoning queries to lightweight models leads to unacceptable quality degradations. Consequently, adaptive LLM query routing, which maps each incoming query to the most suitable model under a specified performance-budget tradeoff, is critical for sustainable LLM deployment.

Existing router training pipelines universally rely on centralized, fully observed query-model evaluation datasets, assuming that benchmark queries have been systematically evaluated across all candidate models in the pool. In practical enterprise and consumer environments, this assumption completely collapses: first, real-world prompts frequently encapsulate privacy-sensitive proprietary code, confidential business data, or private conversations that cannot be centralized due to regulatory and compliance constraints. Second, individual clients typically operate within narrow functional domains and evaluate queries against only a tiny, skewed subset of available models (often only a single model per query), leaving many candidate models completely unobserved locally. Training isolated local routers on such sparse, biased data causes severe overfitting, poor query generalization, and high decision variance.

To resolve the tension between decentralized private evaluations and the necessity for collective model coverage, this paper introduces federated learning (FL) into language query routing. Rather than centralizing raw user prompts or API feedback, clients locally fit routing policies and share model parameters or cluster statistics to transfer supervision across semantically related requests. **Core idea: formalize LLM query routing as a decentralized offline policy learning problem, where clients collaboratively train parametric MLP routers and nonparametric K-Means routers to boost effective model coverage and query generalization across heterogeneous distributions without exposing raw private queries, augmented with adaptive personalization to safeguard local performance under extreme non-IID regimes.**

## Method

### Overall Architecture
Given a pool of $M$ language models $\mathcal{M}$, each model $m \in \mathcal{M}$ exhibits an unknown expected accuracy $\text{acc}(\mathbf{x}, m) \in [0, 1]$ and expected token cost $\text{cost}(\mathbf{x}, m) \in [0, c_{\max}]$ for a query embedding $\mathbf{x} = \mathrm{Enc}(s) \in \mathbb{R}^{d_{\text{emb}}}$. The routing objective maximizes the parameterized utility function:
$$U_{\lambda}(\mathbf{x}, m) := \text{acc}(\mathbf{x}, m) - \lambda \cdot \text{cost}(\mathbf{x}, m)$$
where $\lambda \ge 0$ governs the trade-off between response quality and API expenditure. Across a network of $N$ clients, each client $i$ maintains a private offline dataset $\mathcal{D}_i = \{(\mathbf{x}_i^{(j)}, m_i^{(j)}, \widehat{\text{acc}}_i^{(j)}, \widehat{\text{cost}}_i^{(j)})\}_{j=1}^{D_i}$. The crucial practical constraint is that each sample records the outcome of only a single model evaluation $m_i^{(j)}$, with both task domains and model choices exhibiting severe statistical heterogeneity across clients.

The framework implements two complementary routing paradigms: the parametric Federated MLP-Router, which optimizes a deep trunk and multi-model predictor heads via iterative client-server aggregation, and the nonparametric Federated K-Means-Router, which builds a piecewise-constant utility estimator via hierarchical geometric clustering. At inference time, clients can flexibly adjust their operational budget $\lambda$ without retraining either model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Local Private Evaluations<br/>Single-model feedback per query"] --> B["Federated Parametric Optimization<br/>Shared trunk representation & model heads"]
    A --> C["Federated Hierarchical Clustering<br/>Two-stage geometric & statistical aggregation"]
    B --> D["Adaptive Personalization Mixture<br/>Dynamic weighting via local MAE residuals"]
    C --> D
    D --> E["Utility-Maximizing Routing<br/>Select optimal model given tradeoff parameter λ"]
```

### Key Designs

**1. Federated Parametric Optimization: Disentangled Representation and Multi-Head Utility Estimation**

To handle sparse single-model supervision without cross-client prompt leakage, the parametric architecture employs a shared two-layer feedforward trunk $h_{\mathbf{\theta}}(\mathbf{x}) \in \mathbb{R}^{d_h}$ (width 512, with LayerNorm, GELU, and dropout $p=0.1$) that maps query embeddings into a latent representation, topped with $M$ model-specific linear heads predicting accuracy $\mathsf{A}_{\mathbf{\theta}}(\mathbf{x}, m)$ and normalized cost $\mathsf{C}_{\mathbf{\theta}}(\mathbf{x}, m)$. During federated training via FedAvg, participating clients locally compute mean squared error (MSE) gradients on observed (query, model) pairs:
$$\mathcal{L}_i(\mathbf{\theta}) = \frac{1}{|\mathcal{D}_i|} \sum_{(\mathbf{x}, m) \in \mathcal{D}_i} \left[ (\widehat{\text{acc}}(\mathbf{x}, m) - \mathsf{A}_{\mathbf{\theta}}(\mathbf{x}, m))^2 + (\widehat{\text{cost}}(\mathbf{x}, m) - \mathsf{C}_{\mathbf{\theta}}(\mathbf{x}, m))^2 \right]$$
The server periodically aggregates client parameters via dataset-weighted averaging. Through collaborative updates, the shared trunk captures universal query semantics, while unobserved model heads on client $i$ receive gradient updates transferred from peer clients. Under standard smoothness and bounded variance assumptions with learning rate $\eta = \Theta(\sqrt{N/(\tau T)})$, the optimization converges at rate:
$$\min_{t \in \{1,\dots,T\}} \mathbb{E}\left[\|\nabla \mathcal{L}(\mathbf{\theta}^{(t)})\|^2\right] \le \tilde{\mathcal{O}}\left(\frac{1 + A\sigma^2}{\sqrt{N\tau T}}\right)$$
exhibiting a linear convergence speedup with respect to active clients $N$ and local SGD steps $\tau$.

**2. Federated Hierarchical Clustering: Gradient-Free Nonparametric Manifold Aggregation**

To avoid expensive neural network fine-tuning when the model pool changes rapidly, the nonparametric K-Means router discretizes the embedding space into Voronoi cells and approximates model accuracy and cost as cell-wise constants. In the federated pipeline, each client first runs local Lloyd's K-means to extract $K_{\text{local}}$ centroids and sample counts. The central coordinator collects these local summaries and executes size-weighted K-means to compute $K_{\text{global}}$ global cluster centers $\{\mu_k\}_{k=1}^{K_{\text{global}}}$, which are broadcast back to clients. Clients then partition their private data among the global centers and return sample counts $n_{i,k}^{(m)}$ alongside local average accuracy $\bar{a}_{i,k}^{(m)}$ and cost $\bar{c}_{i,k}^{(m)}$, allowing the server to compute unbiased global statistics:
$$\mathsf{A}_k^{(m)} = \frac{\sum_i n_{i,k}^{(m)} \bar{a}_{i,k}^{(m)}}{\sum_i n_{i,k}^{(m)}}, \quad \mathsf{C}_k^{(m)} = \frac{\sum_i n_{i,k}^{(m)} \bar{c}_{i,k}^{(m)}}{\sum_i n_{i,k}^{(m)}}$$
This requires only a single communication round ($\sim 0.5$ MB overhead) without learning rate tuning or gradient backpropagation. Theoretical analysis establishes that suboptimality is bounded by $2 B_{\lambda} \sqrt{\frac{\log(2 K_{\text{global}} |\mathcal{M}| / \delta)}{2 n_{\min}}}$. Federated pooling scales cell sample support from local counts $\min_{i, k, m} n_{i,k}^{(m)}$ to collective counts $n_{\min} = \min_{k, m} \sum_i n_{i,k}^{(m)}$, eliminating estimation collapse on locally sparse models.

**3. Adaptive Personalization Mixture: Error-Informed Rescaling under Extreme Heterogeneity**

Under extreme statistical heterogeneity (e.g., Dirichlet distribution concentration parameter $\alpha \le 0.03$), a client's query distribution may diverge drastically from global population trends. In such settings, standard federated aggregation can cause global estimates to underperform local models on client-specific tasks. To resolve this without manual tuning, the authors introduce a calibration-free adaptive personalization mechanism. Using its local offline dataset, client $i$ computes the mean absolute error (MAE) $e(\cdot)$ of both global estimators $(\mathsf{A}^{(m)}, \mathsf{C}^{(m)})$ and isolated local estimators $(\mathsf{A}^{(i,m)}, \mathsf{C}^{(i,m)})$, assigning mixture weights inversely proportional to empirical residuals:
$$w_a^{(i,m)} = \frac{e(\mathsf{A}^{(m)})}{e(\mathsf{A}^{(m)}) + e(\mathsf{A}^{(i,m)})}, \quad w_c^{(i,m)} = \frac{e(\mathsf{C}^{(m)})}{e(\mathsf{C}^{(m)}) + e(\mathsf{C}^{(i,m)})}$$
At test time, the router evaluates utility using interpolated estimates $w_a^{(i,m)} \mathsf{A}^{(i,m)} + (1 - w_a^{(i,m)}) \mathsf{A}^{(m)}$ and corresponding interpolated costs. This dynamic balance preserves sharp local sensitivity for domain-specific tasks while borrowing collective stability from global estimators for under-sampled models.

### Loss & Training
For the parametric MLP-Router, clients optimize local empirical objectives using AdamW with learning rate $\eta = 10^{-3}$, weight decay $3 \times 10^{-4}$, mini-batch size 128, gradient clipping at 1.0, and 1 local epoch per round. When new candidate LLMs enter the pool, existing trunk and prediction heads are frozen, and newly appended heads are trained on a lightweight calibration set (10% of local prompts). When newly registered clients join the system post-training, the router is updated on new client data using an output distillation loss regularizer against the initial model parameters $\mathbf{\theta}^{(0)}$ to retain pre-existing routing knowledge without querying earlier participants.

## Key Experimental Results

### Main Results
Experiments are conducted on RouterBench-Data (11 open and proprietary LLMs evaluated across 8 diverse benchmark tasks) under a simulated federated setup with $N=10$ clients, partial participation rate 0.6, task Dirichlet partition $\alpha=0.6$, and sparse non-uniform single-model logging per query. Performance is measured by sweeping tradeoff parameter $\lambda \in [10^{-2}, 10^7]$ to compute the Normalized Area Under the Curve (AUC) on the global test set.

| Router Architecture | Training Regime | Global Test AUC (mean±std) | Centralized Upper Bound | Relative Gain over Local Baseline |
|---|---|---|---|---|
| **MLP-Router (Parametric)** | Client-local (No-FL) | $0.683 \pm 0.003$ | $0.759$ | Baseline |
| **MLP-Router (Parametric)** | **Federated Collaboration (Ours)** | **$0.750 \pm 0.003$** | $0.759$ | **+0.067 (+9.8%)** |
| **K-Means-Router (Nonparametric)** | Client-local (No-FL) | $0.655 \pm 0.011$ | $0.747$ | Baseline |
| **K-Means-Router (Nonparametric)** | **Federated Collaboration (Ours)** | **$0.747 \pm 0.003$** | $0.747$ | **+0.092 (+14.0%)** |

### Ablation Study
The table below details normalized AUC across client scaling sweeps (partitioning the same dataset across varying client counts $N$) and varying task heterogeneity levels (Dirichlet parameter $\alpha$, where smaller values reflect higher non-IID skew) on RouterBench-Data:

| Ablation Dimension | Setting | Federated MLP-Router | Client-local MLP-Router | Federated K-Means | Client-local K-Means |
|---|---|---|---|---|---|
| **Client Scaling ($N$)** | $N = 5$ | $0.747 \pm 0.004$ | $0.679 \pm 0.010$ | $0.733 \pm 0.007$ | $0.656 \pm 0.023$ |
| | $N = 10$ | $0.750 \pm 0.005$ | $0.679 \pm 0.008$ | $0.742 \pm 0.007$ | $0.646 \pm 0.018$ |
| | $N = 20$ | $0.750 \pm 0.003$ | $0.661 \pm 0.007$ | $0.745 \pm 0.003$ | $0.601 \pm 0.011$ |
| | $N = 40$ | $0.749 \pm 0.009$ | $0.652 \pm 0.003$ | $0.749 \pm 0.005$ | $0.584 \pm 0.008$ |
| **Task Heterogeneity ($\alpha$)** | $\alpha = 0.03$ (extreme) | $0.742 \pm 0.007$ | $0.640 \pm 0.015$ | $0.731 \pm 0.007$ | $0.601 \pm 0.033$ |
| | $\alpha = 0.10$ | $0.743 \pm 0.012$ | $0.666 \pm 0.010$ | $0.742 \pm 0.005$ | $0.614 \pm 0.014$ |
| | $\alpha = 0.60$ (default) | $0.746 \pm 0.015$ | $0.672 \pm 0.011$ | $0.741 \pm 0.008$ | $0.650 \pm 0.018$ |
| | $\alpha = 5.00$ (near-IID) | $0.748 \pm 0.012$ | $0.669 \pm 0.013$ | $0.749 \pm 0.004$ | $0.625 \pm 0.015$ |

### Key Findings
- **Nonparametric routing achieves larger gains from federation**: Federated K-Means routing exhibits a +0.092 AUC improvement over its local baseline, outperforming the +0.067 gain of MLP-Router. Because local clustering under sparse observations produces unstable cluster centers and empty model-cell statistics, federated centroid merging and collective count pooling directly rescue local neighborhood estimation.
- **Client scaling highlights collective stability**: As $N$ expands from 5 to 40, local training performance deteriorates markedly (K-Means dropping from 0.656 to 0.584) due to shrinking per-client sample sizes. In contrast, federated performance remains remarkably steady ($\sim 0.749$), proving that collaborative aggregation fully counteracts data fragmentation.
- **Near-lossless convergence toward centralized bounds**: Across RouterBench-Data and ProxRouter-Data benchmarks, federated routing curves match centralized full-data baselines almost identically ($0.750$ vs $0.759$ for MLP; $0.747$ vs $0.747$ for K-Means), establishing that strict data decentralization incurs virtually zero penalty in routing quality.

## Highlights & Insights
- **Practical formulation of real-world routing constraints**: The paper accurately diagnoses the core barrier preventing LLM routers from enterprise adoption—the privacy and regulatory impossibility of centralizing sensitive queries—and pioneers the union of federated learning with LLM dispatching.
- **Dual parametric and nonparametric algorithmic solutions**: By delivering both an end-to-end differentiable neural architecture with convergence guarantees and a lightweight 0.5 MB clustering protocol requiring zero gradient optimization, the work satisfies diverse deployment constraints.
- **Seamless model and client extensibility**: The design natively accommodates evolving foundation model ecosystems through lightweight head calibration and distillation-regularized client onboarding without retraining from scratch.

## Limitations & Future Work
- **Reliance on static offline evaluation logs**: The methodology assumes batch offline evaluation datasets; extending the framework to streaming online feedback loops where routers adapt dynamically to real-time user ratings remains an open challenge.
- **Homogeneous text embedding assumption**: The current protocol requires all clients to share an identical text encoder (e.g., all-mpnet-base-v2). Accommodating heterogeneous or proprietary encoders across clients will require cross-space representation alignment.
- **Vulnerability to malicious client poisoning**: The framework assumes honest client reporting. If an adversarial client falsifies cost or quality statistics to artificially bias traffic toward specific model providers, robust Byzantine aggregation protocols will be required.

## Related Work & Insights
- **vs. Centralized LLM Routers (RouterBench / EmbedLLM)**: Prior routing systems require centralized aggregation of all prompts and exhaustive model evaluation grids. This paper operates under strict local privacy with extreme evaluation sparsity (one model per query).
- **vs. Federated Parameter-Efficient Fine-Tuning (FLoRA / FedIT)**: Standard federated LLM research focuses on communicating billion-scale model weights to fine-tune generative backbones. This work shifts the focus toward federating lightweight routing policies (670K parameters), achieving dramatic inference cost reductions with negligible communication overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first federated learning framework for LLM routing under sparse and decentralized evaluations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across three diverse benchmarks, client scaling, extreme non-IID regimes, and model onboarding.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, clean structural decomposition, and well-substantiated theoretical suboptimality proofs.
- Value: ⭐⭐⭐⭐⭐ Highly actionable for privacy-sensitive enterprise environments and edge systems navigating heterogeneous multi-model inference ecosystems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] BLEND: Balancing Personalization vs. Generalization in Federated Vision–Language Models](https://en.papernotes.org/NeurIPS2026/federated_learning/blend_balancing_personalization_vs_generalization_in_federated_visionlanguage_mo/)
- [\[CVPR 2026\] Fully Decentralized Certified Unlearning](../../CVPR2026/llm_safety/fully_decentralized_certified_unlearning.md)
- [\[NeurIPS 2026\] Federated Learning by Utility-Constrained Stochastic Aggregation for Improving Robustness](https://en.papernotes.org/NeurIPS2026/federated_learning/federated_learning_by_utility_constrained_stochastic_aggregation_for_improving_r/)
- [\[NeurIPS 2026\] SP-CACW: Convergence-Aware Client Weighting for Selfish Personalized Learning](https://en.papernotes.org/NeurIPS2026/federated_learning/sp-cacw_convergence-aware_client_weighting_for_selfish_personalized_learning/)
- [\[NeurIPS 2026\] Ripple in Still Water: Zero-Shot Clustering in Federated Learning with Wavelet Scattering Transform](https://en.papernotes.org/NeurIPS2026/federated_learning/ripple_in_still_water_zero_shot_clustering_in_federated_learning_with_wa/)

</div>

<!-- RELATED:END -->
