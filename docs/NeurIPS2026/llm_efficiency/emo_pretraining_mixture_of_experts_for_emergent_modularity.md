---
title: >-
  [Paper Note] Emo: Pretraining Mixture of Experts for Emergent Modularity
description: >-
  [NeurIPS 2026][LLM Efficiency][Mixture-of-Experts] Emo introduces a self-supervised MoE pretraining objective that constrains tokens within a document to route through a shared expert pool without requiring human-labeled domains, enabling coherent semantic modularity to emerge such that retaining only 12.5%–25% of experts incurs virtually no performance loss for domain-specific deployment.
tags:
  - "NeurIPS 2026"
  - "LLM Efficiency"
  - "Mixture-of-Experts"
  - "Modular Architecture"
  - "Document-Level Routing Constraint"
  - "Memory-Constrained Inference"
  - "Emergent Specialization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/emo_pretraining_mixture_of_experts_for_emergent_modularity/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/emo_pretraining_mixture_of_experts_for_emergent_modularity/) for clean math rendering, diagrams, and cross-venue search.

# Emo: Pretraining Mixture of Experts for Emergent Modularity

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06663](https://arxiv.org/abs/2605.06663)  
**OpenReview**: [https://openreview.net/forum?id=YavQQZ3cUM](https://openreview.net/forum?id=YavQQZ3cUM)  
**Code**: [https://github.com/allenai/EMO](https://github.com/allenai/EMO)  
**Area**: LLM Efficiency  
**Keywords**: Mixture-of-Experts, Modular Architecture, Document-Level Routing Constraint, Memory-Constrained Inference, Emergent Specialization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/emo_pretraining_mixture_of_experts_for_emergent_modularity/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/emo_pretraining_mixture_of_experts_for_emergent_modularity/)  

## TL;DR
Emo introduces a self-supervised MoE pretraining objective that constrains tokens within a document to route through a shared expert pool without requiring human-labeled domains, enabling coherent semantic modularity to emerge such that retaining only 12.5%–25% of experts incurs virtually no performance loss for domain-specific deployment.

## Background & Motivation
Modern large language models are predominantly trained and served as monolithic systems. Even when real-world downstream applications demand only a narrow slice of competencies—such as code synthesis, mathematical reasoning, or biomedical query answering—the entire model parameter footprint must reside in GPU memory. This monolithic nature leads to excessive memory footprints and prevents granular updating, auditing, or debugging of isolated capabilities. Sparse Mixture-of-Experts (MoE) architectures, which activate only a handful of expert networks per token during computation, naturally appear to offer a solution. However, standard MoEs still require all expert weights to remain loaded in VRAM because token-level routing decisions disperse computation across virtually the entire expert pool throughout a document.

Empirical studies show that standard MoE routing is largely governed by low-level syntactic cues, punctuation, and token IDs rather than coherent semantic topics. Consequently, forcing a standard MoE to run on a restricted subset of experts for a specialized domain leads to a disastrous drop in task accuracy. While prior works attempted to enforce modularity by explicitly partitioning pretraining data into human-defined domain buckets (e.g., mathematics, biology, code) and training separate expert branches, this reliance on rigid human priors injects substantial bias, limits cross-domain knowledge transfer, and degrades general model capability. Similarly, information-theoretic approaches such as ModuleFormer suffer severe performance collapse when the retained expert ratio drops below 40%. The core tension lies in how to induce functional, self-contained semantic modularity in an MoE without relying on rigid manual domain supervision, while fully preserving full-model general performance.

This work identifies an elegant weak supervisory signal: tokens belonging to the same document naturally share the same semantic topic and domain context. **Core idea: constrain all tokens within a document to select their active experts from a dynamically sampled shared expert pool during pretraining, allowing high-level semantic modularity to emerge autonomously without human-defined domain labels.**

## Method

### Overall Architecture
Emo retains a decoder-only MoE architecture equipped with both routed experts and shared experts, introducing a document-level routing constraint during pretraining. For any input document of length $T$, the router first aggregates token-level routing probabilities to identify a document-specific expert candidate pool $\mathcal{D}$. Tokens within that document are subsequently constrained to route strictly within $\mathcal{D}$ via a masked, renormalized probability distribution before selecting their Top-$k$ active experts. Combined with dynamic pool size sampling and global load balancing across data-parallel ranks, Emo forces expert clusters to self-organize into semantic modules while maintaining optimal hardware utilization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Document Sequence<br/>T consecutive tokens"] --> B["1. Document Expert Pool Selection<br/>Average token routing distribution"]
    B --> C["2. Masked Local Routing and Renormalization<br/>Constrain selection to pool D of size d"]
    C --> D["3. Dynamic Capacity and Global Load Balancing<br/>Sample d ~ U(k, nr) and aggregate across DP ranks"]
    D --> E["4. Few-Shot Downstream Expert Extraction<br/>Extract domain experts via validation routing"]
    E --> F["Modular Standalone Sub-Model / Full General Model"]
```

### Key Designs

**1. Document Expert Pool Selection: Leveraging Document Boundaries for Semantic Aggregation**
In standard MoE training, each token routes independently across all $n_r$ routed experts, dispersing semantically coherent document tokens into disjoint expert subsets based on lexical triggers. Emo resolves this dispersion by computing the document-level mean routing probability vector across all $T$ tokens within the document:
$$\bar{p}_{\mathrm{doc}} = \frac{1}{T}\sum_{t=1}^{T} p_t, \quad p_t = \mathrm{softmax}(r(x_t)) \in \mathbb{R}^{n_r}$$
The document expert pool $\mathcal{D}$ is then formed by taking the Top-$d$ experts with the highest average routing probabilities, $\mathcal{D} = \mathrm{Top}\text{-}K(\bar{p}_{\mathrm{doc}}, d)$. By anchoring expert allocation to natural document boundaries, recurring semantic domains across the pretraining corpus naturally coalesce around dedicated expert subsets without requiring explicit task labels.

**2. Masked Local Routing and Renormalization: Confining Computation to the Selected Pool**
Once the candidate pool $\mathcal{D}$ is identified, token routing must be restricted to $\mathcal{D}$ while maintaining valid backpropagation gradients. Emo applies a hard mask to the original routing distribution $p_t$ for any expert outside $\mathcal{D}$, renormalizing the remaining probabilities over $\mathcal{D}$:
$$\hat{p}_t(i) = \begin{cases} \dfrac{p_t(i)}{\sum_{j \in \mathcal{D}} p_t(j)}, & \text{if } i \in \mathcal{D} \\ 0, & \text{otherwise} \end{cases}$$
Each token then selects its active set $\mathcal{R}_t = \mathrm{Top}\text{-}K(\hat{p}_t, k)$. The final feedforward output combines the selected $k$ routed experts and $n_s$ shared experts:
$$\mathrm{FFN}_{\mathrm{out}}(x_t) = \sum_{i \in \mathcal{R}_t} (\hat{p}_t)_i E_i(x_t) + \sum_{j=1}^{n_s} E_j^{(s)}(x_t)$$
By nullifying routing weights for non-selected experts within that document, the network prevents peripheral experts from freeloading on low-level syntax, compelling the pool to develop comprehensive domain capabilities.

**3. Dynamic Capacity Sampling and Global Load Balancing: Robust Inference and Training Stability**
Fixing the pool capacity $d$ to a constant (e.g., $d=32$) causes severe overfitting to that exact budget, leading to performance collapse when deployed with other subset sizes. Emo instead models $d$ as a discrete uniform random variable sampled independently per document during pretraining:
$$d \sim \mathcal{U}\{k, \dots, n_r\}$$
This exposes the model to diverse sub-network budgets ranging from extreme sparsity ($d=k=8$) to the full model ($d=n_r=127$). Furthermore, standard micro-batch load balancing penalizes non-uniform expert allocation within local sequences, directly conflicting with document-level pooling and causing severe training instability. Emo resolves this conflict by adopting global load balancing across data-parallel (DP) ranks, executing an All-Reduce on routed token frequencies $\bar{f}_i = \sum_{j=1}^{n_p} f_i^j$ while computing losses locally against group probabilities:
$$\mathcal{L}_{\mathrm{LB}} = \frac{1}{n_p} \sum_{j=1}^{n_p} \left[ n_r \sum_{i=1}^{n_r} \bar{f}_i \cdot P_i^j \right]$$
This decouples local document-level semantic specialization from global GPU load balancing, ensuring optimal utilization across the cluster.

**4. Few-Shot Downstream Expert Extraction: Sample-Efficient Sub-Network Deployment**
Deploying an Emo sub-model for a downstream domain does not require expensive pruning searches or iterative retraining. Because semantic specialization is naturally established during pretraining, passing as few as 1 to 5 validation examples through the model is sufficient to compute the average router activations and identify the top-performing expert subset of desired size $d$. The unselected experts are simply unmapped from VRAM, producing a lean, standalone sub-model. The extraction quality remains consistently robust whether using simple average routing probabilities or sophisticated search methods like Easy-EP.

### Loss & Training
The overall training objective combines autoregressive cross-entropy, global load balancing, and router logit z-loss regularization:
$$\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \alpha \mathcal{L}_{\mathrm{LB}} + \beta \mathcal{L}_{\mathrm{RZ}}$$
Hyperparameter tuning sets learning rate $\mathrm{lr} = 4 \times 10^{-3}$ and load balancing weight $\alpha = 0.1$. The model features 14B total parameters with 1B active parameters ($n_r=127, n_s=1, k=8$), pretrained from scratch on 1 trillion tokens from the OLMoE corpus followed by a 50B-token linear annealing schedule.

## Key Experimental Results

### Main Results
In full-model zero-shot evaluations on 1T tokens, Emo matches the standard MoE across broad multi-task suites and heavily outperforms the original OLMoE trained on 5T tokens (thanks to Pre-Norm, removal of QK-Norm, and shared expert integration).

| Model | Pretrain Tokens | Active Params | MC9 (9 Tasks) | Gen5 (5 Tasks) | MMLU | MMLU-Pro | GSM8K |
|---|---|---|---|---|---|---|---|
| OLMoE (64E, k=8) | 5T | 1B | 63.5 | 57.6 | 42.8 | 18.7 | 13.7 |
| Reg. MoE (128E, k=8) | 1T | 1B | 63.9 | 59.7 | 42.4 | 19.3 | 13.9 |
| **Emo (Ours)** | **1T** | **1B** | **63.1** | **57.9** | **42.8** | **18.5** | **12.0** |
| Dense Baseline | 130B | 1B | 54.1 | 41.5 | 33.0 | 12.2 | 2.7 |
| Reg. MoE | 130B | 1B | 60.1 | 51.0 | 37.5 | 15.8 | 5.2 |
| **Emo (Ours)** | **130B** | **1B** | **59.1** | **49.2** | **38.1** | **15.5** | **4.2** |

Under **Selective Expert Use**, where sub-networks are extracted and deployed on domain-specific benchmarks (MMLU and MMLU-Pro domain splits):
- **Retaining 25% Experts (32/128)**: Emo suffers merely a ~1% absolute drop on MMLU (41.4% vs 42.8% full model), whereas standard MoE drops by over 10% (falling below 32%), performing worse than a dense model of equivalent active parameters.
- **Retaining 12.5% Experts (16/128)**: Emo drops by only ~3% (scoring 39.9%), whereas standard MoE degrades by more than 15%.
- **Fine-Tuning Recovery**: When fine-tuning expert subsets on GSM8K, an Emo subset with only 12.5% of experts fully recovers and even exceeds full-model performance (28.3% vs 27.8%).

### Ablation Study
Ablations on architectural configurations and pool sampling policies evaluate MMLU accuracy across varying inference budgets (trained on 130B tokens):

| Routed $n_r$ | Shared $n_s$ | Pool Size $d$ | Keep 8 Experts (6.25%) | Keep 16 Experts (12.5%) | Keep 32 Experts (25%) | Keep 64 Experts (50%) | Full 128 Experts (100%) |
|---|---|---|---|---|---|---|---|
| 128 | 0 | Fixed 32 | 30.2 | 35.3 | 37.2 | 36.0 | 31.9 |
| 127 | 1 | Fixed 32 | 29.6 | 34.4 | 36.6 | 35.6 | 33.6 |
| **127** | **1** | **$\mathcal{U}(8, 128)$** | **33.7** | **36.4** | **37.0** | **37.7** | **38.1** |

### Key Findings
- **Crucial Role of Dynamic Sampling**: Training with a fixed pool size $d=32$ causes severe capacity overfitting; evaluating at 8 experts or full 128 experts yields drops of 4.1% and 4.5% compared to dynamic training. Sampling $d \sim \mathcal{U}(8, 128)$ ensures monotonicity and optimal Pareto frontiers across all deployment regimes.
- **Extreme Sample Efficiency**: Expert subset identification requires as few as 1 to 5 validation demonstrations, making domain-specific deployment frictionless.
- **Genuine Semantic Clustering**: Spherical k-means clustering on token routing vectors from 12,000 pretraining documents reveals that standard MoE clusters correspond to low-level syntax (prepositions, copulas, definite articles), whereas Emo clusters map cleanly to semantic themes (e.g., film/book reviews, medical/wellness, legal, politics), with document tokens consistently co-locating in the same cluster.
- **Human-Aligned Domain Geometry**: Cosine similarity analysis of expert activation vectors across 24 WebOrganizer domains shows sharp distinction in Emo (unrelated domains have similarity $<0.4$, with specialization amplifying in deeper layers), whereas standard MoE exhibits undifferentiated similarity ($>0.6$ across all domains).

## Highlights & Insights
- **Turning Physical Data Layout into Self-Supervised Modularity**: By leveraging document boundaries as a natural proxy for semantic coherence, Emo avoids the brittleness and bias of artificial domain taxonomies while successfully inducing modular organization.
- **Unlocking Practical Memory-Constrained MoE Serving**: Conventional sparse models still force full parameter loading into VRAM; Emo breaks this bottleneck by allowing operators to peel off compact, domain-specialized slices for local edge serving.
- **Outperforming Scratch-Trained Fixed-Budget Baselines**: Standalone 32-expert and 8-expert slices extracted from Emo outperform dedicated 32-expert MoEs and 8-expert dense models trained from scratch under identical memory budgets, proving that large-scale pretraining synergy transfers into modular sub-networks.

## Limitations & Future Work
- **Sub-Network Performance on Amorphous General Tasks**: When evaluated on catch-all, broad domains without clear semantic boundaries (such as the MMLU "Other" category), isolated expert subsets lag behind dedicated general-purpose small models.
- **Post-Hoc Annealing Gap**: Although annealing a pretrained standard MoE with document-level pooling (Emo-anneal) shows emergent modularity, it remains inferior to training with Emo from scratch. Converting existing proprietary dense or MoE checkpoints cheaply remains an open challenge.
- **Reintegration Dynamics**: Preliminary experiments demonstrate that fine-tuning a 32-expert module and inserting it back into the 128-expert base improves the full model, but seamless independent modular continual pretraining requires further investigation.

## Related Work & Insights
- **vs. FlexOlmo / Branch-Train-MiX (BTX)**: These approaches rely on rigid, pre-annotated domain partitions, which constrain scalability and introduce domain classification errors; Emo induces modularity completely end-to-end via document boundaries.
- **vs. ModuleFormer**: ModuleFormer employs mutual information objectives between tokens and experts but degrades drastically once fewer than 40% of experts are retained; Emo remains robust down to 12.5% or 6.25% experts.
- **vs. Post-Hoc Expert Pruning (Easy-EP)**: Post-hoc pruning cannot overcome the inherent syntactic dispersion of standard MoEs; Emo embeds modularity during pretraining, making even naive Top-K average routing highly competitive.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reformulation of document boundaries as a self-supervised grouping mechanism for MoE modularity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 1T and 130B scales, few-shot expert selection ablations, generation case studies, and geometric routing analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, structured motivation and methodology, supported by intuitive figures and transparent ablation studies.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational blueprint for modular, memory-efficient serving and composable maintenance of next-generation sparse foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MobileMoE: Scaling On-Device Mixture of Experts](mobilemoe_scaling_on_device_mixture_of_experts.md)
- [\[ICML 2025\] Mixture of Lookup Experts](../../ICML2025/llm_efficiency/mixture_of_lookup_experts.md)
- [\[ICLR 2026\] DirMoE: Dirichlet-Routed Mixture of Experts](../../ICLR2026/llm_efficiency/dirmoe_dirichlet-routed_mixture_of_experts.md)
- [\[NeurIPS 2026\] Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts](routers_learn_the_geometry_of_their_experts_geometric_coupling_in_sparse_mixture.md)
- [\[AAAI 2026\] How Many Experts Are Enough? Towards Optimal Semantic Specialization for Mixture-of-Experts](../../AAAI2026/llm_efficiency/how_many_experts_are_enough_towards_optimal_semantic_specialization_for_mixture-.md)

</div>

<!-- RELATED:END -->
