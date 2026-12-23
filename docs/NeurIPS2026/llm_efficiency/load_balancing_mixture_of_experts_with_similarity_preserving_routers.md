---
title: >-
  [Paper Note] Load Balancing Mixture of Experts with Similarity Preserving Routers
description: >-
  [NeurIPS 2026][llm_efficiency][Mixture of Experts] SimBal introduces soft orthogonality regularization on MoE router weights to preserve token similarity structures, preventing expert collapse while speeding up training convergence by 36% and slashing redundancy.
tags:
  - NeurIPS 2026
  - llm_efficiency
  - Mixture of Experts
  - Load Balancing
  - Orthogonal Router
date: 2026-10-26
content_hash: 41baffbdb210aa92
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/load_balancing_mixture_of_experts_with_similarity_preserving_routers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/load_balancing_mixture_of_experts_with_similarity_preserving_routers/) for clean math rendering, diagrams, and cross-venue search.

# Load Balancing Mixture of Experts with Similarity Preserving Routers

**Conference**: NeurIPS 2026  
**arXiv**: [2506.14038](https://arxiv.org/abs/2506.14038)  
**Code**: [https://github.com/lucidrains/st-moe-pytorch](https://github.com/lucidrains/st-moe-pytorch)  
**Area**: LLM Efficiency  
**Keywords**: Mixture of Experts, Load Balancing, Orthogonal Router, Expert Redundancy, Pairwise Expert Similarity  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/load_balancing_mixture_of_experts_with_similarity_preserving_routers/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/load_balancing_mixture_of_experts_with_similarity_preserving_routers/)  

## TL;DR
Addressing the issue where conventional auxiliary load balancing losses enforce uniform expert usage and induce severe knowledge redundancy across experts, this paper introduces Similarity Preserving Routers (SimBal), applying soft orthogonality regularization to router weights to prevent routing collapse while preserving token semantic geometry, achieving 36% faster training convergence and substantially lower redundancy.

## Background & Motivation
As the scale and training data of Large Language Models (LLMs) continue to expand exponentially, sparse Mixture of Experts (MoE) architectures have emerged as a premier backbone for foundation models due to their favorable trade-off between total model capacity and constant computational cost. MoE replaces standard feed-forward networks (FFNs) at selected Transformer layers with multiple parallel sub-networks ("experts"), activating only a sparse subset (e.g., top-4 out of 32 experts) for each input token via a lightweight gating router. However, during the early stages of pretraining, unregularized MoE routers are notoriously susceptible to routing collapse, where the gating mechanism rapidly locks onto a small subset of favored experts while leaving others entirely starved, severely undermining the parameter scaling benefits of the architecture.

To stabilize MoE pretraining and prevent expert collapse, prevailing practices incorporate sequence-level auxiliary load balancing losses (LBL, such as those popularized by Switch Transformer), penalizing deviations from a uniform distribution of tokens across experts. Nevertheless, this forced uniform allocation creates a fundamental conflict: when semantically similar tokens appear within the same sequence or batch, the uniform quota forces the router to disperse them across different expert sub-networks. Consequently, distinct experts repeatedly receive highly homogeneous inputs during pretraining, compelling the model to waste precious parameter capacity redundantly acquiring identical knowledge across multiple experts. Prior studies confirm that higher cross-expert knowledge redundancy directly correlates with degraded expert specialization and overall loss in model performance.

Recognizing that artificial uniformity drives routing inconsistency and parameter redundancy, this paper offers a distinct geometric perspective: an effective router should preserve pairwise relational structures among tokens during routing, ensuring that semantically similar tokens are consistently dispatched to similar expert combinations. **Core idea: regularize the router weight matrix toward soft orthogonality (SimBal), simultaneously preserving token-wise angle metrics and exploiting the spatial dispersion of orthogonal bases to prevent expert collapse without data-dependent overhead.**

## Method

### Overall Architecture
In a standard MoE Transformer block, the input hidden representation for a token is $\mathbf{x} \in \mathbb{R}^{D_M}$. The learned routing mechanism consists of a linear projection matrix $R \in \mathbb{R}^{D_M \times E}$, where $D_M$ is the model hidden dimension and $E$ is the total number of experts in that layer ($E \ll D_M$). The router computes raw routing logits $\mathbf{s} = \mathbf{x} R \in \mathbb{R}^E$, maps them to a normalized probability distribution $\mathbf{r} = \text{Softmax}(\mathbf{s})$, and selects the top-$A$ experts (e.g., $A=4, E=32$) to compute a sparsely weighted sum over expert FFN outputs.

SimBal maintains the exact standard forward execution path at inference time while restructuring the geometric mapping properties of the router weights during training. To guarantee that pairwise angles and dot products between token embeddings are faithfully preserved upon projection into routing score space, the column vectors of $R$ must form an orthonormal set. SimBal directly introduces an auxiliary $L_1$ penalty on the deviation of the Gram matrix $R^\top R$ from the identity matrix $I_E$. In parallel, the authors formulate a scalable, non-invasive metric—Pairwise Expert Similarity (PES)—to monitor representation diversity and redundancy across all expert outputs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Token Hidden State x ∈ ℝ^{D_M}"] --> B["Router Matrix Projection xR<br/>R ∈ ℝ^{D_M × E}"]
    B --> C["Top-A Sparse Gating Selection<br/>Top-4 Dynamic Activation & Weighting"]
    C --> D["MoE Parallel Expert Computation<br/>∑ a=1..A r_a · FFN_{i_a}(x)"]
    D --> E["Output Aggregation & Residual Connection"]
    
    B -.-> F["Gram Matrix Alignment (SimBal)<br/>‖R^T R - I_E‖_1 Backprop"]
    D -.-> G["Pairwise Expert Similarity (PES)<br/>Cosine Diversity & Redundancy Audit"]
```

### Key Designs

**1. Similarity-Preserving Routing via Orthogonal Projections: Resolving Routing Inconsistency through Geometric Fidelity**  
Traditional LBL enforces uniform selection frequencies without regard to token semantic affinities, causing tokens representing similar concepts to be arbitrarily scattered across disjoint experts. SimBal is grounded in the metric-preserving properties of orthonormal linear maps: when router columns are mutually orthogonal unit vectors ($R^\top R = I_E$), the inner product between two projected token representations matches their orthogonal projection on the router subspace: $\langle \mathbf{x}_1 R, \mathbf{x}_2 R \rangle = \mathbf{x}_1 (R R^\top) \mathbf{x}_2^\top$. This angular fidelity ensures that semantically proximate tokens consistently receive aligned routing scores and expert selections. Concurrently, because the $E$ orthogonal column vectors point in mutually perpendicular directions across $D_M$, they partition the representation space symmetrically into $E$ distinct coordinate axes, naturally encouraging balanced coverage across all experts and eliminating expert collapse without artificial balancing penalties.

**2. Soft Gram Matrix Alignment Regularization: Ensuring Low Computational Overhead and Numerical Stability**  
Enforcing strict parameter-level orthogonality constraints via explicit transformations (such as QR decomposition, Cayley transforms, or Riemannian optimization) is computationally prohibitive in large-scale LLM training and prone to severe numerical instability when cast into reduced-precision formats like bfloat16. SimBal sidesteps explicit reparameterization entirely, adopting a soft auxiliary regularization loss directly on the router parameters:
$$
\mathcal{L}_{\text{orth}} = \left\| R^\top R - I_E \right\|_1
$$
Because the expert count $E$ (e.g., 32) is orders of magnitude smaller than the model hidden dimension $D_M$ (e.g., 768 or 1536), evaluating the $E \times E$ Gram matrix $R^\top R$ incurs negligible FLOPs. Crucially, this loss is entirely data-agnostic and computed purely over weight tensors. It eliminates the reliance on massive batch sizes and cross-node distributed all-reduce communication synchronization that plagues both classical LBL and recent Auxiliary-Loss-Free (LF) methods. Paired with orthogonal initialization (OrthoInit), the router rapidly converges to near-zero Gram deviation within initial training steps.

**3. Pairwise Expert Similarity (PES): Scalable Global Audit of Expert Specialization**  
Prior benchmarks evaluate expert specialization primarily through combinatorial expert ablation (dropping the top-$k$ most frequent experts and observing validation degradation). However, this combinatorial search incurs prohibitive inference costs across full validation sets. The authors design Pairwise Expert Similarity (PES), providing an efficient, continuous, and holistic measure of cross-expert representation diversity in a single forward pass:
$$
\text{PES}_{\text{model}} = \frac{1}{|B|} \sum_{\mathbf{x} \in B} \mathcal{C}_{\text{expert}}(\mathbf{x}), \quad \mathcal{C}_{\text{expert}}(\mathbf{x}) = \frac{2}{E(E-1)} \sum_{i=1}^E \sum_{j=i+1}^E \cos\left(\mathbf{f}_i(\mathbf{x}), \mathbf{f}_j(\mathbf{x})\right)
$$
where $\mathbf{f}_i(\mathbf{x})$ denotes the output vector produced by the $i$-th expert on input $\mathbf{x}$. PES directly captures the mean pairwise cosine similarity across all expert outputs. Lower PES values indicate higher output divergence, greater parameter specialization, and lower functional redundancy. The metric can be evaluated vectorially within expert forward passes without repeated ablated passes.

### A Worked Example
Consider a batch containing two contextually related tokens: "Transformer" and "Attention", whose hidden vectors share high cosine similarity.
1. **Routing Scoring**: Both vectors are projected through the $1536 \times 32$ router matrix $R$. Under SimBal's constraint $R^\top R \approx I_{32}$, the 32 expert axes are mutually orthogonal. Because the two tokens are closely aligned in embedding space, their projections peak across identical expert coordinates (e.g., experts 3 and 17).
2. **Top-4 Dispatch**: Both tokens are routed to experts 3, 17, 22, and 30. Experts 3 and 17 can thus systematically deepen their specialization on self-attention mechanisms, rather than having "Attention" arbitrarily shunted to an unrelated expert (e.g., biomedical text) merely to fulfill an artificial uniformity quota.
3. **Orthogonal Space Partitioning**: When an orthogonal literary token such as "Shakespeare" enters the router, its inner product with the technical axes is near zero, activating orthogonal directions corresponding to experts 9 and 14 instead. All 32 experts are fully utilized while preserving local semantic consistency.

### Loss & Training
The overall pretraining objective combines the autoregressive cross-entropy language modeling loss $\mathcal{L}_{\text{LM}}$, the SimBal regularization loss $\mathcal{L}_{\text{orth}}$, and a logit Z-loss $\mathcal{L}_z$ to prevent numerical instability:
$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_{\text{orth}} \cdot \mathcal{L}_{\text{orth}} + \lambda_z \cdot \mathcal{L}_z
$$
where $\lambda_z = 10^{-5}$ and $\lambda_{\text{orth}} = 0.1$ by default. Empirical sweeps across $\lambda_{\text{orth}} \in [0.01, 1.0]$ confirm that SimBal is virtually insensitive to hyperparameter tuning.

Models are trained using AdamW (weight decay 0.01) with a 2,000-step linear warm-up followed by cosine decay to 10% peak learning rate. The medium configuration MoE-M (230M active, 627M total parameters) uses a peak learning rate of $5 \times 10^{-4}$ on 8 NVIDIA A100 (40GB) GPUs across 19.9B tokens from DCLM-pool-400m-1x. The large configuration MoE-L (761M active, 3.14B total parameters) uses $3 \times 10^{-4}$ on 8 AMD MI300X (192GB) accelerators across 78.6B tokens. All training parameters and activations reside in bfloat16.

## Key Experimental Results

### Main Results
The authors evaluate dense baselines, standard LBL, and SimBal across MoE-M and MoE-L scales, accompanied by evaluation on 6 standard downstream NLP benchmarks for the MoE-L checkpoint trained on 78.6B tokens.

| Model Architecture | Load Balancing Strategy | Active Params | Total Params | Validation Perplexity (PPL) ↓ | Min Pairwise Expert Sim (Min PES) ↓ | Convergence Speedup |
|---|---|---|---|---|---|---|
| Dense-M | – | 230M | 230M | 19.468 | – | – |
| MoE-M | LBL ($\alpha=0.01$) | 230M | 627M | 14.086 | 0.0255 | Baseline |
| **MoE-M** | **SimBal** | **230M** | **627M** | **13.685** | **0.0044** | **+36.2%** |
| Dense-L | – | 761M | 761M | 10.047 | – | – |
| MoE-L | LBL ($\alpha=0.01$) | 761M | 3.14B | 8.517 | 0.0241 | Baseline |
| **MoE-L** | **SimBal** | **761M** | **3.14B** | **8.304** | **0.0028** | **+36.4%** |

Downstream evaluation on MoE-L demonstrates consistent accuracy gains across all tasks:

| Benchmark | LBL-L (Mean ± stderr) | SimBal-L (Mean ± stderr) | Absolute Gain |
|---|---|---|---|
| ARC Challenge | 22.44% ± 1.22% | 23.21% ± 1.23% | +0.77% |
| ARC Easy | 40.49% ± 1.01% | 41.16% ± 1.01% | +0.67% |
| HellaSwag | 35.45% ± 0.48% | 35.74% ± 0.48% | +0.29% |
| PIQA | 66.49% ± 1.10% | 66.81% ± 1.10% | +0.32% |
| WinoGrande | 49.72% ± 1.41% | 52.49% ± 1.40% | +2.77% |
| GLUE Benchmark | 45.10% ± 1.98% | 51.73% ± 1.97% | +6.63% |
| **Mean Across Tasks** | **43.28%** | **45.19%** | **+1.91%** |

### Ablation Study & Analysis
Ablations examine orthogonality formulations, sequence-level routing balance metrics, and inference-time expert pruning synergy.

**Orthogonality Preservation Methods Comparison (100 trials, shape $1536 \times 32$):**

| Method | Max Dev from Orthonormality ↓ | Mean L1 Distance to $I$ ↓ | Computational Characteristics |
|---|---|---|---|
| Param (Lezcano-Casado 2019) | $2.00 \times 10^{-4} \pm 2.31 \times 10^{-5}$ | $4.80 \times 10^{-5} \pm 1.60 \times 10^{-6}$ | Expensive; requires float32 casting |
| OrthoInit (Saxe et al. 2014) | $1.93 \times 10^{-4} \pm 1.88 \times 10^{-5}$ | $4.62 \times 10^{-5} \pm 1.79 \times 10^{-6}$ | Initialization only; drifts during training |
| **SimBal Trained (100 steps)** | **$1.03 \times 10^{-5} \pm 2.76 \times 10^{-6}$** | **$8.52 \times 10^{-7} \pm 5.84 \times 10^{-8}$** | **Fastest; directly trains in native bfloat16** |

**Load Balancing and Orthogonality Metrics (MoE-L):**

| Balancing Strategy | Sequence-wise Expert Utilization (SEU) | Routing Entropy | Layer-wise Gram MSE $(R^\top R - I)^2$ |
|---|---|---|---|
| LBL | 1.000 | 1.268 | $3.11 \times 10^{-2}$ |
| **SimBal** | 0.991 | 1.168 | **$2.121 \times 10^{-8}$** |

**Inference-Time Dynamic-K Expert Pruning (MoE-L, dropping experts with assignment probability $< P(E)$):**

| Pruning Threshold $P(E) <$ | SimBal PPL | SimBal Latency (s) | LBL PPL | LBL Latency (s) | Efficiency & Quality Trade-off |
|---|---|---|---|---|---|
| 0 (No pruning) | 8.317 | 620.927 | 8.536 | 619.657 | SimBal leads by 0.219 PPL |
| 0.10 | 8.364 | 571.147 | 8.542 | 575.121 | SimBal maintains better PPL than unpruned LBL |
| 0.15 | 8.598 | 503.065 | 8.621 | 543.027 | **SimBal achieves 7.4% speedup with lower PPL** |
| 0.20 | 9.380 | 472.915 | 9.057 | 495.200 | LBL shows higher redundancy-driven resilience |

### Key Findings
- **Substantial Acceleration in Convergence**: On MoE-L, SimBal reaches target loss after processing roughly 50B tokens compared to 78.6B tokens for LBL—a 36.4% reduction in required training compute. On MoE-M, SimBal reaches equivalent validation loss at 12.7B tokens versus 19.9B tokens for LBL (36.2% speedup).
- **Order-of-Magnitude Reduction in Expert Redundancy**: Minimum PES across layers drops from 0.0241 (LBL) to 0.0028 (SimBal) on MoE-L. The mean layer-wise Gram deviation MSE collapses from $3.11 \times 10^{-2}$ to $2.12 \times 10^{-8}$, demonstrating complete orthogonal decoupling.
- **Strong Statistical Significance**: Over 5 random seeds on MoE-M, LBL yields a mean perplexity of $14.051 \pm 0.026$, whereas SimBal achieves $13.691 \pm 0.039$. SimBal's mean performance is more than 13 standard deviations superior to LBL.
- **Synergy with Dynamic Pruning**: Because SimBal yields sharper, more specialized routing assignments, pruning experts below a probability threshold of 0.15 reduces inference time from 543s to 503s (a 7.4% speedup) while still maintaining better perplexity (8.598) than unpruned LBL (8.536 vs 8.621).

## Highlights & Insights
- **From Mechanical Uniformity to Metric Preservation**: The paper exposes the hidden representational penalty behind conventional uniform load balancing, reframing the load balancing challenge as preserving the geometric metric space of token representations.
- **Zero Communication Overhead and Batch Size Invariance**: SimBal relies purely on the static weight parameters of the router. It eliminates data-dependent statistics, avoiding distributed all-reduce synchronizations and scaling effortlessly to tiny per-device batch sizes.
- **Extremely Robust to Hyperparameters**: The loss scaling coefficient $\lambda_{\text{orth}}$ operates reliably across three orders of magnitude ($0.01$ to $1.0$), eliminating hyperparameter grid searches.

## Limitations & Future Work
- **Token Scale Constraints**: Pretraining compute was capped at 78.6B tokens on MoE-L. Investigating whether orthogonal specialization holds over trillion-token regimes remains an open empirical question.
- **Single Architectural Configuration**: The study focuses on dropless top-$A$ routing. The impact of token capacity limits, token-dropping regimes, or hierarchical multi-layer routing topologies has not been analyzed.
- **Future Directions**: Exploring adaptive dynamic orthogonalization schedules, hybrid router configurations, and leveraging router orthogonality priors for downstream expert merging or quantization.

## Related Work & Insights
- **vs Switch Transformers (Fedus et al., 2022)**: While Switch Transformer enforces artificial uniform routing quotas across batches, SimBal enforces orthogonal Gram alignment on router weights, eliminating expert collapse without smearing similar tokens across redundant experts.
- **vs Auxiliary-Loss-Free (DeepSeek-V3 / Wang et al., 2024)**: Loss-Free (LF) balancing dynamically adjusts bias terms on routing logits. While effective globally, LF degrades sequence-wise balance (SEU) and exhibits severe batch-size sensitivity. SimBal is data-invariant and can be combined with LF to stabilize sequence balance.
- **vs OMoE / MOORE (Liu et al., 2024; Hendawy et al., 2024)**: OMoE constrains the parameter gradients of full expert networks to remain orthogonal, incurring heavy compute. SimBal targets the router weights (representing merely 0.018% of model parameters), inducing system-wide decoupling at negligible cost.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pivots away from heuristic token balancing toward geometric metric-preserving orthogonal router weight design]
- Experimental Thoroughness: ⭐⭐⭐⭐☆ [Strong dual-scale evaluation with downstream benchmarks, statistical significance runs, and pruning analysis; evaluation on trillion tokens would be ideal]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical motivations, cohesive narrative linking geometric preservation to redundancy reduction, and well-designed PES metrics]
- Value: ⭐⭐⭐⭐⭐ [Highly practical drop-in replacement for standard MoE auxiliary losses; provides 36% faster pretraining and seamlessly fits distributed training]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts](routers_learn_the_geometry_of_their_experts_geometric_coupling_in_sparse_mixture.md)
- [\[NeurIPS 2026\] MobileMoE: Scaling On-Device Mixture of Experts](mobilemoe_scaling_on_device_mixture_of_experts.md)
- [\[NeurIPS 2026\] Tackling the Data-Parallel Load Balancing Bottleneck in LLM Serving: Practical Online Routing at Scale](https://en.papernotes.org/NeurIPS2026/llm_efficiency/tackling_the_data-parallel_load_balancing_bottleneck_in_llm_serving_practical_on/)
- [\[ICLR 2026\] DualMap: Enabling Both Cache Affinity and Load Balancing for Distributed LLM Serving](../../ICLR2026/llm_efficiency/dualmap_enabling_both_cache_affinity_and_load_balancing_for_distributed_llm_serv.md)
- [\[ICLR 2026\] Scaling Large Vision-Language Model RL Training via Efficient Load Balancing](../../ICLR2026/llm_efficiency/scaling_large_vision-language_model_rl_training_via_efficient_load_balancing.md)

</div>

<!-- RELATED:END -->
