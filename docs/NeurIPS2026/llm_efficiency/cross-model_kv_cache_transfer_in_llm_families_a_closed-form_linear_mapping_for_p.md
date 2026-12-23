---
title: >-
  [Paper Note] Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse
description: >-
  [NeurIPS 2026][LLM Efficiency][KV Cache Transfer] A gradient-free closed-form ridge mapper with RoPE decoupling that enables cross-model KV cache transfer across LLM family scales, skipping re-prefill with 73-98% retention and up to 25x speedup.
tags:
  - NeurIPS 2026
  - LLM Efficiency
  - KV Cache Transfer
  - Prefill Acceleration
  - Linear Alignment
date: 2026-12-01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/) for clean math rendering, diagrams, and cross-venue search.

# Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse

**Conference**: NeurIPS 2026  
**arXiv**: [2608.03893](https://arxiv.org/abs/2608.03893)  
**Paper**: [arXiv:2608.03893](https://arxiv.org/abs/2608.03893)  
**Area**: LLM Efficiency  
**Keywords**: Cross-Model KV Cache Transfer, Prefill Acceleration, Closed-Form Ridge Regression, RoPE Decoupling, LLM Families  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/)  

## TL;DR
Addressing the heavy re-prefill cost when switching models across scales within an LLM family, this paper introduces a gradient-free, per-head closed-form ridge regression mapper with cross-layer selection and RoPE decoupling, retaining 73%–98% downstream accuracy while achieving 2.7–25× prefill speedups.

## Background & Motivation
Modern production serving systems for large language models increasingly handle long multi-turn agentic workflows where conversational context accumulates to tens of thousands of tokens. To navigate the tradeoff between inference cost and response quality, serving architectures widely deploy multi-model orchestration strategies—such as cost-quality cascading, mid-conversation model handoff, and speculative routing—that alternate between smaller and larger members of the same model family. However, conventional prefix caching mechanisms only operate within an identical model across repetitive queries. Whenever a request swaps from a source model to a different receiver model, the receiver cannot read the foreign cache format and is forced to re-execute the entire forward prefill pass from scratch over the entire prompt, introducing prohibitive computational redundancy, GPU memory bandwidth strain, and severe time-to-first-token (TTFT) latency.

The fundamental tension stems from the substantial architectural disparities across model scales: source and target models differ in parameter counts, layer depths, and intermediate hidden representations, preventing direct reuse of the raw tensor cache. Previous attempts to achieve cross-model KV sharing have required either training heavy parameter-heavy neural fusers or learned latent-space adapters with gradient descent (e.g., C2C, LatentAlign), or were strictly constrained to architecturally identical models or superficial attention pattern transfer (e.g., DroidSpeak, IAM). These prior paradigms incur considerable training and serving overhead, making them impractical for nimble, cost-effective deployment.

This paper discovers that representation geometries across models from the same family exhibit surprisingly strong linear structure due to shared pretraining corpora and inductive biases. For instance, on Qwen3 14B to 32B, multiple source layers linearly explain up to 79% of variance in target keys and 65% in values. **Core idea: formulate cross-model KV cache transfer as a position-free, per-head linear projection solved in closed form via ridge regression on a small calibration set, combined with cross-layer feature selection and RoPE decoupling, enabling zero-gradient, length-generalizable, and highly accelerated prefill reuse.**

## Method

### Overall Architecture
The objective of cross-model KV cache transfer is to learn a mapping $f: \mathcal{C}_{\mathcal{S}} \to \hat{\mathcal{C}}_{\mathcal{T}}$ such that the target receiver model $\mathcal{T}$ can directly decode from the reconstructed cache $\hat{\mathcal{C}}_{\mathcal{T}}$ while closely matching the downstream accuracy of its own full-prefill cache $\mathcal{C}_{\mathcal{T}}$. The end-to-end mapping pipeline consists of three sequential modular stages:
1. **RoPE Decoupling and Position Inversion**: Given the source model's key cache, the system inverts the orthogonal rotary position embedding matrix, transforming position-rotated keys into a pure, position-free semantic content space;
2. **Cross-Layer Source Selection and Concatenation**: For each target layer, the framework selects the top-$k$ most predictive source layers based on offline univariate $R^2$ scores, concatenating all key-value head activations across selected layers into a rich composite input feature;
3. **Per-Head Closed-Form Ridge Solve and Target RoPE Injection**: Independent ridge projection matrices are evaluated in closed form for each target head without parameter sharing. At inference time, the mapped key representations are injected with the target model's rotary positional embeddings before populating the target KV cache for generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Model KV Cache Input<br/>K carries source RoPE; V has no position encoding"] --> B["RoPE Decoupling & Position Inversion<br/>Orthogonal transpose inverts rotation to content space"]
    B --> C["Cross-Layer Source Selection & Concatenation<br/>Select top-k source layers by R² and concatenate heads"]
    C --> D["Per-Head Closed-Form Ridge Projection<br/>Independent closed-form solves; zero gradient training"]
    D --> E["Target RoPE Injection & Cache Assembly<br/>Inject target RoPE rotation; format final target KV"]
    E --> F["Target Model Skips Prefill and Decodes Immediately"]
```

### Key Designs

**1. Per-Head Ridge Regression: Gradient-Free Decoupled Linear Solves**
Target models differ from source models in depth ($L_s \neq L_t$), hidden dimensions, and attention head configurations. To bypass fragile multi-layer joint optimization, the proposed framework decomposes the global cache transfer into independent linear regressions for every individual layer $l$ and KV head $h$ in the target model:
$$\hat{\mathbf{K}}_{t}^{l,h} = \mathbf{X}_{K}^{l} \mathbf{W}_{K}^{l,h} + \mathbf{b}_{K}^{l,h}, \qquad \hat{\mathbf{V}}_{t}^{l,h} = \mathbf{X}_{V}^{l} \mathbf{W}_{V}^{l,h} + \mathbf{b}_{V}^{l,h}$$
Because the concatenated source features span thousands of dimensions and exhibit strong collinearity across top-$k$ layers, $\mathbf{X}^\top \mathbf{X}$ is ill-conditioned. The authors apply Tikhonov regularization with penalty $\lambda = 0.01$, arriving at the closed-form global optimum:
$$\mathbf{W}^{*} = (\mathbf{X}^{\top} \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^{\top} \mathbf{Y}$$
Centering the features upfront yields the bias $\mathbf{b} = \bar{\mathbf{Y}} - \bar{\mathbf{X}} \mathbf{W}^*$. Crucially, this requires zero gradient backpropagation, and the dominant covariance matrix formation $\mathbf{X}^\top \mathbf{X}$ ($\mathcal{O}(N d_s^2)$) is computed only once per target layer and shared across all its heads, completing the entire offline fit in 47–87 minutes on an 8×H100 node.

**2. Cross-Layer Source Selection: Breaking Rigid Depth Correspondence**
Because source and receiver models possess disparate depths (e.g., an 8B model possesses a 2.5× depth gap relative to a 70B model), forcing a 1:1 or uniform layer mapping discards crucial intermediate information. Empirical probes reveal that a single source layer captures only 56% of Key variance and 32% of Value variance in the target. In contrast, predictive signals are distributed across multiple network depths. The mapper ranks all candidate source layers by head-averaged $R^2$ on calibration data and selects the top-$k$ most informative source layers $\{l_1, \dots, l_k\}$. Concatenating these $k$ layers into $\mathbf{X}^l$ raises explained variance to 79% for Keys and 65% for Values on Qwen3 14B→32B (at $k=8$), enabling the linear solver to effectively synthesize missing layer representations.

**3. Content-Space Mapping: Position-Free RoPE Decoupling**
Rotary Position Embedding (RoPE) rotates key vectors by token positions $t$: $\mathbf{k}_{\text{RoPE}}(t) = \mathbf{R}_{\Theta}(t) \mathbf{k}_{\text{content}}$. Fitting regression directly on raw rotated keys entangles semantic features with positional phases, overfitting the mapper to the 1024-token calibration distribution and catastrophic failure on longer contexts. Taking advantage of the exact orthogonality of RoPE rotation matrices ($\mathbf{R}_{\Theta}^{-1}(t) = \mathbf{R}_{\Theta}^\top(t)$), the mapper strips the source rotation prior to regression and performs the linear transformation purely within the content space:
$$\hat{\mathbf{K}}_{t} = \left( \mathbf{K}_{s} \mathbf{R}_{\Theta_s}^{-1}(t) \mathbf{W}_{K} + \mathbf{b}_{K} \right) \mathbf{R}_{\Theta_t}(t)$$
Because the weights $\mathbf{W}_K$ operate in a position-invariant manifold, the mapper naturally extrapolates to long evaluation contexts up to 32k tokens without performance degradation, incurring only negligible element-wise vector operations.

### Loss & Training
The framework is strictly **gradient-free**. Calibration uses only 500 unannotated text sequences from FineWeb-Edu, sliced to 1024 tokens and subsampled with stride 4, providing $N \approx 128\text{K}$ token observations per head. Fitting across all heads takes $\sim$50 minutes on a single node of 8×H100 GPUs, yielding weight footprints between 4 GB and 12 GB that reside comfortably in host CPU RAM or disk. For deeper analytical comparisons on stubborn pairs, the authors also trained a non-linear MLP baseline (2 hidden layers of 1024 units with ReLU) using Adam and MSE loss for 20 epochs, shedding light on the geometry of residual error redistribution.

## Key Experimental Results

### Main Results
The primary evaluation explores small-to-large (S→L) transfer across six matched-KV model pairs across three open model families (Qwen3, Llama 3.1, Ministral 3), evaluating downstream retention on ARC-Challenge, HellaSwag, WinoGrande, MMLU, and GSM8K.

| Family | Pair (Selected $k$) | Average Retention (Avg) | Floor-Normalized Avg ($\text{Avg}_{\text{fn}}$) | ARC-C | HellaSwag | WinoGrande | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|---|
| **Chance Floor** | — | — | — | 25.0% | 25.0% | 50.0% | 25.0% | ≈0.0% |
| **Qwen3** | 14B → 32B ($k=8$) | **97.6%** | **96.3%** | 101.0% | 97.6% | 98.5% | 95.0% | 95.6% |
| **Qwen3** | 8B → 32B ($k=12$) | **87.5%** | **80.7%** | 94.0% | 95.2% | 91.0% | 88.5% | 68.8% |
| **Llama 3.1** | 8B → 70B ($k=20$) | **72.8%** | **62.9%** | 90.9% | 94.4% | 87.1% | 73.3% | 18.2% |
| **Ministral 3**| 3B → 8B ($k=\text{all}$) | **76.2%** | **65.9%** | 90.6% | 93.3% | 91.3% | 69.4% | 36.6% |
| **Ministral 3**| 3B → 14B ($k=20$) | 44.2% | 14.7% | 43.6% | 68.0% | 74.0% | 32.0% | 3.2% |
| **Ministral 3**| 8B → 14B ($k=12$) | 41.6% | 11.1% | 40.7% | 58.7% | 74.2% | 32.7% | 1.6% |

### Ablation Study
On the top-performing Qwen3 14B → 32B pair, components are systematically peeled away to measure their individual impact on downstream performance and perplexity.

| Configuration | ARC-C | HellaSwag | WinoGrande | MMLU | GSM8K | WikiText-2 PPL | Note |
|---|---|---|---|---|---|---|---|
| **Full ($k=8$, Ridge, Content-space)** | **61.60** | **80.70** | **68.98** | **78.09** | **90.98** | **7.33** | Full decoupled linear mapper |
| − inference RoPE | 44.97 | 75.39 | 56.59 | 25.79 | 4.17 | 7.70 | Mismatch between fit and eval space |
| − all RoPE (fit + inference) | 61.09 | 80.73 | 68.59 | 77.70 | 90.98 | 7.35 | Matches full on 1k, lacks long-context generality |
| − RoPE − cross-layer ($k=1$) | 27.65 | 44.81 | 51.78 | 26.07 | 0.38 | 22.73 | Severe information starvation; GSM8K collapses |
| − RoPE − cross-layer − ridge | 36.43 | 62.26 | 51.22 | 51.26 | 1.44 | 9.86 | Standard OLS suffers numerical instability |

In the non-linear mapper comparison, substituting an MLP for ridge on the two degraded Ministral pairs yields dramatic recoveries: HellaSwag retention surges from 68.0% to 92.3% (+24.3 pp) on Ministral 3B → 14B and from 58.7% to 95.5% (+36.8 pp) on Ministral 8B → 14B.

### Key Findings
- **Cross-Layer Concatenation is Essential**: Setting $k=1$ collapses performance across all evaluation tasks; aggregating multi-layer inputs with $k \ge 8$ is necessary to recover intermediate representations across depth disparities.
- **Error Subspace Placement Trumps Global Reconstruction**: Across 12 cross-model evaluation setups, calibration $R^2$ exhibits virtually no correlation with downstream retention (Pearson $r = -0.20$), whereas the cosine similarity of reconstructed attention outputs against ground truth correlates strongly with retention ($r = +0.57$). The non-linear MLP recovers performance on degraded pairs specifically by steering reconstruction error away from attention-sensitive query singular subspaces ($K$-concentration dropping by $\sim$2.5).
- **Major Latency Reductions and Stable Multi-Turn Drift**: On Qwen3 14B ↔ 32B across prompt lengths from 64 to 32,768 tokens, mapper latency grows slowly from 14.0 ms to 277.6 ms, whereas re-prefill surges from 61.7 ms to 6975.3 ms, unlocking **4.4× to 25.1× speedups**. In a 10-turn CoQA handoff benchmark, downstream accuracy drift widens by only 1.7 pp.

## Highlights & Insights
- **Linear Alignment Sufficient for KV Reuse**: Demonstrates that inter-model representation spaces within an LLM family are fundamentally linearly aligned, rendering expensive neural adapter training unnecessary for cross-model KV transfer.
- **Orthogonal RoPE Factoring**: Neatly decouples position encoding from semantic content using exact inverse matrix operations, enabling lightweight linear weights to generalize to arbitrary long-context deployments.
- **Subspace-Aware Diagnostic Paradigm**: Uncovers that downstream attention ignores errors in null query subspaces, establishing attention-output cosine and error concentration as far more reliable evaluation metrics than standard mean squared error.

## Limitations & Future Work
- **Constrained to Matched-KV Configurations**: Current experiments strictly assume identical KV head count $n_{\text{kv}}$ and per-head dimension $d_h$, leaving mismatched GQA configurations and cross-family transfer unexplored.
- **Degradation on Architectural Jumps**: Pairs exhibiting divergent post-training recipes or deeper structural differences (e.g., Ministral 14B) degrade under purely linear mappers, necessitating learned non-linear MLPs.
- **Cross-Node Transfer Overhead**: Although prefill compute latency is slashed by up to 25×, physical network latency for migrating multi-gigabyte KV caches across distinct GPU nodes must be factored into distributed deployments.

## Related Work & Insights
- **vs C2C (Fu et al., 2026)**: C2C requires training multi-layer neural fusers via gradient descent; this work proves that closed-form ridge regression achieves competitive retention with zero training overhead.
- **vs LatentAlign (Dery et al., 2026)**: LatentAlign maps activations through learned shared latent vectors; this work establishes direct closed-form cross-layer transformations between native KV spaces.
- **vs IAM (Zhao et al., 2025)**: IAM maps only coarse attention weight patterns; this approach transfers full-fidelity Key-Value tensor values, preserving deeper decoding accuracy.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First to discover the linear structure in family-level KV caches and formulate prefill reuse as a closed-form regression problem.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous coverage across three model families, multi-task benchmarks, ablation studies, and geometric subspace analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, elegant mathematical formulation, and convincing mechanistic explanations.
- Value: ⭐⭐⭐⭐⭐ Highly practical breakthrough for low-latency agentic serving, model cascades, and long-context inference systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://en.papernotes.org/NeurIPS2026/llm_efficiency/reformulating_kv_cache_eviction_problem_for_long-context_llm_inference/)
- [\[NeurIPS 2026\] Fast KVzip: Efficient and Accurate LLM Inference with Gated KV Eviction](fast_kvzip_efficient_and_accurate_llm_inference_with_gated_kv_eviction.md)
- [\[NeurIPS 2026\] D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting](d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting.md)
- [\[NeurIPS 2026\] Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs](https://en.papernotes.org/NeurIPS2026/llm_efficiency/memory_inception_latent_space_kv_cache_manipulation_for_steering_llms/)
- [\[NeurIPS 2026\] To Copy or Not to Copy: Controlling Speculative Decoding via Intrinsic Model Signals](https://en.papernotes.org/NeurIPS2026/llm_efficiency/to_copy_or_not_to_copy_controlling_speculative_decodin/)

</div>

<!-- RELATED:END -->
