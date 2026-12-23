---
title: >-
  [Paper Note] Cross-Model KV Cache Transfer in LLM Families: A Closed-Form
  Linear Mapping for Prefill Reuse
description: >-
  [NeurIPS 2026][Others][KV Cache Transfer] A gradient-free, per-head closed-form
  ridge mapper with RoPE decoupling achieves 2.7–25x prefill speedup while
  retaining 73–98% downstream accuracy across model families.
tags:
  - NeurIPS 2026
  - Others
  - KV Cache Transfer
  - Linear Mapping
  - Prefill Acceleration
date: 2026-10-29
content_hash: 352d7fbffb9eb83f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/) for clean math rendering, diagrams, and cross-venue search.

# Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse

**Conference**: NeurIPS 2026  
**arXiv**: [2608.03893](https://arxiv.org/abs/2608.03893)  
**Area**: LLM Efficiency  
**Keywords**: KV cache transfer, cross-model reuse, ridge regression mapping, prefill acceleration, LLM families  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/cross_model_kv_cache_transfer_in_llm_families_a_closed_form_linear_mapping_for_p/)  

## TL;DR
Addressing the substantial prefill overhead incurred when switching between different-sized models in an LLM family, this paper proposes a gradient-free, per-head closed-form ridge mapper with RoPE decoupling that achieves a 2.7–25× prefill speedup while retaining 73–98% of standalone downstream accuracy on matched-KV pairs.

## Background & Motivation
In modern production LLM serving, agentic workflows and multi-turn dialogues accumulate extensive context lengths. To balance latency, inference cost, and response quality, systems increasingly employ multi-model orchestration strategies—such as cost-quality cascading, dynamic mid-conversation model handoffs, and adaptive query routing across different-sized members of a model family (e.g., Qwen3, Llama 3.1, Ministral 3). While family members share fundamental architectures, tokenizers, and substantial pretraining data, any model swap currently forces the receiving model to re-execute a complete forward prefill pass from scratch over the entire accumulated context. This re-prefill penalty scales with both the prompt length and the receiver's parameter size, creating a severe bottleneck for time-to-first-token (TTFT).

Although intra-model techniques such as prefix caching and cross-layer KV sharing mitigate redundant computation within a single model, cross-model KV cache transfer faces substantial representational disparities: source and target models differ in layer count, hidden dimensionality, and KV head configurations. Prior cross-model transfer methods rely on training-time gradient descent—such as learning neural fusers, training latent-space communication adapters, or restricting operations to architecturally identical fine-tuned variants. These learned approaches require significant compute for training and tuning, which hinders plug-and-play adoption in production serving systems.

This work uncovers that cross-model KV representations between matched-KV family pairs exhibit remarkable linear structure. **Core idea: exploit the inherent linear structure of cross-model KV representations by designing a position-decoupled, closed-form per-head ridge regression mapper that accurately reconstructs the target's KV cache without backpropagation, skipping receiver prefill entirely.**

## Method

### Overall Architecture
The proposed cross-model KV cache transfer pipeline comprises three primary steps: first, stripping the Rotary Position Embedding (RoPE) from the source key cache to operate within a position-invariant content space; second, applying cross-layer source selection to select the top-$k$ most predictive source layers for each target layer based on $R^2$ variance explained; and third, fitting and evaluating independent, closed-form per-head ridge regressions to project source KV features into the target's expected space, followed by reapplying target RoPE before direct decode generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Model Prefilled KV Cache<br/>Ks (with RoPE), Vs"] --> B["RoPE Decoupling & Content Space Mapping<br/>Inverse rotation yields position-free keys"]
    B --> C["Cross-Layer Source Selection<br/>Greedy/R2-based selection of top-k source layers"]
    C --> D["Per-Head Closed-Form Ridge Regression<br/>Gradient-free analytical solve for projection W*"]
    D --> E["Target RoPE Re-encoding & Cache Assembly<br/>Apply target positional rotations and load"]
    E --> F["Target Model Generation Decoding<br/>Directly decode, bypassing target prefill"]
```

### Key Designs

**1. Per-Head Closed-Form Ridge Regression: Decoupling Head Capacity and Stabilizing Covariances**
To bridge the dimensional and structural mismatch across models where layer count $L_s \neq L_t$, KV head count $n_{\text{kv}}^s \neq n_{\text{kv}}^t$, and head dimension $d_h^s, d_h^t$ may diverge, the mapper decomposes the global representation transfer into independent linear regressions per target layer $l$ and head $h$:

$$\hat{\mathbf{K}}_t^{l,h} = \mathbf{X}_K^l \mathbf{W}_K^{l,h} + \mathbf{b}_K^{l,h}, \qquad \hat{\mathbf{V}}_t^{l,h} = \mathbf{X}_V^l \mathbf{W}_V^{l,h} + \mathbf{b}_V^{l,h}$$

Here, $\mathbf{X} \in \mathbb{R}^{N \times (k \cdot n_{\text{kv}}^s \cdot d_h^s)}$ stacks features from $N$ calibration tokens. Because concatenating features across multiple source layers creates high dimensionality and substantial collinearity, standard ordinary least squares (OLS) yields ill-conditioned covariance matrices $\mathbf{X}^\top \mathbf{X}$. Incorporating a Tikhonov regularization parameter ($\lambda = 0.01$) guarantees numerical stability without gradient optimization:

$$\mathbf{W}^* = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^\top \mathbf{Y}$$

Centering $\mathbf{X}$ and $\mathbf{Y}$ prior to solving recovers the intercept as $\mathbf{b} = \bar{\mathbf{Y}} - \bar{\mathbf{X}}\mathbf{W}^*$. Fitting takes only 47–87 minutes on a single 8×H100 node across millions of tokens, with $\mathbf{X}^\top \mathbf{X}$ computed once per target layer and shared across all its heads.

**2. Cross-Layer Source Selection: Exploiting Complementary Representations Across Depths**
Due to depth differences between smaller and larger models, semantic representations evolve at different rates, meaning a naive one-to-one layer mapping is suboptimal. Probing Qwen3 14B→32B demonstrates that a single source layer explains only 56% of key variance and 32% of value variance, but concatenating multiple source layers boosts the explained variance ($R^2$) to 79% and 65%, respectively.

For each target layer $l$, the mapper identifies the top-$k$ most informative source layers $\{l_1, \ldots, l_k\}$ ranked by head-averaged $R^2$ on RoPE-stripped calibration tokens. All Key heads across these $k$ chosen source layers are concatenated into a joint design matrix:

$$\mathbf{X}_K^l = [\bar{\mathbf{K}}_s^{l_1} \,\|\, \bar{\mathbf{K}}_s^{l_2} \,\|\, \cdots \,\|\, \bar{\mathbf{K}}_s^{l_k}]$$

An identical operation is performed for Value heads. Sharing this multi-source feature set across all heads in target layer $l$ enables cross-head and cross-depth feature blending, providing the necessary capacity to bridge depth disparities across model scales.

**3. RoPE Decoupling & Content-Space Mapping: Enabling Length Generalization**
Modern autoregressive Transformers apply Rotary Position Embeddings (RoPE) to keys, resulting in position-coupled representations $\mathbf{k}_{\text{RoPE}}(t) = \mathbf{R}_\Theta(t) \mathbf{k}_{\text{content}}$. Directly fitting a linear regression on RoPE-coupled keys binds the transformation to the specific sequence positions present in the calibration set, causing severe failure when extrapolating to longer contexts.

The framework completely decouples positional rotation from semantic content. By leveraging the orthogonality of $\mathbf{R}_\Theta(t)$, the mapper applies an exact inverse rotation $\mathbf{R}_{\Theta_s}^{-1}(t)$ to source keys before linear projection, maps them in position-free content space, and then applies the target's rotation $\mathbf{R}_{\Theta_t}(t)$:

$$\hat{\mathbf{K}}_t = \left( \mathbf{K}_s \mathbf{R}_{\Theta_s}^{-1}(t) \mathbf{W}_K + \mathbf{b}_K \right) \mathbf{R}_{\Theta_t}(t)$$

Because values carry no positional encoding, they are mapped directly. This decoupling allows the mapper to be calibrated on short sequences (e.g., 1,024 tokens) yet remain invariant and fully functional across long context windows up to 32k tokens.

## Key Experimental Results

### Main Results
The method was evaluated on six matched-KV model pairs across three representative LLM families (Qwen3, Llama 3.1, Ministral 3) under the small-to-large (S→L) transfer setting. Downstream benchmarks encompass common-sense reasoning and scientific QA (ARC-C, HellaSwag, WinoGrande, MMLU) as well as multi-step mathematical reasoning (GSM8K).

| Family & Pair | Selected $k$ | Avg Retention | Floor-Norm Avg (Avg_fn) | ARC-C | HellaSwag | WinoGrande | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|---|
| **Chance Floor** | — | — | — | 25.0% | 25.0% | 50.0% | 25.0% | ≈0.0% |
| **Qwen3 14B→32B** | 8 | 97.6% | 96.3% | 101.0% | 97.6% | 98.5% | 95.0% | 95.6% |
| **Qwen3 8B→32B** | 12 | 87.5% | 80.7% | 94.0% | 95.2% | 91.0% | 88.5% | 68.8% |
| **Llama 3.1 8B→70B** | 20 | 72.8% | 62.9% | 90.9% | 94.4% | 87.1% | 73.3% | 18.2% |
| **Ministral 3 3B→8B** | all (26) | 76.2% | 65.9% | 90.6% | 93.3% | 91.3% | 69.4% | 36.6% |
| **Ministral 3 3B→14B** | 20 | 44.2% | 14.7% | 43.6% | 68.0% | 74.0% | 32.0% | 3.2% |
| **Ministral 3 8B→14B** | 12 | 41.6% | 11.1% | 40.7% | 58.7% | 74.2% | 32.7% | 1.6% |

### Ablation Study
Component ablations on Qwen3 14B→32B along with nonlinear mapper substitutions highlight the critical levers of transfer performance:

| Configuration / Variant | ARC-C | HellaSwag | WinoGrande | MMLU | GSM8K | WikiText-2 PPL | Note |
|---|---|---|---|---|---|---|---|
| **Full (k=8, ridge, content-space)** | 61.60 | 80.70 | 68.98 | 78.09 | 90.98 | 7.33 | Full proposed method |
| **− inference RoPE** | 44.97 | 75.39 | 56.59 | 25.79 | 4.17 | 7.70 | Fit-vs-eval positional mismatch degrades MMLU/GSM8K |
| **− all RoPE (fully coupled fit & eval)** | 61.09 | 80.73 | 68.59 | 77.70 | 90.98 | 7.35 | Performs well within 1024 tokens but lacks length transferability |
| **− RoPE − cross-layer (k=1)** | 27.65 | 44.81 | 51.78 | 26.07 | 0.38 | 22.73 | Single-source layer is insufficient, catastrophic drop |
| **$k=1$ − ridge (pure OLS)** | 36.43 | 62.26 | 51.22 | 51.26 | 1.44 | 9.86 | Ill-conditioned collinear features reduce stability |

Substituting the linear ridge mapper with a 2-layer MLP (1,024 hidden units with ReLU):
- On **Ministral 3B→14B**, HellaSwag retention jumps from 68.0% to 92.3% (**+24.3 pp**);
- On **Ministral 8B→14B**, HellaSwag retention improves from 58.7% to 95.5% (**+36.8 pp**);
- On already-linear pairs like **Qwen3 14B→32B**, the MLP performs on par with ridge (97.3% vs. 97.6%, −0.3 pp).

### Key Findings
- **Cross-Layer Concatenation is Essential**: Moving from $k=1$ to $k=8$ increases key $R^2$ from 0.557 to 0.791. Performance saturates around $k=8 \sim 12$ for closer pairs, while larger architectural gaps (e.g., Llama 8B→70B) continue benefiting up to $k=20 \sim 24$.
- **Error Placement in Subspaces Dictates Success**: Calibration $R^2$ does not correlate with downstream accuracy retention ($r = -0.20$), whereas the cosine similarity of attention outputs strongly predicts downstream performance ($r = +0.57$). The MLP succeeds on failure pairs because it redistributes reconstruction residuals away from attention-sensitive subspaces (lowering K-concentration by ~2.5), rather than simply minimizing raw Euclidean error.
- **Substantial Prefill Speedups**: On Qwen3 14B→32B at 32k context, re-prefill takes 6,975.3 ms, whereas the linear mapper completes in 277.6 ms—delivering a **25.1× speedup** that drastically cuts time-to-first-token in cascaded serving.

## Highlights & Insights
- **Elegance of Closed-Form Linear Transfer**: The discovery that cross-model KV caches within LLM families exhibit strong linear structure enables training-free, exact analytical solutions that eliminate the complexity and instability of neural fusers.
- **Error Concentration Diagnostic**: Formulating error sensitivity via the singular vectors of the query matrix $Q$ reveals that error alignment matters far more than error magnitude, establishing a clear theoretical foundation for future attention-aware objectives.
- **Production-Friendly Offloading & Multi-Turn Stability**: The mappers require only 4–12 GB of host memory and can be paged into device memory on demand. Across 10-turn CoQA dialogues, handoff drift remained minimal (0.33 pp/turn), confirming robust multi-turn stability.

## Limitations & Future Work
- **Restricted to Matched-KV Configurations**: Current experiments assume identical KV head count and per-head dimensions ($n_{\text{kv}}^s = n_{\text{kv}}^t, d_h^s = d_h^t$); extending closed-form mappings to mismatched or asymmetric KV configurations remains open.
- **Nonlinear Degradation on Select Pairs**: Certain scale jumps (e.g., Ministral 8B→14B) encounter nonlinear representation drift that causes pure linear regression to fail, necessitating a gradient-trained MLP fallback.
- **Cross-Family Generalization Unproven**: The linear mapping hypothesis was validated exclusively within model families; transferring KV caches across entirely distinct model families (e.g., Qwen3 to Llama 3) involves vocabulary and tokenizer shifts not covered by this study.

## Related Work & Insights
- **vs C2C / LatentAlign**: Prior approaches train separate neural networks or learned latent-space communication channels with gradient descent; this work demonstrates that closed-form ridge regression achieves competitive retention without any gradient-based training.
- **vs DroidSpeak**: DroidSpeak restricts KV cache sharing to identical architectures; this work successfully transfers KV representations across models with different layer counts and parameter scales.
- **vs IAM**: IAM transfers only attention pattern distributions; this method directly transfers key and value tensor representations, eliminating the target model's attention computation overhead entirely.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Uncovers the linear structure of cross-model KV caches in LLM families and devises a principled, training-free RoPE-decoupled ridge transfer framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluations across 3 model families, 6 matched-KV pairs, 5 standard benchmarks plus perplexity, detailed ablations, latency sweeps up to 32k tokens, and error subspace analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity, rigorous mathematical formulations, and compelling mechanistic explanations connecting empirical gains to attention subspace properties.
- Value: ⭐⭐⭐⭐⭐ Directly addresses the prefill bottleneck in multi-model serving, providing a practical, scalable foundation for cost-quality cascading in agentic LLM systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CompactAttention: Accelerating Chunked Prefill with Block-Union KV Selection](https://en.papernotes.org/NeurIPS2026/llm_efficiency/compactattention_accelerating_chunked_prefill_with_block_union_kv_selection/)
- [\[NeurIPS 2026\] PatchKV: Weight-Space Compensation of KV Cache](https://en.papernotes.org/NeurIPS2026/llm_efficiency/patchkv_weight_space_compensation_of_kv_cache/)
- [\[NeurIPS 2026\] Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://en.papernotes.org/NeurIPS2026/llm_efficiency/reformulating_kv_cache_eviction_problem_for_long-context_llm_inference/)
- [\[ICLR 2026\] ICaRus: Identical Cache Reuse for Efficient Multi-Model Inference](../../ICLR2026/llm_efficiency/icarus_identical_cache_reuse_for_efficient_multi-model_inference.md)
- [\[ICLR 2026\] QuoKA: Query-Oriented KV Selection for Efficient LLM Prefill](../../ICLR2026/llm_efficiency/quoka_query-oriented_kv_selection_for_efficient_llm_prefill.md)

</div>

<!-- RELATED:END -->
