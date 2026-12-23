---
title: >-
  [Paper Note] Training Transformers for KV Cache Compressibility
description: >-
  [NeurIPS 2026][model_compression][KV Cache Compression] Formalizes KV compressibility as a representational property, proving transformers admit both compressible and non-compressible implementations, and introduces KV-CAT to train compressible representations via train-time sparsification and self-distillation.
tags:
  - NeurIPS 2026
  - model_compression
  - KV Cache Compression
  - Large Language Models
  - Continued Pretraining
  - Long-Context Inference
date: 2026-10-30
content_hash: 512bcf3981ac28ea
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/training_transformers_for_kv-cache_compressibility/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/training_transformers_for_kv-cache_compressibility/) for clean math rendering, diagrams, and cross-venue search.

# Training Transformers for KV Cache Compressibility

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05971](https://arxiv.org/abs/2605.05971)  
**OpenReview**: [https://openreview.net/forum?id=igMG5UgMAj](https://openreview.net/forum?id=igMG5UgMAj)  
**Paper**: [https://arxiv.org/abs/2605.05971](https://arxiv.org/abs/2605.05971)  
**Code**: Pending Release  
**Area**: Model Compression  
**Keywords**: KV Cache Compression, Model Compression, Continued Pretraining, Self-Distillation, Long-Context Inference  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/training_transformers_for_kv-cache_compressibility/](https://en.papernotes.org/NeurIPS2026/model_compression/training_transformers_for_kv-cache_compressibility/)  

## TL;DR
Addressing the fundamental limitation that post-hoc KV cache compression is constrained by the frozen internal representations of pretrained models, this work formalizes KV compressibility, proves it is representation-dependent, and proposes KV-Compression Aware Training (KV-CAT) to incentivize compressible representations via dynamic train-time sparsification and self-distillation.

## Background & Motivation
The widespread deployment of autoregressive large language models in long-horizon scenarios—ranging from repository-level code comprehension and long document analysis to persistent agent memory—faces severe memory and decode-time latency bottlenecks. During inference, models must store key and value vectors across all layers and attention heads for every historical token. This key–value (KV) cache grows linearly with prefix length, serving as the primary barrier to high-throughput long-context serving. To alleviate this issue, a substantial body of recent research explores post-hoc context compression, spanning heuristic token eviction methods (such as H2O and StreamingLLM) to optimization-based KV compaction techniques (such as Cartridges and Attention Matching) that seek to compress prefix slots at inference time.

However, existing post-hoc compression methods share a crucial underlying assumption: they operate exclusively on frozen pretrained checkpoints. Consequently, their compression efficacy is fundamentally bounded by the geometric amenability of the internal representations established during unconstrained pretraining. From an expressivity and information-theoretic standpoint, two distinct transformers can produce identical next-token probability distributions on the same sequence while employing radically different internal KV representations. Standard next-token prediction provides no inductive bias favoring low-dimensional or compressible KV spaces, frequently driving the model toward solutions that are functionally correct in dense forward passes but inherently resistant to post-hoc pruning or low-rank compaction.

This paper shifts the research focus from designing more intricate post-hoc compression algorithms to directly training transformers with compressible KV representations. The authors formally define $(N, \varepsilon, r)$-KV-compressibility and prove that almost any sequence-to-vector function admits both highly compressible and intrinsically incompressible transformer implementations. **Core idea: Introduce compression-oriented inductive biases during training via KV-Compression Aware Training (KV-CAT), a continued pretraining procedure that couples dynamic train-time KV sparsification using lightweight linear routers with self-distillation and dense anchoring, encouraging the model to reorganize its internal representations into a highly compressible geometry without degrading uncompressed generative performance.**

## Method

### Overall Architecture
KV-CAT operates as a lightweight continued pretraining (CPT) pipeline initialized from a standard pretrained causal language model. The core forward computation is structured into dual parallel execution paths: a dense forward pass and a masked (sparsified) forward pass. In the masked path, lightweight learned routers are placed between consecutive layer groups to compute dynamic token importance scores, masking out KV slots below a threshold during self-attention computation. In the dense path, all KV slots remain active to preserve full uncompressed context processing.

The optimization objective combines three complementary losses: a self-distillation loss ($\mathcal{L}_{\mathrm{mask}}$) aligning the masked output distribution to the dense teacher distribution via Kullback-Leibler divergence with stop-gradients; a budget loss ($\mathcal{L}_{\mathrm{budget}}$) regularizing the router retention rate toward a target fraction $\rho$; and a standard next-token prediction anchor loss ($\mathcal{L}_{\mathrm{anchor}}$) on the unmasked forward pass to ground uncompressed capabilities. During evaluation and deployment, the auxiliary routing modules are discarded, yielding a standard dense transformer whose KV cache is inherently receptive to existing post-hoc compression algorithms such as Attention Matching or gradient-based compaction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input sequence a"] --> B["Dual-path forward computation"]
    B --> C["Linear router & KV slot masking<br/>Causal linear summary + cosine importance scoring"]
    B --> D["Dense unmasked forward pass<br/>Standard causal attention with full KV cache"]
    C --> E["Sparsified output distribution<br/>Only active KV slots attend"]
    D --> F["Dense anchor loss L_anchor<br/>Standard NTP preserving base model capabilities"]
    E & D --> G["Self-distillation loss L_mask<br/>KL(sg[p_dense] || p_mask)"]
    C --> H["Budget regularization loss L_budget<br/>Constrains mean keep rate toward target rho"]
    G & F & H --> I["Joint backward pass & parameter update<br/>Updates transformer and router weights"]
```

### Key Designs

**1. Theoretical Formulation of KV Compressibility: Representations Determine Compression Limits**

To isolate the structural mechanism behind compression limits, the paper formalizes a KV cache compression policy as a collection of functions $\mathsf{C} = (\mathsf{c}_1, \dots, \mathsf{c}_L)$, where each $\mathsf{c}_\ell$ compresses a prefix KV cache of length $n$ into $r(n) \le n$ slots. A transformer is defined as $(N, \varepsilon, r)$-compressible if there exists a policy $\mathsf{C}$ such that for any prefix $\bm{a}$ and suffix $\bm{b}$, the output of the prefix-compressed model is within $\varepsilon$ of the uncompressed model. Theorem 3.1 establishes that for almost any non-trivial sequence-to-vector function $f$, there exist two transformer parameterizations of the same architecture: one is $(N, \varepsilon, 1)$-compressible to a single KV pair, while the other incurs a constant lower-bound error $C > 0$ for any non-trivial compression budget $r(n) < n$.

In the intuitive motivating example of character histogram computation, a canonical 2-layer implementation zeros the second-layer query projection ($\bm{W}_Q = \mathbf{0}$) to perform uniform averaging. When the prefix is compressed to $r(n)$ slots, the denominator of the suffix attention weights shifts to $r(n) + k$, introducing an unavoidable distortion $\tilde{\bm{b}} = (\frac{1}{r(n)+k} - \frac{1}{n+k})\sum \bm{e}_{b_i}$ that depends on the arbitrary suffix. Conversely, a structured implementation preserves positional encodings in an auxiliary subspace, allowing the compression policy to store the unnormalized histogram and original prefix length $n$ in a single KV slot; the downstream FFN then dynamically rescales the attention output using the recovered sequence length. This proves that standard training does not naturally incentivize compressible representations, necessitating an explicit training-time intervention.

**2. Group-Shared Causal Linear Routers: Lightweight Dynamic Sparsification**

Directly integrating expensive optimization-based compressors into training is computationally intractable. KV-CAT addresses this by introducing a lightweight, parameterized train-time sparsification policy. The transformer is partitioned into consecutive layer groups (e.g., 4 groups), each supervised by a shared learned router. To avoid incurring additional KV cache overhead during routing, the router computes a causal linear-attention summary:
$$
S_t = \sum_{j \le t} k_j r_j^\top, \quad z_t = \sum_{j \le t} k_j, \quad a_t = W_O \frac{q_t^\top S_t}{q_t^\top z_t + \epsilon}
$$
The token retention probability $p_t \in [0, 1]$ is evaluated via the normalized cosine similarity between the projected hidden state and the summary-augmented representation: $u_t = \frac{W_P h_t}{\|W_P h_t\|_2}, w_t = \frac{h_t + \alpha a_t}{\|h_t + \alpha a_t\|_2}, p_t = \frac{1 - \langle u_t, w_t \rangle}{2}$. A binary mask is obtained by thresholding $m_t = \mathbf{1}\{p_t > \tau\}$ with $\tau = 0.5$, and gradients are backpropagated to router weights using a Straight-Through Estimator (STE). Setting $W_P = -I$ and $\alpha = 0$ at initialization guarantees $p_t = 1$ initially, ensuring a smooth transition from dense to sparsified training.

**3. Dual-Path Self-Distillation with Dense Anchoring: Zero-Teacher Retention of Full Accuracy**

Enforcing aggressive KV sparsity during pretraining risks destabilizing the model's baseline language modeling capabilities. Rather than relying on an external, frozen teacher model—which would double GPU memory usage and require an expensive third forward pass—KV-CAT constructs an internal self-distillation objective. Over identical input sequences, the joint objective optimizes:
$$
\mathcal{L}(\theta) = \lambda_{\mathrm{mask}} \mathcal{L}_{\mathrm{mask}} + \lambda_{\mathrm{budget}} \mathcal{L}_{\mathrm{budget}} + \lambda_{\mathrm{anchor}} \mathcal{L}_{\mathrm{anchor}}
$$
Here, $\mathcal{L}_{\mathrm{mask}} = \frac{1}{T-1} \sum_{t=2}^T D_{\mathrm{KL}}\left(\operatorname{sg}[p_\theta^{\mathrm{dense}}(\cdot \mid x_{<t})] \,\middle\|\, p_\theta^{\mathrm{mask}}(\cdot \mid x_{<t})\right)$ forces the masked forward pass to match its own unmasked dense predictions (with $\operatorname{sg}$ stopping gradients into the teacher path); $\mathcal{L}_{\mathrm{anchor}} = \frac{1}{T-1}\sum_{t=2}^T -\log p_\theta^{\mathrm{dense}}(x_t \mid x_{<t})$ anchors the dense path with standard NTP cross-entropy; and $\mathcal{L}_{\mathrm{budget}}$ applies a load-balancing penalty to ensure the average retention rate across tokens converges to $\rho = 0.5$. This multi-task synergy forces the model to encode salient features redundantly and compactly across the active KV slots.

### Loss & Training
Continued pretraining is conducted on FineWeb-Edu using streaming data for Qwen2.5-0.5B and Qwen2.5-1.5B models with context window length $T=1024$. The loss balancing weights are set to $\lambda_{\mathrm{mask}} = 1.0, \lambda_{\mathrm{anchor}} = 1.0$, and $\lambda_{\mathrm{budget}} = 0.1$. Optimization uses AdamW with a peak learning rate of $10^{-4}$ across a total volume of $5.24 \times 10^9$ tokens (5.24B tokens) on 8 $\times$ NVIDIA H100 GPUs.

## Key Experimental Results

### Main Results
During evaluation, KV-CAT models are tested with the routing mechanism completely disabled. Downstream post-hoc compression is evaluated using Attention Matching (with 8 NNLS iterations per layer) and gradient-based KV compaction (Cartridges formulation) across diverse keep ratios (5%, 10%, 20%, 40%) measuring suffix completion fidelity on FineWeb held-out sequences (768 prefix, 256 suffix).

| Backbone Model | Keep Ratio | Metric | Base Pretrained | KV-CAT (Ours) | Relative Gain / Error Reduction |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 5% | $\Delta$PPL (↓) / Top-1 Agreement (↑) | 0.780 / 88.5% | **0.461** / **91.1%** | 40.9% $\Delta$PPL reduction (+2.6% Top-1) |
| Qwen2.5-0.5B | 10% | $\Delta$PPL (↓) / Top-1 Agreement (↑) | 0.662 / 89.3% | **0.422** / **91.4%** | 36.3% $\Delta$PPL reduction (+2.1% Top-1) |
| Qwen2.5-0.5B | 20% | $\Delta$PPL (↓) / Top-1 Agreement (↑) | 0.777 / 88.7% | **0.438** / **90.8%** | 43.6% $\Delta$PPL reduction (+2.1% Top-1) |
| Qwen2.5-0.5B | 40% | $\Delta$PPL (↓) / Top-1 Agreement (↑) | 0.592 / 90.3% | **0.360** / **92.5%** | 39.2% $\Delta$PPL reduction (+2.2% Top-1) |
| Qwen2.5-1.5B | 5% | $\Delta$PPL (↓) / Top-1 Agreement (↑) | 0.573 / 89.2% | **0.292** / **90.9%** | 49.0% $\Delta$PPL reduction (+1.7% Top-1) |
| Qwen2.5-1.5B | 10% | $\Delta$PPL (↓) / Top-1 Agreement (↑) | 1.027 / 88.3% | **0.320** / **90.7%** | **68.8% $\Delta$PPL reduction (3.21× retention)** |
| Qwen2.5-1.5B | 20% | $\Delta$PPL (↓) / Top-1 Agreement (↑) | 1.093 / 87.7% | **0.536** / **90.2%** | 50.9% $\Delta$PPL reduction (+2.5% Top-1) |
| Qwen2.5-1.5B | 40% | $\Delta$PPL (↓) / Top-1 Agreement (↑) | 0.742 / 90.0% | **0.259** / **92.4%** | 65.1% $\Delta$PPL reduction (+2.4% Top-1) |

The downstream impact on end-to-end tasks is demonstrated across needle-in-a-haystack passkey retrieval and LongBench v2 long-context question answering:

| Evaluation Task | Backbone Model | KV Keep Ratio | Base Model Accuracy | KV-CAT Accuracy | Absolute Improvement |
|---|---|---|---|---|---|
| Needle-in-a-Haystack Retrieval | Qwen2.5-0.5B | 30% keep | 23.0% | **34.0%** | +11.0% |
| Needle-in-a-Haystack Retrieval | Qwen2.5-0.5B | 50% keep | 28.0% | **47.0%** | +19.0% (67.9% relative gain) |
| Needle-in-a-Haystack Retrieval | Qwen2.5-1.5B | 30% keep | 41.0% | **44.0%** | +3.0% |
| Needle-in-a-Haystack Retrieval | Qwen2.5-1.5B | 50% keep | 49.0% | **67.0%** | +18.0% (36.7% relative gain) |
| LongBench v2 (7 subtasks avg) | Qwen2.5-0.5B | 10% keep | 22.2% | **30.3%** | +8.1% (36.5% relative gain) |
| LongBench v2 (7 subtasks avg) | Qwen2.5-0.5B | 20% keep | 22.2% | **30.8%** | +8.6% (38.7% relative gain) |
| LongBench v2 (7 subtasks avg) | Qwen2.5-0.5B | 50% keep | 25.3% | **31.2%** | +5.9% (23.3% relative gain) |

### Ablation Study
The authors ablate various train-time sparsification policies (learned Router, uniform Random drop, and static Attention-weight truncation) to evaluate their effect on dense baseline retention and downstream Attention Matching compression quality:

| Train-Time Sparsification Policy | Dense Zero-Shot Avg (LightEval 6 tasks) | 10% Keep $\Delta$PPL (↓) | 10% Keep KL Divergence (↓) | 10% Keep Top-1 Agreement (↑) |
|---|---|---|---|---|
| Base (No CPT) | 51.5% | 0.662 | 0.0483 | 89.3% |
| KV-CAT (Learned Router) | **52.2%** (+0.7%) | **0.422** | **0.0321** | **91.4%** |
| KV-CAT (Random Drop) | 50.7% (-0.8%) | 0.427 | 0.0356 | 90.9% |
| KV-CAT (Attention Truncation) | 50.2% (-1.3%) | 0.495 | 0.0363 | 90.8% |

### Key Findings
- **Zero degradation on uncompressed tasks**: Supported by $\mathcal{L}_{\mathrm{anchor}}$, KV-CAT models retain their original zero-shot capabilities on standard benchmarks (HellaSwag, WinoGrande, PIQA, OpenBookQA, ARC), scoring 52.2 vs 51.5 for 0.5B and 60.1 vs 60.6 for 1.5B, refuting the intuition that compression awareness damages general modeling capacity.
- **Up to 5× faster optimization convergence**: In gradient-based KV compaction, KV-CAT checkpoints reach the target perplexity delta ($\Delta\text{PPL}$) in roughly 20 optimization steps compared to 100 steps for the base model, delivering up to a 5× speedup in cache preparation latency.
- **Cross-method and cross-domain robustness**: Gains hold consistently across both analytical projection (Attention Matching) and gradient-based compression, generalizing across FineWeb, PG-19, and WikiText-103 corpora.

## Highlights & Insights
- Reconceptualizes KV cache compressibility as an intrinsic representational property of the learned network rather than merely an algorithmic challenge of the compressor.
- Employs a fully self-contained dual-stream self-distillation objective that eliminates the substantial memory overhead of maintaining a separate frozen teacher model.
- Maintains runtime decoupling: KV-CAT yields an unmodified, standard dense transformer architecture, introducing zero inference runtime latency or serving framework changes.

## Limitations & Future Work
- **Continued pretraining compute requirements**: Executing continued pretraining over 5.24B tokens requires notable compute resources (up to 8 H100 GPUs), creating adoption barriers for resource-constrained practitioners and 70B+ scale models.
- **Pretraining sequence length constraints**: Training was bounded to sequences of 1024 tokens; verifying training dynamics and head-wise allocation patterns across native 32K–128K context windows remains open.
- **Retrieval degradation at extreme budgets**: At very low keep ratios (5%–10%), passkey retrieval accuracy hovers around 20%, showing that rare crucial factual tokens can still be lost under coarse-grained budget averaging.

## Related Work & Insights
- **vs Post-hoc KV Compression (Cartridges [Eyuboglu et al. 2025] / Attention Matching [Zweiger et al. 2026])**: These methods assume a fixed representation and optimize compression policies; KV-CAT operates upstream, training the representation itself to be compressible and directly enhancing their quality-budget trade-off.
- **vs Sub-quadratic Long-Context Architectures (Mamba [Gu & Dao 2023] / Linear Attention)**: While alternative architectures require retraining foundation models from scratch and often lag in empirical reasoning benchmarks, KV-CAT retains the full expressive power of standard transformers while drastically reducing serving memory.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering theoretical and empirical formulation of representation-level KV compressibility]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Encompasses theoretical proofs, router ablations, multiple model scales, two compression paradigms, and diverse long-context benchmarks]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, elegant mathematical framing, and thorough empirical validation]
- Value: ⭐⭐⭐⭐⭐ [Offers a practical and orthogonal paradigm to resolve the critical KV cache memory bottleneck in LLM serving]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MoEZip: Routing-Aware KV Cache Compression for Sparse Mixture-of-Experts LLMs](https://en.papernotes.org/NeurIPS2026/model_compression/moezip_routing_aware_kv_cache_compression_for_sparse_mixture_of_experts_llm/)
- [\[NeurIPS 2026\] OCTOPUS: Optimized KV Cache for Transformers via Octahedral Parametrization Under Optimal Squared Error Quantization](https://en.papernotes.org/NeurIPS2026/model_compression/octopus_optimized_kv_cache_for_transformers_via_octahedral_parametrization_/)
- [\[NeurIPS 2026\] The risk of KV cache compression](the_risk_of_kv_cache_compression.md)
- [\[NeurIPS 2026\] KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank Allocation](https://en.papernotes.org/NeurIPS2026/model_compression/kv_cobra_kv_cache_compression_via_co_optimized_bit_rank_allocation/)
- [\[NeurIPS 2026\] TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks](triaxialkv_toward_extreme_low-precision_kv-cache_quanti.md)

</div>

<!-- RELATED:END -->
