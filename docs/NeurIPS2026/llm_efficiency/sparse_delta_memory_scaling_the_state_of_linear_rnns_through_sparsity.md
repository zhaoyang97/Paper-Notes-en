---
title: >-
  [Paper Note] Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity
description: >-
  [NeurIPS 2026][LLM Efficiency][Linear RNN] Scales the hidden state of gated linear RNNs by orders of magnitude via product-key sparse delta updates under strict isoFLOP and parameter constraints.
tags:
  - NeurIPS 2026
  - "LLM Efficiency"
  - Linear RNN
  - Sparse Memory
  - Long Context
date: 2026-10-30
content_hash: 260707386sdm0001
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity/) for clean math rendering, diagrams, and cross-venue search.

# Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity

**Conference**: NeurIPS 2026  
**arXiv**: [2607.07386](https://arxiv.org/abs/2607.07386)  
**Paper**: [https://arxiv.org/abs/2607.07386](https://arxiv.org/abs/2607.07386)  
**Code**: [https://github.com/facebookresearch/sparse-delta-memory](https://github.com/facebookresearch/sparse-delta-memory)  
**Area**: LLM Efficiency  
**Keywords**: linear RNNs, sparse delta memory, product-key memory, long-context retrieval, linear attention  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity/)  

## TL;DR
Sparse Delta Memory (SDM) scales the hidden state of gated linear RNNs by thousands of times using product-key sparse addressing, matching Gated DeltaNet in parameters and FLOPs while significantly outperforming it in long-context retrieval and matching full attention.

## Background & Motivation
As frontier large language models increasingly power agentic workflows, long-horizon tasks such as software engineering, research automation, and video modeling demand architectures capable of preserving long-range dependencies across extended contexts. Standard Transformer architectures rely on softmax attention and store past interactions in a key-value (KV) cache. While this ensures robust retrieval over long sequences, both the memory footprint and per-token compute grow linearly with sequence length, making sustained reasoning over millions of tokens economically and computationally prohibitive. Linear RNNs and state space models (e.g., Mamba2, Gated DeltaNet) maintain constant memory and compute per token by compressing history into a fixed-size recurrent state, yet their constrained state capacity fundamentally cripples recall and in-context learning compared to softmax attention.

Simply expanding the hidden state of linear RNNs should theoretically resolve this recall deficiency. However, modern linear attention variants rely on dense outer-product updates where FLOPs scale directly with state size, rendering large-state configurations impractically expensive. This tight coupling between memory capacity and computational budget presents a fundamental barrier to scaling recurrent sequence models. This work attacks this dilemma by demonstrating that the state update does not need to touch every entry in the memory matrix, and that sparse read/write operations can decouple state capacity from per-token compute. **The core idea is to replace the dense state update of Gated DeltaNet with sparse reads and writes to a large explicit memory via product-key addressing, increasing recurrent memory capacity by three orders of magnitude under strict isoFLOP and iso-parameter constraints while leveraging a learned initial state to store pretraining knowledge.**

## Method

### Overall Architecture
Sparse Delta Memory (SDM) addresses the capacity-compute tradeoff of linear RNNs by decoupling recurrent state size from per-token FLOPs. The overall model employs a hybrid backbone interleaving sliding window attention (SWA with a localized window of 128 tokens) and global SDM layers in a 3:1 ratio. Within each SDM head, the model maintains an explicit memory table $\mathbf{M}_t \in \mathbb{R}^{N \times d_v}$ with $N$ slots and feature dimension $d_v$. At each timestep, token representations are projected into addressing keys and queries. A low-overhead product-key indexing mechanism selects a sparse subset of active slots. Only the selected slots undergo gated delta updates and weighted retrieval, while all remaining slots persist unmodified, enabling large-scale state evolution with constant per-token computation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Token Features xt"] --> B["Product-Key Sparse Addressing<br/>Project and compute outer sum to select W write and R read slots"]
    B --> C["Gated Delta Write<br/>Apply decay factor and input gate to update difference vectors"]
    C --> D["Sparse Weighted Read<br/>Aggregate features across R selected slots to produce yt"]
    D --> E["RMS-Norm & Output Gating"]
    E --> F["Multi-Head Projection Mixing ot"]
```

### Key Designs

**1. Product-Key Sparse Addressing: Sublinear Indexing over Massive Memory Tables**

To break the linear computational scaling with memory capacity $N$, SDM adopts a two-subvector outer-sum scheme inspired by Product-Key Memory (PKM). The input representation $\mathbf{x}_t$ is projected into write key and read query vectors, each partitioned into two subvectors of length $\sqrt{N}$: $\mathbf{k}'_{1,t}, \mathbf{k}'_{2,t} \in \mathbb{R}^{\sqrt{N}}$ (and analogously $\mathbf{q}'_{1,t}, \mathbf{q}'_{2,t}$). Computing the outer sum $\mathbf{k}'_{1,t} \oplus \mathbf{k}'_{2,t} \in \mathbb{R}^{\sqrt{N} \times \sqrt{N}}$ implicitly generates affinity scores for all $N$ candidate slots. Leveraging the property that $\text{top}_k(\mathbf{s}_1 \oplus \mathbf{s}_2) = \text{top}_k(\text{top}_k(\mathbf{s}_1) \oplus \text{top}_k(\mathbf{s}_2))$, the model retrieves the top-$W$ write indices $\mathcal{I}^w_t$ and top-$R$ read indices $\mathcal{I}^r_t$ in $O(\sqrt{N} \times d + W^2 + R^2)$ complexity without materializing the full $N$-element score grid. With $W = R = 64 \ll N$, this enables scaling memory capacity to millions of slots while keeping addressing latency negligible.

**2. Gated Delta Read/Write: Localized Updates with Constant FLOPs Bounds**

Once sparse indices are obtained, SDM restricts updates to the selected write slots $i \in \mathcal{I}^w_t$ rather than decaying and modifying the entire state matrix. Following the delta rule, the architecture first retrieves and subtracts existing memory contents to prevent interference and norm explosion, while modulating the update with a data-dependent per-head forget gate $\alpha_t \in (0, 1)$ and input gate $\beta_t \in [0, 1]$:

$$\mathbf{\tilde{M}}_{t}[i] \leftarrow \alpha_{t} \cdot \mathbf{M}_{t-1}[i]$$

$$\mathbf{M}_{t}[i] \leftarrow \mathbf{\tilde{M}}_{t}[i] + \beta_{t} \cdot k_{t}^{(i)} \cdot \left(\mathbf{v}_{t} - \mathbf{\tilde{M}}_{t}[i]\right)$$

Unselected slots remain untouched with $\mathbf{M}_t[i] = \mathbf{M}_{t-1}[i]$. Reading is executed by taking the query-weighted sum over the $R$ retrieved slots: $\mathbf{y}_t = \sum_{i \in \mathcal{I}^r_t} q_{t}^{(i)} \mathbf{M}_t[i]$. By setting $W$ and $R$ equal to the key/query dimensions of dense Gated DeltaNet (e.g., 64), the computational FLOPs per token match dense GDN exactly, while the memory state capacity expands by thousands of times.

**3. Learned Initial State: Unifying Parametric Memory with Dynamic In-Context State**

Conventional linear RNNs and Transformer KV caches are initialized to zero, storing information solely derived from the ongoing context. However, because SDM features hundreds of millions or billions of state parameters across its memory layers, initializing them to zero wastes significant representational capacity. SDM treats the initial memory state $\mathbf{M}_0$ as a learnable parameter optimized end-to-end via gradient descent. This adds zero inference FLOPs yet allows the memory table to function as a parametric knowledge repository analogous to FFN weights during early token processing, while preserving the flexibility to be dynamically overwritten as sequence context accumulates.

### Loss & Training
SDM is trained with standard autoregressive next-token prediction cross-entropy loss. To enable efficient long-sequence parallelization, the training pipeline leverages a chunk-wise WY representation with chunk size $C=128$. Within each chunk, intra-chunk causal dependencies are resolved using a custom CUDA kernel that computes sparse inner products via a two-pointer merge algorithm, enabling parallel triangular solves. Memory states are then propagated sequentially across chunks. To prevent activation storage explosions during backpropagation through massive memory states, SDM employs in-place forward updates and reverses them during the backward pass. This reduces checkpoint activation memory from $O((T/C) \times N \times d)$ to $O(N \times d + T \times W \times d)$, cutting peak layer state memory from 226 GB to 8 GB during 16k sequence training on an 8B model.

## Key Experimental Results

### Main Results
The primary evaluation benchmarks 1.4B and 8B models against hybrid architectures (3:1 SWA ratio) equipped with Full Attention, Mamba2, and Gated DeltaNet (GDN). Models are assessed on validation negative log-likelihood (NLL), common-sense/reasoning benchmarks (15-task average accuracy), and long-context multi-needle retrieval on the RULER benchmark (averaged across context windows from 4k to 131k tokens).

| Model Scale | Global Layer | Validation NLL ↓ | Reasoning Avg (%) ↑ | RULER Avg (%) ↑ | RULER Gain vs GDN |
|---|---|---|---|---|---|
| 1.4B | FullAttn | 2.660 | 37.98 | 32.5 | +12.5 |
| 1.4B | Mamba2 | 2.686 | 38.00 | 17.9 | -2.1 |
| 1.4B | GDN | 2.683 | 37.93 | 20.0 | baseline |
| 1.4B | **SDM (Ours)** | **2.654** | **38.51** | **31.2** | **+11.2** |
| 8B | FullAttn | 2.285 | 56.65 | 61.2 | +27.0 |
| 8B | GDN | 2.298 | 55.70 | 34.2 | baseline |
| 8B | **SDM (Ours)** | **2.253** | **56.84** | **50.2** | **+16.0** |

On short-context and reasoning tasks, SDM achieves the lowest validation NLL at both scales, even surpassing Full Attention. At the 8B scale, SDM boosts RULER long-context retrieval accuracy by +16.0% over the isoFLOP GDN baseline (50.2% vs. 34.2%), dramatically closing the gap to full attention despite operating with a fixed-size recurrent state.

### Ablation Study
Ablations dissect the orthogonal contributions of memory state capacity and the learned initial state $\mathbf{M}_0$ across 1.4B and 0.8B scale configurations.

| Ablation Category | Model | Initial State $\mathbf{M}_0$ | State Size / Layer | Code NLL ↓ | Common-Sense Acc (%) ↑ | RULER Recall (%) ↑ |
|---|---|---|---|---|---|---|
| Initial State (1.4B) | GDN | null (zero) | 0.2 MB | 0.849 | 37.9 | 20.0 |
| Initial State (1.4B) | GDN | learned | 0.5 MB | 0.850 | 38.0 | 20.6 |
| Initial State (1.4B) | SDM | null (zero) | 211 MB | 0.845 | 37.3 | 28.0 |
| Initial State (1.4B) | SDM | learned | 211 MB | 0.822 | 38.5 | 31.2 |
| Memory Capacity (0.8B) | GDN | null (zero) | 0.2 MB | 0.963 | 33.8 | 16.0 |
| Memory Capacity (0.8B) | SDM | learned | 27 MB | 0.947 | 33.7 | 20.2 |
| Memory Capacity (0.8B) | SDM | learned | 108 MB | 0.937 | 33.6 | 20.7 |
| Memory Capacity (0.8B) | SDM | learned | 432 MB | 0.914 | 34.6 | 21.5 |

### Key Findings
- **Memory capacity is the primary driver of long-context recall**: SDM with a null initial state attains a 28.0% RULER recall score, outperforming GDN (20.0%) by 8 percentage points, proving that expanding state capacity fundamentally alleviates information bottlenecking independently of initialization.
- **Small-state RNNs cannot exploit learned initialization**: Adding a learnable initial state to GDN yields negligible improvement (37.9% to 38.0%), whereas SDM effectively leverages its hundreds of megabytes of memory capacity to lower code perplexity from 0.845 to 0.822 and boost recall from 28.0% to 31.2%.
- **Consistent power-law scaling across state sizes**: Increasing per-layer memory from 27 MB to 432 MB results in monotonic improvements in code NLL (0.947 → 0.937 → 0.914) and RULER retrieval accuracy (20.2% → 21.5%).

## Highlights & Insights
- **Sparsity bridges linear attention and large state capacity**: Adapting product-key indexing to gated delta recurrent updates eliminates the traditional tradeoff where scaling memory state size inevitably causes a combinatorial explosion in per-token FLOPs.
- **Sustained perplexity gains up to 1M tokens**: In long-document code evaluation extending to one million tokens, SDM exhibits continuous perplexity reductions, avoiding the capacity saturation typical of dense fixed-state RNNs beyond 100k tokens.
- **Reversible in-place backward pass**: Overcoming the GPU memory barrier of training massive recurrent states by analytically inverting delta updates during backpropagation offers a practical blueprint for training high-capacity recurrent models.

## Limitations & Future Work
- **Memory bandwidth overhead**: While FLOPs remain constant, gigabyte-scale state tables cannot reside within on-chip SRAM and require frequent High-Bandwidth Memory (HBM) accesses, resulting in an end-to-end training throughput roughly 1.49× slower than highly tuned GDN kernels.
- **Complex multi-key retrieval gap**: On multi-needle tracking tasks with intense key collisions (e.g., RULER multikey_2), SDM still lags behind full attention models that retain an uncompressed history of all tokens.
- **Hardware-aware kernel optimization**: Developing specialized low-precision state representations (e.g., FP8/INT4 memory checkpoints) and asynchronous memory staging could further unlock the theoretical throughput advantages of sparse RNN architectures.

## Related Work & Insights
- **vs Gated DeltaNet (GDN)**: GDN relies on dense outer products over compact hidden states (<1 MB per layer); SDM introduces product-key sparse reads and writes, achieving thousands of times larger state capacity under identical FLOPs and parameter counts.
- **vs Fast-Weight PKM (Zhao & Jones, 2026)**: Zhao & Jones sparsify Test-Time-Training methods at sub-100M scales without isoFLOP matching; SDM establishes rigorous isoFLOP equivalence, power-law scaling laws, and verification up to 8B parameters on over 1 trillion tokens.
- **vs Softmax Full Attention**: Full attention achieves unconstrained retrieval at the expense of $O(T)$ inference memory and compute; SDM demonstrates that constant-space linear RNNs with sparse memory can match or exceed full attention on many long-sequence and reasoning benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of product-key sparse indexing into gated delta updates that overcomes the capacity limitation of linear RNNs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive scaling ladder, rigorous isoFLOP comparisons up to 8B scale across 1.1T tokens, 1M token extrapolation, and deep ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation and exceptionally clear motivation connecting associative memory, linear attention, and sparse addressing.
- Value: ⭐⭐⭐⭐⭐ Opens promising architectural avenues for long-context foundation models and constant-memory autonomous reasoning agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RoSA: Rotational Sparse Adaptation for Memory-Efficient Fine-Tuning](https://en.papernotes.org/NeurIPS2026/model_compression/rosa_rotational_sparse_adaptation_for_memory-efficient_fine-tuning/)
- [\[NeurIPS 2026\] Sharp Capacity Scaling of Spectral Optimizers in Learning Associative Memory](../learning_theory/sharp_capacity_scaling_of_spectral_optimizers_in_learning_associative_memory.md)
- [\[NeurIPS 2026\] MoME: Mixture-of-Memory Embeddings for Context-Aware Sparse Lookup](https://en.papernotes.org/NeurIPS2026/llm_efficiency/mome_mixture_of_memory_embeddings_for_context_aware_sparse_lookup/)
- [\[NeurIPS 2026\] Memory Determines Learning Direction: A Theory of Gradient-Based Optimization in State Space Models](https://en.papernotes.org/NeurIPS2026/others/memory_determines_learning_direction_a_theory_of_gradient-based_optimization_in_/)
- [\[NeurIPS 2026\] Rethinking State Tracking in Recurrent Models Through Error Control Dynamics](../learning_theory/rethinking_state_tracking_in_recurrent_models_through_error_control_dynamics.md)

</div>

<!-- RELATED:END -->
