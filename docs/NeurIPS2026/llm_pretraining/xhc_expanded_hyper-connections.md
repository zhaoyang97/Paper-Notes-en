---
title: >-
  [Paper Note] xHC: Expanded Hyper-Connections
description: >-
  [NeurIPS 2026][LLM Pretraining][Hyper-Connections] xHC enables scaling residual streams to N=16 in LLMs via temporal feature augmentation and sparse residual updates, boosting downstream performance on 18B/28B MoE models with minimal overhead.
tags:
  - NeurIPS 2026
  - "LLM Pretraining"
  - Hyper-Connections
  - Residual Stream Expansion
  - LLM Architecture
date: 2026-10-30
content_hash: 7d8c9a0b1e2f3456
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/xhc_expanded_hyper-connections/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/xhc_expanded_hyper-connections/) for clean math rendering, diagrams, and cross-venue search.

# xHC: Expanded Hyper-Connections

**Conference**: NeurIPS 2026  
**arXiv**: [2607.14530](https://arxiv.org/abs/2607.14530)  
**Paper**: [https://arxiv.org/abs/2607.14530](https://arxiv.org/abs/2607.14530)  
**Code**: [https://github.com/aHapBean/xHC](https://github.com/aHapBean/xHC)  
**Area**: LLM Pretraining  
**Keywords**: Hyper-Connections, Residual Stream Expansion, Sparse Residual Update, Temporal Feature Augmentation, LLM Architecture  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/xhc_expanded_hyper-connections/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/xhc_expanded_hyper-connections/)  

## TL;DR
Addressing the diminishing returns and cubic compute explosion when scaling Hyper-Connections beyond 4 streams, xHC introduces causal convolution temporal feature augmentation for enriched write-back signals alongside a fixed-plus-routed sparse residual update with dense read, enabling effective scaling to $N=16$ residual streams and achieving substantial downstream gains on 18B/28B MoE models at modest FLOPs.

## Background & Motivation
Since the inception of the standard Transformer, cross-layer information flow has relied almost exclusively on a single identity residual pathway to carry token representations across depth. Hyper-Connections (HC) challenged this conventional design by expanding the single residual pathway into multiple parallel residual streams governed by learnable dynamic mixing matrices, introducing an orthogonal axis of persistent memory scaling beyond model width and depth. Manifold-Constrained Hyper-Connections (mHC) further stabilized multi-stream residual propagation across deep networks using Sinkhorn-Knopp doubly stochastic normalization, demonstrating impressive pre-training gains at 4 residual streams ($N=4$) and highlighting residual-stream expansion as a promising scaling axis.

However, existing architectures in the HC family generally halt expansion at $N=4$. Naively scaling the number of streams beyond this threshold rapidly encounters severe diminishing returns paired with steep computational overhead: on a 2.5B MoE backbone, expanding mHC from $N=4$ to $N=16$ escalates training FLOPs by 32% while yielding a negligible reduction in language modeling loss of only 0.006. A deeper diagnosis reveals two compounding root bottlenecks: first, an information supply bottleneck, where each layer injects only a single scalar-scaled write-back component into the multi-stream state, failing to provide the diverse components required to form non-redundant histories across an increasing number of streams; second, a computational complexity bottleneck, where generating the dynamic residual-mixing matrix requires predicting $N^2$ coefficients from the $NC$-dimensional flattened state, causing the projection cost to scale cubically as $\mathcal{O}(N^3 C)$.

This paper approaches the problem by decoupling global representation visibility from cubic mixing costs and augmenting write-back diversity without inflating backbone computation. **The core idea is to expand the write-back basis along the causal sequence dimension via multi-scale depthwise convolutions with Gram-Schmidt orthogonalization, while employing an asymmetric "dense-read, sparse-update" architecture that restricts active residual mixing to a small subset of streams, thereby unlocking high-order residual expansion within practical compute budgets.**

## Method

### Overall Architecture
xHC (Expanded Hyper-Connections) resolves the scalability bottlenecks of hyper-connections by expanding the total stream capacity to $N=16$ while restricting residual mixing and write-back to an active subset of $k=4$ streams per sublayer. In each Transformer sublayer, a stream router observes the normalized state of all $N$ streams to select $m=2$ fixed persistent streams and $k-m=2$ dynamically routed streams; concurrently, a pre-mapping projection performs a dense read over all $N$ streams to assemble the sublayer input vector. Following the sublayer computation (Attention or MLP), the MLP path applies multi-scale causal depthwise convolutions and Gram-Schmidt orthogonalization to generate diverse temporal write-back features. Finally, lightweight residual-mixing and post-mapping generators operate strictly on the $k$ active streams, updating and scattering them back to the multi-stream state while leaving the remaining $N-k$ streams untouched.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Stream Residual State X ∈ ℝ^{N×C}"] --> B["Dense Read Mechanism<br/>Aggregates all streams into sublayer input"]
    A --> C["Stream Routing & Sparse Update<br/>Fixed 2 + Sigmoid Top-2 selection"]
    B --> D["Transformer Sublayer Operation<br/>Attention / MoE FFN"]
    D --> E["Temporal Feature Augmentation & MGS<br/>Post-MLP Multi-Scale Causal Conv + Orthogonalization"]
    C --> F["Active Stream Extraction & Mixing<br/>O(k³C) Sinkhorn Doubly Stochastic Mixing"]
    E --> G["Sparse Write-Back & Scatter Update<br/>Updates and scatters k active streams"]
    F --> G
    G --> H["Next Layer Multi-Stream State X_new"]
```

### Key Designs

**1. Temporal Feature Augmentation with Gram-Schmidt Orthogonalization: Expanding Write-Back Diversity**
To overcome the information bottleneck where each layer provides only a single rank-1 output vector for all streams to absorb, xHC borrows low-cost contextual features from neighboring tokens along the causal autoregressive sequence. Following the MLP (MoE FFN) sublayer, xHC introduces $r=3$ causal depthwise 1D convolution branches with kernel sizes $\{4, 8, 12\}$ to capture local context across multiple scales. Concatenating these convolutional branches with the original layer output constructs a candidate pool of $K_r = r + 1 = 4$ components in $\mathbb{R}^{S \times K_r \times C}$. Because depthwise convolutions operate independently across channels, their outputs frequently retain high collinearity with the primary layer output, and unconstrained combination can amplify the primary directional variance and destabilize training. To ensure numerical stability, xHC applies modified Gram-Schmidt (MGS) orthogonalization across the $K_r$ components:
$$v_1 = \mathrm{out}, \quad v_{j+1} = g_j - \sum_{i=1}^j \frac{\langle g_j, v_i \rangle}{\langle v_i, v_i \rangle} v_i \quad (j = 1, \dots, r)$$
The resulting orthogonalized components form an expanded write-back basis, allowing active streams to draw distinct, non-redundant mixtures via the active post-mapping matrix $\mathcal{H}^{\mathrm{post}} \in \mathbb{R}^{k \times K_r}$. This augmentation is applied exclusively to the MLP sublayer, preserving stability by avoiding interactions with attention-based spatial token mixing.

**2. Dense Read Mechanism: Preserving Cross-Layer Information Continuity**
Sparsifying both the reading and writing pathways across residual streams introduces a severe risk of information disconnection: if a stream updated at a deep layer is not subsequently selected for reading by subsequent layers, its accumulated semantic representation becomes trapped in an informational silo. To eliminate this vulnerability, xHC establishes an asymmetric "dense-read, sparse-write" protocol. On the sublayer input path, the model retains full dense aggregation across all $N$ streams:
$$\mathrm{input}_l = \sum_{i=1}^N h_{l,i}^{\mathrm{pre}} \cdot x_{l,i}, \quad \text{where } \mathcal{H}_l^{\mathrm{pre}} = \sigma\left(\alpha^{\mathrm{pre}} \cdot \mathrm{RMSNorm}(\mathrm{flatten}(X_l)) W^{\mathrm{pre}}\right) \in \mathbb{R}^{1 \times N}$$
Because every sublayer observes the complete $N$-stream state through the learned pre-mapping $\mathcal{H}_l^{\mathrm{pre}}$, any representation deposited into any stream remains immediately accessible to downstream layers, guaranteeing uninterrupted cross-layer information flow and healthy gradient propagation throughout the network depth.

**3. Stream Routing & Sparse Residual Updates: Eliminating Cubic Computational Scaling**
When expanding the stream count to $N=16$, generating an unconstrained $16 \times 16$ mixing matrix incurs an prohibitive $\mathcal{O}(N^3 C)$ projection cost. xHC overcomes this bottleneck by restricting residual mixing and write-back to an active subset of $k=4$ streams. A stream router projects the normalized full residual state to generate importance scores $s = \sigma(\mathrm{LN}(\mathrm{flatten}(X_l)) W_r) \in \mathbb{R}^N$. To avoid routing collapse and maintain reliable persistent memory, xHC adopts a "fixed-plus-routed" strategy: $m=2$ fixed streams remain permanently active (routing weight $p_j = 1$), while the remaining $k-m=2$ streams are selected dynamically via Top-K routing with sigmoid scores. The residual and post-mapping generators operate solely on the extracted active state $X_{\mathrm{active}} \in \mathbb{R}^{k \times C}$:
$$\mathcal{H}_l^{\mathrm{res}} = \mathrm{SK}\left(\exp\left(\alpha^{\mathrm{res}} \cdot \mathrm{mat}_{k \times k}(\tilde{x}_{\mathrm{active}} W^{\mathrm{res}}) + b^{\mathrm{res}}\right)\right) \in \mathbb{R}^{k \times k}$$
$$\Delta X_{\mathrm{active}, j} = p_j \sum_{r=1}^{K_r} \mathcal{H}_{l,j,r}^{\mathrm{post}} \, \mathrm{out}_{\mathrm{aug}, r}, \quad X_{\mathrm{active}}^{\mathrm{new}} = \mathcal{H}_l^{\mathrm{res}} X_{\mathrm{active}} + \Delta X_{\mathrm{active}}$$
This design reduces the dominant projection cost from $\mathcal{O}(N^3 C)$ to $\mathcal{O}(k^3 C)$. At $N=16, k=4$, xHC cuts per-layer residual parameter overhead by $7.3\times$ compared to dense mHC at the same expansion rate, making large-scale residual expansion computationally affordable.

### Loss & Training
xHC optimizes the standard causal autoregressive language modeling objective. Prior to the final language model head, all $N$ residual streams are summed along the channel dimension per token, normalized via RMSNorm, and projected to the vocabulary space. Pre-training uses AdamW with a Warmup-Stable-Decay (WSD) schedule on 18B and 28B MoE backbones. To prevent rare extreme activations from causing Sinkhorn normalization to yield row sums exceeding unity, xHC introduces row-sum clamping: $\mathcal{H}_{l,i,:}^{\mathrm{res}} \leftarrow \mathcal{H}_{l,i,:}^{\mathrm{res}} / \max(\sum_j \mathcal{H}_{l,ij}^{\mathrm{res}}, 1)$. When trained with the Muon optimizer, Gram-Schmidt orthogonalization can be safely removed because Muon's Newton-Schulz matrix updates naturally regulate spectral bounds. Furthermore, the lightweight xHC-Flash variant shares routing and pre-mappings across sublayers, updating subsequent inputs via exact scalar corrections to reduce memory traffic from $73.5C$ to $40C$ per sublayer, matching mHC at $N=4$ ($34C$).

## Key Experimental Results

### Main Results
On 18B (1.7B activated) and 28B (2.7B activated) DeepSeekMoE-style models trained under matched compute budgets (where xHC adds only 4.1% and 3.0% training FLOPs over the vanilla baseline at 18B and 28B, respectively), xHC consistently outperforms both the single-stream baseline and mHC.

| Model Scale | Benchmark | Vanilla Baseline | mHC ($N=4$) | xHC ($N=16, k=4$) | Gain vs. mHC |
|---|---|---|---|---|---|
| **18B MoE** | MMLU (5-shot) | 48.9 | 54.7 | **57.2** | +2.5 |
| 18B MoE | MMLU-Pro (5-shot) | 21.1 | 27.4 | **29.7** | +2.3 |
| 18B MoE | BBH (3-shot) | 32.4 | 33.7 | **39.5** | +5.8 |
| 18B MoE | CommonsenseQA (7-shot) | 54.6 | 56.6 | **60.9** | +4.3 |
| 18B MoE | ARC-Challenge (25-shot) | 55.7 | 66.3 | **72.2** | +5.9 |
| 18B MoE | GSM8K (4-shot) | 37.7 | 44.5 | **48.4** | +3.9 |
| 18B MoE | HumanEval (0-shot) | 25.6 | 23.2 | **29.3** | +6.1 |
| 18B MoE | C3 (3-shot) | 67.1 | 72.7 | **78.3** | +5.6 |
| 18B MoE | **Average** | 40.6 | 44.8 | **48.8** | **+4.0** |
| **28B MoE** | MMLU (5-shot) | 54.6 | 56.8 | **60.5** | +3.7 |
| 28B MoE | MMLU-Pro (5-shot) | 30.1 | 34.9 | **36.0** | +1.1 |
| 28B MoE | CommonsenseQA (7-shot) | 60.5 | 63.9 | **69.6** | +5.7 |
| 28B MoE | ARC-Challenge (25-shot) | 70.8 | 74.9 | **77.7** | +2.8 |
| 28B MoE | GSM8K (4-shot) | 50.3 | 56.3 | **59.2** | +2.9 |
| 28B MoE | HumanEval (0-shot) | 27.4 | 26.8 | **31.1** | +4.3 |
| 28B MoE | C3 (3-shot) | 75.2 | 78.7 | **82.5** | +3.8 |
| 28B MoE | **Average** | 47.8 | 50.5 | **53.6** | **+3.1** |

### Ablation Study
On a 10B MoE model evaluated on the Pile test set under matched data and optimization budgets, the contributions of each xHC design choice are isolated.

| Config | Variant | Stream Config ($N, k, m$) | Extra FLOPs | Val. Loss ↓ | Note |
|---|---|---|---|---|---|
| (1) | Vanilla Baseline | Single ($N=1$) | +0.0% | 2.029 | Standard single residual stream |
| (2) | mHC ($N=4$) | $N=4$ Dense | +0.6% | 2.004 | Prior SOTA hyper-connections baseline |
| (3) | mHC ($N=16$) | $N=16$ Dense | +18.8% | 1.998 | Dense scaling saturates heavily |
| (4) | mHC + Temp Aug | $N=16$ Dense | +20.1% | 1.984 | Enriched write-back resolves info bottleneck |
| (5) | **xHC Full Model** | $N=16, k=4, m=2$ | **+3.3%** | **1.983** | Optimal performance at minimal compute cost |
| (6) | w/o Dense Read & Fixed | $N=16, k=4, m=0$ | +3.3% | 1.997 | Severe cross-layer information disconnection |
| (7) | w/o Dense Read | $N=16, k=4, m=2$ | +3.3% | 1.985 | Incomplete global state visibility hurts loss |
| (8) | w/o Fixed Streams | $N=16, k=4, m=0$ | +3.3% | 1.986 | Lack of persistent anchor streams hurts stability |
| (9) | Reduced active streams $k=2$ | $N=16, k=2, m=1$ | +2.4% | 1.991 | Under-provisioned active capacity |
| (10) | Expanded active streams $k=8$| $N=16, k=8, m=2$ | +6.2% | 1.982 | Marginal gain with doubled update cost |
| (11) | Softmax Router | $N=16, k=4, m=2$ | +3.3% | 1.988 | Winner-take-all routing underutilizes streams |

### Key Findings
- **Information bottleneck resolution drives the breakthrough**: Expanding mHC naively from $N=4$ to $N=16$ reduces validation loss by only 0.006 (2.004 to 1.998); adding temporal feature augmentation instantly drops loss to 1.984, proving that write-back basis diversity is the primary limiting factor for residual expansion.
- **Dense read is vital for sparse stream connectivity**: Removing dense read degrades validation loss from 1.983 to 1.985 (and to 1.997 when combined with removing fixed streams), confirming that all layers must maintain global read visibility to prevent information trapping across sparsely updated streams.
- **Systematic compute scaling advantage**: Scaling-law power fits reveal that to achieve the same pre-training loss as xHC, the vanilla baseline requires $1.50\times$ the compute, while mHC requires $1.19\times$ the compute, verifying that the efficiency benefits generalize systematically across model sizes.

## Highlights & Insights
- **Low-Cost Temporal Basis Expansion**: By leveraging multi-scale depthwise causal convolutions, xHC extracts rich contextual features from adjacent tokens with only 24C parameters per MLP layer, elegantly solving the information scarcity problem of multi-stream write-back.
- **Asymmetric "Dense-Read, Sparse-Write" Paradigm**: Instead of enforcing symmetric sparsity, xHC preserves full $N$-stream visibility on the input read path while restricting residual mixing and write-back to $k$ streams, successfully slashing projection costs to $\mathcal{O}(k^3 C)$ without information loss.
- **Sublayer Amortization in xHC-Flash**: By identifying that residual state variations across adjacent sublayers are locally smooth, xHC-Flash reuses routing and dense readouts via exact scalar updates, driving per-sublayer I/O down to $40C$—comparable to mHC ($N=4$, $34C$)—and overcoming the memory bandwidth hurdle for large-scale training.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Without custom fused kernels, managing 16 residual streams introduces substantial memory traffic and kernel launch overhead; additionally, temporal feature augmentation is currently restricted to MLP sublayers, leaving attention-side contextual enrichment open.
- **Independent Observations**: During ultra-long context inference (e.g., 32K+ tokens), managing rolling KV states for multi-scale causal convolutions introduces additional cache management complexity; furthermore, the chosen configuration ($N=16, k=4$) is empirical and lacks theoretical scaling laws as parameter counts scale past 100B.
- **Improvement Directions**: Investigating structural pruning to collapse fixed and routed streams into dense representations at inference time, and adapting hyper-connection expansion to vision-language and diffusion backbones.

## Related Work & Insights
- **vs. HC (Zhu et al., 2024)**: Original HC used unconstrained residual mixing, leading to gradient explosion/decay across depth; xHC maintains manifold constraints while breaking through the $N=4$ scaling barrier.
- **vs. mHC (Xie et al., 2025)**: mHC introduced Sinkhorn normalization for stability but suffered from $\mathcal{O}(N^3 C)$ computational explosion and write-back redundancy; xHC's temporal augmentation and sparse updates make $N=16$ practical and superior.
- **vs. MoE and Sparse Attention (Dai et al., 2024; Yuan et al., 2025)**: While MoE sparsifies parameter computation and sparse attention sparsifies token sequences, xHC pioneers systematic sparsity over the residual stream memory state.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first comprehensive solution to the scaling bottleneck of hyper-connections via temporal augmentation and asymmetric sparsity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously validated on 18B and 28B production-grade MoE backbones, scaling law fits, detailed ablations, and Muon optimizer evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear diagnosis of architectural bottlenecks, mathematically elegant formulations, and thorough systems engineering discussions.
- Value: ⭐⭐⭐⭐⭐ Establishes residual stream expansion as a practical, orthogonal scaling axis for foundation LLMs beyond width, depth, and dataset size.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Why Geometric Continuity Emerges in Deep Neural Networks: Residual Connections and Rotational Symmetry Breaking](https://en.papernotes.org/NeurIPS2026/interpretability/why_geometric_continuity_emerges_in_deep_neural_networks_residual_connections_an/)
- [\[NeurIPS 2026\] Random Matrix Theory of Early-Stopped Gradient Flow: A Transient BBP Scenario](../learning_theory/random_matrix_theory_of_early-stopped_gradient_flow_a_transient_bbp_scenario.md)
- [\[NeurIPS 2026\] NARRA-Gym for Evaluating Interactive Narrative Agents](https://en.papernotes.org/NeurIPS2026/llm_evaluation/narra_gym_for_evaluating_interactive_narrative_agents/)
- [\[NeurIPS 2026\] Platonic Task Arithmetic](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/platonic_task_arithmetic/)
- [\[NeurIPS 2026\] Multi-Part Object Representations via Graph Structures and Co-Part Discovery](https://en.papernotes.org/NeurIPS2026/segmentation/multi-part_object_representations_via_graph_structures_and_co-part_discovery/)

</div>

<!-- RELATED:END -->
