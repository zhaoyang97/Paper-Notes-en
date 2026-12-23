---
title: >-
  [Paper Note] Depth-Recurrent Attention Mixtures: Giving Latent Reasoning the Attention it Deserves
description: >-
  [NeurIPS 2026][Reasoning][depth recurrence] To tackle both the layer-size and hidden-size bottlenecks in depth-recurrent architectures, this paper proposes Dreamer, a modular single-layer framework that orthogonalizes sequence, depth, and expert attention, delivering 2–8× data efficiency gains under strictly matched FLOPs, parameters, and memory.
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "depth recurrence"
  - "latent reasoning"
  - "depth attention"
  - "mixture of experts"
  - "architecture scaling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/depth_recurrent_attention_mixtures_giving_latent_reasoning_the_attention_it_dese/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/depth_recurrent_attention_mixtures_giving_latent_reasoning_the_attention_it_dese/) for clean math rendering, diagrams, and cross-venue search.

# Depth-Recurrent Attention Mixtures: Giving Latent Reasoning the Attention it Deserves

**Conference**: NeurIPS 2026  
**arXiv**: [2601.21582](https://arxiv.org/abs/2601.21582)  
**Area**: Reasoning  
**Keywords**: depth recurrence; latent reasoning; depth attention; mixture of experts; architecture scaling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/depth_recurrent_attention_mixtures_giving_latent_reasoning_the_attention_it_dese/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/depth_recurrent_attention_mixtures_giving_latent_reasoning_the_attention_it_dese/)  

## TL;DR
To tackle both the layer-size and hidden-size bottlenecks in depth-recurrent architectures, this paper proposes Dreamer, a modular single-layer framework that orthogonalizes sequence, depth, and expert attention, delivering 2–8× data efficiency gains under strictly matched FLOPs, parameters, and memory.

## Background & Motivation
Reasoning language models have recently unlocked impressive capabilities by scaling test-time compute through chain-of-thought (CoT). However, traditional CoT enforces step-by-step verbalization in discrete natural language tokens, which inherently limits expressivity and incurs substantial computational overhead during autoregressive generation and training. Latent reasoning via depth-recurrence (DR)—reusing weights across repeated depth iterations—provides an attractive alternative, enabling multi-step continuous reasoning without adding discrete output tokens while promoting parameter efficiency and compositional generalization.

Despite these theoretical advantages, scaling depth-recurrent models faces two critical bottlenecks that prior work largely overlooked. The first is the layer-size bottleneck: in a dense DR core, scaling model capacity causes FLOPs per token to explode because the entire network is executed at every recurrent step. The second is the hidden-size bottleneck: as complex reasoning transitions from sequence length to recurrent depth, information accumulates within a fixed hidden dimension ($h$), turning the static state representation into an expressive bottleneck. Prior DR investigations either used dense multi-layer stacks with unshared enc/dec components or failed to provide rigorous resource-matched baselines.

This paper addresses these limitations by generalizing attention across all major processing dimensions. Just as sequence attention solved the information bottleneck of sequential RNNs, vertical attention along depths can resolve the hidden-size bottleneck in recurrence, while sparse expert attention cleanly decouples parameter capacity from execution FLOPs. **The core idea is to unify sequence attention, vertical depth attention, and sparse expert attention into a modular single-layer depth-recurrent attention mixture (Dreamer), systematically resolving both layer-size and hidden-size bottlenecks for efficient latent reasoning.**

## Method

### Overall Architecture
Dreamer unifies all primary data flow pathways into attention formulations. The model consists of a single depth-recurrent layer executed iteratively up to depth $L$. At each depth step, three orthogonal attention mechanisms operate concurrently or in sequence: sequence attention (SA) governs causal token interactions across the time axis; depth attention (DA) attends across the historical representations of the current token across earlier depths; and sparse expert attention (EA) dynamically routes representations to specialized FFN sub-networks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Input token embeddings $x_0$"] --> NORM["Residual stream RMSNorm"]
    NORM --> DASA["Dual-branch cooperative attention<br/>Depth Attention DA + Sequence Attention SA"]
    DASA --> RES1["Intermediate residual addition"]
    RES1 --> EA["Sparse Expert Attention EA<br/>Top-1/Top-$k$ routing & dynamic balancing"]
    EA --> OUTCHECK{"Recurrent depth $L$ reached?"}
    OUTCHECK -->|No: next iteration $l+1$| NORM
    OUTCHECK -->|Yes: converged output| OUT["Output hidden state & logits"]
```

During autoregressive generation, sequence attention retains its conventional across-token KV cache. In contrast, depth attention operates strictly across the depth iterations of the current token. Consequently, its per-token depth KV cache can be safely discarded or overwritten as soon as token generation advances, ensuring that DA incurs a strictly constant, negligible memory footprint independent of context length.

### Key Designs

**1. Depth Attention: Vertical retrieval with reversed RoPE to overcome the hidden-size bottleneck**
To eliminate the information bottleneck caused by constant hidden sizes during deep latent recurrence, the architecture introduces depth attention (DA). At depth $l$, with input tensor $x_l \in \mathbb{R}^{b \times s \times h}$, the dimensions are reshaped to $\mathbb{R}^{(b \cdot s) \times 1 \times h}$, directly mapping the depth dimension to the sequence slot of standard optimized dot-product attention kernels. Depth positions are encoded using Rotary Position Embedding (RoPE). Crucially, half of the RoPE embedding dimensions are applied in reverse order starting from the maximum depth, enabling the model to incorporate forward-looking relative awareness of remaining depth steps. In the default configuration, DA runs in partial parallel with SA to optimize hardware arithmetic intensity:

$$y_{\operatorname{DA+SA},l} = x_l + \operatorname{DA}(x_{:l}) + \operatorname{SA}(x_l)$$

**2. Sparse Expert Attention: Low-rank MoE with depth-conditioned dynamic routing**
To break the layer-size bottleneck where scaling dense parameters inflates recurrent computation, FFN blocks are formulated as expert attention (EA). Each expert represents an independent value transformation, while expert keys are stored as learnable global matrices. Rather than relying on monolithic linear projections, EA retains attention-like low-rank query-key projections and integrates depth-based RoPE, making expert selection explicitly depth-aware. To avoid routing collapse without heuristic auxiliary loss penalties, EA employs sigmoid gating with median-based bias updates:

$$\sigma(x) = \operatorname{norm}\left(\operatorname{TopK}\left(\operatorname{sigmoid}(x), x + b, k\right)\right)$$

The bias vector $b$ dynamically updates via $b \leftarrow b + \lambda \operatorname{sign}(\operatorname{median}(N) - N)$, where $N$ tracks historical expert assignments. Anchoring updates to the median frequency guarantees a zero-mean statistical bias, delivering stable load balancing across more than a thousand granular experts.

**3. Attention MoE with absorbable shared experts for depth-adaptive projections**
Forcing attention projections ($W_{qkv}$ and $W_o$) to share static weights across all recurrent depths degrades expressive capacity. Dreamer resolves this by converting the fused query/key/value projections and output aggregations into lightweight linear MoEs, with routing scores tied between them. To mitigate gradient starvation in sparse Top-1 routing, a shared baseline expert $W_{\text{shared}}$ is added, scaled by the maximum gate score with stopped gradients ($\widehat{\sigma}$):

$$\sigma x W + \max(\widehat{\sigma}) x W_{\text{shared}} = \sigma x (W + W_{\text{shared}})$$

Because both the routable and shared experts are linear transformations, $W_{\text{shared}}$ can be merged into $W$ offline prior to inference via standard reparameterization, yielding zero runtime compute or latency overhead.

### Loss & Training
The model is trained using standard next-token causal language modeling cross-entropy loss. To force the network to develop continuous latent reasoning rather than relying on verbose natural language derivations, training datasets are systematically filtered to remove lengthy discrete CoT traces while retaining concise explanatory steps. Optimization employs AdamW with a batch size of $2^{20}$ tokens, a peak learning rate of $4 \times 10^{-4}$ with 500-step linear warmup, and weight decay of $10^{-3}$. To prevent residual magnitude drift across recurrent iterations, RMSNorm is applied directly to the residual stream ($x_{l+1} = \operatorname{Norm}(y_l)$). Model configurations are calibrated via bivariate coordinate descent over MLP intermediate widths and expert counts to achieve exact FLOP, parameter, and memory parity across baselines.

## Key Experimental Results

### Main Results
Models were evaluated on 100B tokens across math and reasoning benchmarks, comparing classically layered MoE baselines (LA), pure depth-recurrent models (DR), and depth recurrence with depth attention (DR+DA) across depths 16 and 32.

| Model Config | Depth | Params (B) | FLOPs (B/tok) | GSM8K Acc (0-shot) | MATH Acc (0-shot) | MMLU-Math Acc | Average Acc | Data Efficiency (DE) |
|---|---|---|---|---|---|---|---|---|
| LA (baseline) | 16 | 1.1708 | 0.9389 | 43.8% | 40.9% | 26.6% | 32.3% | 1.0× |
| DR (ours) | 16 | 1.1704 | 0.9389 | 47.6% | 47.8% | 44.5% | 45.7% | 4.0× |
| DR+DA (ours) | 16 | 1.1708 | 0.9413 | 51.7% | 50.7% | 38.5% | 43.4% | 2.9× |
| LA (baseline) | 32 | 2.0790 | 1.6150 | 49.7% | 48.2% | 37.2% | 39.5% | 1.0× |
| DR (ours) | 32 | 2.0794 | 1.6199 | 51.5% | 51.3% | 45.3% | 47.6% | 2.6× |
| DR+DA (ours) | 32 | 2.0788 | 1.6130 | 56.3% | 54.5% | 50.0% | 51.4% | 3.5× |

### Ablation Study
Ablation of parallelization topologies, normalization, and projection MoE configurations on depth-32 models:

| Architecture Config | Depth | Step Speedup | Validation PPL | GSM8K (0-shot) | Architectural Notes |
|---|---|---|---|---|---|
| Sequential (DA $\to$ SA $\to$ EA) | 32 | +0.0% (baseline) | 5.88 | 56.5% | Highest accuracy; lowest throughput |
| Partially Parallel (DA+SA, then EA) | 32 | +15.2% | 5.90 | 56.3% | Default setting; optimal throughput-accuracy balance |
| Fully Parallel (DA + SA + EA) | 32 | +30.8% | 6.24 | 51.2% | Maximum speedup; ~10–20% error rate degradation |
| DR+DA w/o Residual RMSNorm | 32 | - | Diverged (NaN) | - | Residual variance explosion across repeated iterations |
| DR w/o Linear Attention MoE | 32 | +2.1% | 6.45 | 45.1% | Shared static projections restrict depth adaptation |

### Key Findings
- **Unlocking Deep Recurrent Scaling**: At depth 16, DR and DR+DA show comparable average accuracies due to FLOP-matching trade-offs in MLP capacity. However, at depth 32, DR+DA dramatically pulls ahead of pure DR (51.4% vs 47.6% average accuracy), confirming that depth attention becomes indispensable as latent thinking depth grows.
- **Outperforming $2\times$ Larger Baselines**: The 16-depth DR+DA model matches or surpasses the 32-depth layered baseline (LA-32) across key reasoning tasks (GSM8K: 51.7% vs 49.7%; MATH: 50.7% vs 48.2%), effectively halving parameter count, FLOPs, and activation memory.
- **Superior Expert Utilization Diversity**: Lorenz curve analysis reveals that DR models utilize 2–11× more unique experts per depth step than layered baselines, while maintaining a low global Gini coefficient of 0.075, demonstrating exceptional routing diversity without expert starvation.

## Highlights & Insights
- **Unified Attention Triad**: Reinterprets sequential processing, depth iterations, and parameter selection as orthogonal query-key-value attention operations, establishing a coherent architectural foundation for modular neural networks.
- **Zero-Cost Reparameterized Shared Experts**: Enhances training dynamics for Top-1 linear projection MoEs via a gradient-detached shared baseline, which is folded into the routable weights before inference for zero additional latency.
- **Transient Depth KV Caching**: Because depth attention operates exclusively within the recurrent passes of a single token, its cache is fully overwritten per generation step, decoupling memory growth from sequence length.

## Limitations & Future Work
- **Exploration Depth Ceiling**: Empirical validations were evaluated up to depth 32; comprehensive scaling laws governing dynamic test-time recurrence and adaptive halting remain open questions.
- **Task Domain Specialization**: The core benchmarks focus primarily on mathematical and symbolic reasoning; further exploration is required for free-form multi-turn dialogue, agentic tool usage, and multimodal generation.
- **Memory Bandwidth Optimizations**: While computational FLOPs are tightly matched, vertical depth attention requires additional tensor memory movement that could benefit from dedicated fused Triton kernels.

## Related Work & Insights
- **vs Universal Transformer / MoEUT**: Early universal transformers relied on dense layers that hindered scaling, while MoEUT used multi-layer blocks without exact FLOP-matching; Dreamer achieves true single-layer recurrence with rigorous resource parity.
- **vs Latent CoT / Continuous Thought**: Methods that emit continuous latent tokens along the sequence dimension inflate context memory; Dreamer shifts latent reasoning into depth iterations with constant memory overhead.
- **vs DenseFormer / MUDDFormer**: Depth skip-connection approaches typically employ scalar or MLP-weighted layer averaging; Dreamer provides full scaled dot-product depth attention with depth-aware RoPE for selective feature routing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering unification of sequence, depth, and expert routing under a single attention abstraction]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Exemplary FLOP-, parameter-, and memory-matched ablation protocol across multiple reasoning benchmarks]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, precise formulations, and insightful visualizations of latent depth dynamics]
- Value: ⭐⭐⭐⭐⭐ [Offers a practical, memory-efficient architectural blueprint for scaling continuous latent reasoning]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] MoDr: Mixture-of-Depth-Recurrent Transformers for Test-Time Reasoning](../../ICLR2026/llm_reasoning/modr_mixture-of-depth-recurrent_transformers_for_test-time_reasoning.md)
- [\[ICLR 2026\] FROST: Filtering Reasoning Outliers with Attention for Efficient Reasoning](../../ICLR2026/llm_reasoning/frost_filtering_reasoning_outliers_with_attention_for_efficient_reasoning.md)
- [\[ICLR 2026\] ChainGPT: Dual-Reasoning Model with Recurrent Depth and Multi-Rank State Updates](../../ICLR2026/llm_reasoning/chaingpt_dual-reasoning_model_with_recurrent_depth_and_multi-rank_state_updates.md)
- [\[CVPR 2026\] APPO: Attention-guided Perception Policy Optimization for Video Reasoning](../../CVPR2026/llm_reasoning/appo_attention-guided_perception_policy_optimization_for_video_reasoning.md)
- [\[ICLR 2026\] Echoes as Anchors: Probabilistic Costs and Attention Refocusing in LLM Reasoning](../../ICLR2026/llm_reasoning/echoes_as_anchors_probabilistic_costs_and_attention_refocusing_in_llm_reasoning.md)

</div>

<!-- RELATED:END -->
